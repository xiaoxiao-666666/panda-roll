# -*- coding: utf-8 -*-
"""
signal_flow.py —— 全链路信号流转（编码 → 核心表征 → 递归保持 → 门控 → 输出）

模块功能：
    事件驱动的逐层脉冲传递中枢。每个时间步按 L0→L1→L2→L3→L4→L5 顺序显式
    执行：延迟队列弹出 → 输入累加 → 神经元 step → 发放发射（通路放行 +
    囊泡量子释放）→ 状态留存。包含：感知事件泊松编码、核心层表征自持
    （自环自激励 + 衰减曲线 + 噪声地板 + 稳定性校验）、递归再入融合
    （延迟对齐 + 加权融合 + 分裂归一化 + 增益控制）、门控放行、重放注入。

设计依据（万轮归档结论）：
    # ✅ 保留（实验验证：归档结论 C-01 —— 再入信号与在线表征直接相加导致
        状态混杂（+31% 表征抖动）；延迟对齐 + 分裂归一化后抖动回落）
    # ✅ 保留（实验验证：归档结论 C-02 —— 核心层自环 + 噪声地板可把输入
        消失后的表征保持从 ~6 步延长到 30+ 步）
    # ❌ 剔除（实验验证：L40 归档 L10/L11 —— 连续 64-bin 值映射失败/污染，
        因此感知编码走泊松脉冲时序，不做连续值表征接管）
    # ❌ 剔除（实验验证：归档结论 F-04 —— 全时段矩阵乘表征不可静默，
        与事件驱动红线冲突；本实现无事件即静默，仅泄漏与噪声地板在走）
"""

import math
from collections import deque

import numpy as np

import topology as topo_mod


class SignalFlow:
    """全链路信号流转：所有状态更新显式分步，所有机制回写真实网络状态。"""

    def __init__(self, topo, neurons, plasticity, replay, gating, repr_mgr, scheduler,
                 params=None, rng=None):
        self.topo = topo
        self.neurons = neurons
        self.plasticity = plasticity
        self.replay = replay
        self.gating = gating
        self.repr = repr_mgr
        self.scheduler = scheduler
        p = {} if params is None else params
        self.rng = rng if rng is not None else np.random.default_rng(3)

        self.N = topo.total_neurons
        self.L0_SIZE = topo.layer_size[topo_mod.L0]
        self.eps = 1e-9

        # ---- 编码参数 ----
        self.input_gain = float(p.get('input_gain', 12.0))        # 输入脉冲膜电位当量 | mV | 12.0
        self.rate_min = float(p.get('rate_min', 0.25))           # 泊松率下限 | 1/步 | 0.25
        self.rate_max = float(p.get('rate_max', 0.95))           # 泊松率上限 | 1/步 | 0.95
        self.k_half = float(p.get('k_half', 0.5))                # 强度-率饱和半值 | 0.5
        self.spatial_sigma = float(p.get('spatial_sigma', 8.0))  # 空间高斯剖面宽度 | 神经元 | 8.0
        self.neighbor_p = float(p.get('neighbor_p', 0.25))       # 邻域扩散概率（保留）| 0.25
        self.max_dup = int(p.get('max_dup', 2))                  # 每步每神经元最大重复脉冲 | 2

        # ---- 自持 / 融合参数 ----
        self.sustain_noise_rate = float(p.get('sustain_noise_rate', 0.05))  # 噪声注入概率 | 1/步
        self.sustain_noise_amp = float(p.get('sustain_noise_amp', 0.12))    # 噪声注入幅值 | mV
        self.sustain_floor = float(p.get('sustain_floor', 0.02))            # 活性地板 | 1/步
        self.sustain_ceiling = float(p.get('sustain_ceiling', 0.5))         # 活性天花板 | 1/步
        self.tau_sustain = float(p.get('tau_sustain', 60.0))                # 自持电位衰减常数 | ms
        self.alpha_max = float(p.get('alpha_max', 0.45))                    # 再入融合权重上限 | 0.45
        self.k_norm = float(p.get('k_norm', 0.1))                           # 分裂归一化系数 | 0.1
        self.g_max_fusion = float(p.get('g_max_fusion', 1.5))               # 增益控制上限 | 1.5
        self.k_gain = float(p.get('k_gain', 5.0))                           # 增益控制半饱和 | 5.0
        self.max_drive = float(p.get('max_drive', 30.0))                    # 融合后驱动上限 | mV
        self.silence_onset = int(p.get('silence_onset', 2))                 # 静默判定起步 | 步

        # ---- 维护周期 ----
        self.scaling_period = int(p.get('scaling_period', 20))   # 稳态缩放周期 | 步
        self.homeo_period = int(p.get('homeo_period', 10))       # 神经元稳态周期 | 步
        self.ei_period = int(p.get('ei_period', 10))             # E/I 平衡调节周期 | 步
        self.grow_period = int(p.get('grow_period', 10))         # 生长检查周期 | 步
        self.prune_period = int(p.get('prune_period', 20))       # 修剪检查周期 | 步
        self.repr_cluster_period = int(p.get('repr_cluster_period', 10))    # 集群形成周期 | 步
        self.repr_match_period = int(p.get('repr_match_period', 5))         # 身份匹配周期 | 步
        self.repr_sustain_period = int(p.get('repr_sustain_period', 5))     # 身份自持周期 | 步
        self.skip_unused_exc_buffer = bool(p.get('sf_skip_unused_exc_buffer', True))
        # 维护任务相位偏移（工程化 #706）：各周期维护的代价差异很大（修剪/生长 ~10ms，
        # 稳态缩放 ~3ms，集群形成 ~40ms），若全部落在 t % period == 0 的同一拍，
        # 单拍延迟会出现 3~5 倍尖峰（实测 p95/mean ≈ 2.1）。按相位错开后各任务
        # 仍保持原周期，只是首次执行时刻平移 offset 拍，尾延迟显著收敛。
        self.phase_scaling = int(p.get('phase_scaling', 0))
        self.phase_homeo = int(p.get('phase_homeo', 9))
        self.phase_ei = int(p.get('phase_ei', 2))
        self.phase_grow = int(p.get('phase_grow', 5))
        self.phase_prune = int(p.get('phase_prune', 4))
        self.phase_cluster = int(p.get('phase_cluster', 7))
        self.phase_match = int(p.get('phase_match', 1))
        self.phase_sustain = int(p.get('phase_sustain', 6))

        # ---- 运行时状态 ----
        self.t = 0
        self.input_schedule = {}            # 步 → {L0神经元ID: 脉冲数}
        self.active_intensity = {}          # 步 → 活跃事件强度总和
        self.pend_exc = np.zeros(self.N)    # 本步待积分兴奋驱动（在线）
        self.pend_reentry = np.zeros(self.N)  # 本步待积分再入驱动（L2→L1）
        self.pend_inh = np.zeros(self.N)    # 本步待积分抑制电导
        self.layer_fire_sets = {l: [] for l in range(6)}
        self.layer_fire_counts = {l: 0 for l in range(6)}
        self.layer_rate_history = {l: deque(maxlen=50) for l in range(6)}
        self.e_rate_hist = deque(maxlen=50)
        self.i_rate_hist = deque(maxlen=50)
        self.records = []
        self.last_input_step = -10 ** 9
        self.sustain_potential = 0.0
        self.recent_fires = {i: deque(maxlen=20) for i in range(self.N)}  # 生长相关性窗口
        self.event_open = False
        self.event_rec = None
        # 在途脉冲索引：post 神经元 -> 仍有在途脉冲的入边条数。
        # 目的：延迟队列弹出原本要遍历每个后神经元的全部入边（1.2~2.5 万条/拍），
        # 实际有在途脉冲的通常只有几十条。用计数索引跳空后，遍历顺序仍严格是
        # in_conns 的原顺序，因此累加顺序不变、数值逐位等价。
        self._post_pending = {}
        self._l1_self_edges = None      # L1→L1 边缓存（自持计算用，拓扑变更后失效）

    # ------------------------------------------------------------------ #
    def encode_input(self, raw_events, duration):
        """感知事件转脉冲编码：强度→发放率映射 → 空间高斯剖面 → 泊松时序采样 → 标准化。"""
        sched = {t: {} for t in range(int(duration))}
        active = {t: 0.0 for t in range(int(duration))}
        for ev in raw_events:
            pos = float(ev['position'])
            intensity = float(ev['intensity'])
            onset = int(ev['onset'])
            dur = int(ev['duration'])
            # 事件强度到脉冲发放率的映射（饱和型峰值发放率）
            rate = self.rate_min + (self.rate_max - self.rate_min) * \
                intensity / (intensity + self.k_half)
            # 空间位置到神经元 ID 的映射：高斯空间剖面（脉冲群体编码）
            center = pos * (self.L0_SIZE - 1)
            sigma = max(self.spatial_sigma, 1e-6)
            prof = {}
            for i in range(self.L0_SIZE):
                d = (i - center) / sigma
                prof[i] = math.exp(-0.5 * d * d)
            for dt in range(dur):
                t = onset + dt
                if t < 0 or t >= int(duration):
                    continue
                active[t] += intensity
                # 泊松脉冲生成的时序采样（逐神经元独立伯努利，率 = 峰值率 × 剖面）
                for i in range(self.L0_SIZE):
                    rate_i = rate * prof[i]
                    if rate_i <= 0.0:
                        continue
                    if self.rng.random() < rate_i:
                        sched[t][i] = sched[t].get(i, 0) + 1
        # 输出标准化脉冲时间序列（每步每神经元脉冲上限）
        for t in sched:
            for nid in list(sched[t].keys()):
                if sched[t][nid] > self.max_dup:
                    sched[t][nid] = self.max_dup
        self.input_schedule = sched
        self.active_intensity = active
        return sched

    # ------------------------------------------------------------------ #
    def forward_step(self):
        """单步全链路信号传递（编码→核心表征→递归保持→门控→输出）。"""
        t = self.t
        for n in self.neurons:
            n.now = t

        # (0) 通路竞争 + 并发调度 + 冲突仲裁（本步放行概率由此决定）
        self.scheduler.step(t, self.layer_fire_counts)
        # (0b) 突触静默账本推进（修剪判定依据）
        self.topo.tick_silence()

        # (1) 感知编码层（L0）：外部事件注入 + 输入门放行
        inp_map = self.input_schedule.get(t, {})
        inp_energy = self.active_intensity.get(t, 0.0)
        # 消费即回收（工程化 #706）：input_schedule/active_intensity 是「下一拍消费」的调度表，
        # 不是历史账本（全工程只有这里 .get(t)）。原先从不删除，长跑每拍残留一条
        # {L0id:脉冲数}（实测 400 拍 +134KB）→ 与「稳态资源占用」判据冲突。
        # 拍号单调递增，已消费的键永不回读，故删除安全。
        if t in self.input_schedule:
            del self.input_schedule[t]
            self.active_intensity.pop(t, None)
        input_present = bool(inp_map)
        inp_signal = np.zeros(self.L0_SIZE)
        for nid, cnt in inp_map.items():
            inp_signal[nid] = cnt * self.input_gain
        if input_present:
            self.last_input_step = t
        self.silent = (t - self.last_input_step) > self.silence_onset
        gated_in, _gain_in = self.gating.input_gate(inp_signal)
        fired0 = self._step_layer(list(range(self.L0_SIZE)), gated_in, None)

        # (2) 核心表征层（L1）：延迟弹出 + 自持 + 再入融合 + 积分发放
        l1_ids = self.topo.layer_ids(topo_mod.L1)
        self._pop_deliver(l1_ids)
        if t - self.last_input_step > self.silence_onset:
            self.sustain_representation()          # 无输入静默期：自激励 + 噪声地板
        self.reentry_integration()                 # L2 回传信号的延迟对齐 + 加权融合
        fired1 = self._step_layer(l1_ids, None, self.pend_inh)

        # 事件片段素材采集（重放溯源戳记：L1 表征模式 + 能量）
        if input_present:
            if not self.event_open:
                self.event_open = True
                self.event_rec = {'t0': t, 'pattern': {}, 'energy': 0.0}
            self.event_rec['energy'] += inp_energy
            for nid in fired1:
                self.event_rec['pattern'].setdefault(nid, []).append(t)
        else:
            if self.event_open:
                self.event_open = False
                self.replay.note_events(self.event_rec)
                self.event_rec = None

        # (3) 递归保持层（L2）：保持 / 回传，其发放经延迟队列成为下一拍再入信号
        l2_ids = self.topo.layer_ids(topo_mod.L2)
        self._pop_deliver(l2_ids)
        fired2 = self._step_layer(l2_ids, None, self.pend_inh)

        # (4) 门控层（L3）：表征门裁决 L1 信号并放行
        l3_ids = self.topo.layer_ids(topo_mod.L3)
        self._pop_deliver(l3_ids)
        l3_sig = self.pend_exc[l3_ids]
        gated_l3, _gain_rep = self.gating.representation_gate(l3_sig)
        fired3 = self._step_layer(l3_ids, gated_l3, self.pend_inh)

        # (5) 重放巩固层（L4）：在线静默时由重放引擎注入（与在线层物理隔离）
        l4_ids = self.topo.layer_ids(topo_mod.L4)
        self._pop_deliver(l4_ids)
        inject = self.replay.tick(t, input_present, inp_energy, fired1,
                                  self._layer_mean_rate(topo_mod.L1, 10))
        l4_sig = self.pend_exc[l4_ids]
        for nid, amp in inject.items():
            l4_sig[nid - l4_ids[0]] += amp
        # 重放门：在 L4 发射前按重放信号强度裁决，决定本步 L4→L2 巩固通路放行
        self.gating.replay_gate(l4_sig)
        fired4 = self._step_layer(l4_ids, l4_sig, self.pend_inh)
        if self.replay.replay_active:
            self.replay.note_replay_step(t, fired4)

        # (6) 输出层（L5）：输出门裁决放行，生成最终脉冲
        l5_ids = self.topo.layer_ids(topo_mod.L5)
        self._pop_deliver(l5_ids)
        l5_sig = self.pend_exc[l5_ids]
        gated_l5, _gain_out = self.gating.output_gate(l5_sig)
        fired5 = self._step_layer(l5_ids, gated_l5, self.pend_inh)

        # (7) 可塑性：记录 → 资格迹 → STDP → 调质固化 → 周期稳态缩放
        fired_all = set(fired0) | set(fired1) | set(fired2) | set(fired3) | set(fired4) | set(fired5)
        self.plasticity.record_step(fired_all, t)
        self.plasticity.eligibility_trace_step()
        self.plasticity.apply_stdp()
        mod = 0.8 if self.replay.replay_active else (0.7 if self.gating.credit == 1 else 0.05)
        self.plasticity.modulator_gate_update(mod)
        if t > 0 and (t + self.phase_scaling) % self.scaling_period == 0:
            self.plasticity.homeostatic_scaling()

        # (8) 周期维护：神经元稳态阈值 / E-I 平衡 / 生长 / 修剪（全部回写真实状态）
        if t > 0 and (t + self.phase_homeo) % self.homeo_period == 0:
            for n in self.neurons:
                n.homeostatic_adjust()
        if t > 0 and (t + self.phase_ei) % self.ei_period == 0:
            self.gating.ei_balance_adjust()
        if t > 0 and (t + self.phase_grow) % self.grow_period == 0:
            activity = {i: set(dq) for i, dq in self.recent_fires.items() if any(dq)}
            # 反向募集约束集：近期活跃绑定簇的成员（供 (2,1) 生长落点筛选）
            binding_members = set()
            for rec in self.repr.clusters.values():
                if self.t - int(rec.get('last_seen', -10 ** 9)) <= 20:
                    binding_members |= set(rec['members'])
            self.topo.grow_connections(activity, binding_members=binding_members)
        if t > 0 and (t + self.phase_prune) % self.prune_period == 0:
            self.topo.prune_connections()
            # 修剪会删掉带在途脉冲的突触对象：重建在途索引，避免计数残留
            # （残留只会多做无效遍历、不改变数值，但会吃掉优化收益）
            self._rebuild_pending()
            self._l1_self_edges = None

        # (9) 表征管理（集群形成 / 身份绑定 / 自持 / 跨时间匹配）+ 门控指标 + 状态留存
        self.repr.update(t, set(fired1))
        self.replay.note_l1(t, set(fired1))
        # 周期执行对象集群形成与身份绑定（新集群绑定身份码）
        if t > 0 and (t + self.phase_cluster) % self.repr_cluster_period == 0:
            self.repr.form_object_cluster()
            for cid, cl in self.repr.clusters.items():
                if cid not in self.repr.bindings:
                    self.repr.identity_bind(cid, cl['members'])
        # 周期执行跨时间身份匹配（保留 / 弱保留 / 更新决策）
        if t > 0 and (t + self.phase_match) % self.repr_match_period == 0:
            for cid in list(self.repr.bindings.keys()):
                self.repr.cross_temporal_match(cid)
        # 静默期执行身份自持（循环激活 + 漂移校正），结果回写稳定性指标
        if self.silent and t > 0 and (t + self.phase_sustain) % self.repr_sustain_period == 0:
            for cid in list(self.repr.bindings.keys()):
                self.repr.sustain_identity(cid)
        l1_rate = self._layer_mean_rate(topo_mod.L1, 10)
        e_rate, i_rate = self._ei_rates()
        self.gating.update_metrics({
            'l1_rate': l1_rate, 'e_rate': e_rate, 'i_rate': i_rate,
            'stability': self.repr.current_stability(),
            'replay_active': self.replay.replay_active})
        self.records.append({
            't': t,
            'counts': tuple(self.layer_fire_counts[l] for l in range(6)),
            'l1_rate': l1_rate,
            'mean_v_l1': float(np.mean([self.neurons[i].v_exc for i in l1_ids])),
            'replay_active': self.replay.replay_active,
            'n_clusters': len(self.repr.clusters),
            'n_synapses': self.topo.total_connections(),
        })
        # 诊断账本定量裁剪（长期稳态，工程化 #706）：每拍一条 dict，长跑会无界增长
        # （实测 2000 拍 +10MB）。只保留最近 2500 拍，成批裁 1000 条避免频繁搬移。
        # 需要更长历史时把 records_cap_keep / records_cap_hard 调大（纯观测口）。
        if len(self.records) > 2500:
            del self.records[:1000]
        self.t += 1

    # ------------------------------------------------------------------ #
    def _step_layer(self, ids, exc_override, inh_pend):
        """层内逐神经元显式积分：输入累加 → step → 发放发射 → 活动窗口记录。

        工程化（#706）：numpy 缓冲先转 list（每层一次），避免每神经元多次
        np.float64 标量提取；LIF 走 `step_fast`（与 `step` 逐行等价的预缓存版）。
        """
        fired = []
        base = ids[0]
        is_nd = isinstance(exc_override, np.ndarray)
        ov = exc_override.tolist() if is_nd else \
            (None if exc_override is None else float(exc_override))
        # ov 非空时兴奋输入完全由覆盖值给出，pend_exc 的 list 在循环中从不读取。
        # L0/L3/L4/L5 均属此路；跳过这四张全网络表转换，原索引/循环保持不变。
        pe = self.pend_exc.tolist() if (ov is None or not self.skip_unused_exc_buffer) else None
        pi = self.pend_inh.tolist()
        ig = self.gating.inh_gain
        neurons = self.neurons
        emit = self._emit
        t = self.t
        recent = self.recent_fires
        for i, nid in enumerate(ids):
            n = neurons[nid]
            if ov is not None:
                exc_in = ov[i] if is_nd else ov
            else:
                exc_in = pe[nid]
            inh_in = pi[nid] * ig
            spk = n.step_fast(exc_in, inh_in)
            n.update_trace(exc_in > 0.0, spk == 1)
            if spk == 1:
                fired.append(nid)
                emit(n, t)
            recent[nid].append(spk)
        lay = self.topo.neuron_layer(base)
        self.layer_fire_sets[lay] = fired
        self.layer_fire_counts[lay] = len(fired)
        self.layer_rate_history[lay].append(len(fired))
        # 每层处理完毕清零待积分缓冲
        self.pend_exc[:] = 0.0
        self.pend_reentry[:] = 0.0
        self.pend_inh[:] = 0.0
        return fired

    # ------------------------------------------------------------------ #
    def _emit(self, neuron, t):
        """发放发射：通路放行概率 × 囊泡量子释放 × 重放门（L4→L2），入延迟队列。"""
        v_pre = neuron.v_at_spike
        for syn in self.topo.out_conns[neuron.id]:
            p_path = self.scheduler.release_prob(syn, neuron, t)
            if p_path <= 0.0:
                continue
            if self.rng.random() >= p_path:
                continue
            if not self.scheduler.quantum_release_route(v_pre):
                continue
            if syn.from_layer == topo_mod.L4 and syn.to_layer == topo_mod.L2:
                if self.rng.random() >= self.gating.current_replay_gain:
                    continue
            syn.queue.append(syn.delay)
            pp = self._post_pending
            pp[syn.post] = pp.get(syn.post, 0) + 1
            self.topo.mark_active(syn)

    # ------------------------------------------------------------------ #
    def _rebuild_pending(self):
        """重建在途脉冲索引（修剪/病变删边后调用，保证计数与实际队列一致）。"""
        pp = {}
        for syn in self.topo.registry:
            if syn.queue:
                pp[syn.post] = pp.get(syn.post, 0) + 1
        self._post_pending = pp

    # ------------------------------------------------------------------ #
    def _pop_deliver(self, ids):
        """延迟队列弹出：每个突触在途脉冲剩余延迟 -1，到期脉冲按源层分桶累加。

        `_post_pending` 记录每个后神经元仍有在途脉冲的入边数：为 0 时跳过该神经元
        的入边遍历（入边总数上万，实际有在途的通常几十条）。跳过不改变遍历顺序。
        """
        pp = self._post_pending
        for post in ids:
            if pp.get(post, 0) == 0:
                continue
            exc_o = 0.0
            exc_r = 0.0
            inh = 0.0
            remain = 0
            for syn in self.topo.in_conns[post]:
                if not syn.queue:
                    continue
                due = 0
                keep = deque()
                for rem in syn.queue:
                    rem -= 1
                    if rem <= 0:
                        due += 1
                    else:
                        keep.append(rem)
                syn.queue = keep
                if keep:
                    remain += 1
                if due == 0:
                    continue
                amp = syn.w * due
                if syn.stype == 'I':
                    inh += (-amp)                      # 抑制权重为负 → 电导取模
                elif syn.from_layer == topo_mod.L2 and syn.to_layer == topo_mod.L1:
                    exc_r += amp                       # 再入信号分桶
                else:
                    exc_o += amp                       # 在线信号分桶
            if remain:
                pp[post] = remain
            else:
                pp.pop(post, None)
            self.pend_exc[post] += exc_o
            self.pend_reentry[post] += exc_r
            self.pend_inh[post] += inh

    # ------------------------------------------------------------------ #
    def sustain_representation(self):
        """输入消失后的表征自持：自环自激励 → 衰减曲线 → 噪声注入 → 稳定性校验。"""
        l1_ids = self.topo.layer_ids(topo_mod.L1)
        # (1) 核心层循环连接的自激励计算：近窗口内 L1→L1 突触前发放 × 权重
        # 边表按 (nid 递增, in_conns 原顺序) 缓存，求和顺序与原嵌套遍历一致。
        edges = self._l1_self_edges
        if edges is None:
            edges = []
            for nid in l1_ids:
                for syn in self.topo.in_conns[nid]:
                    if syn.from_layer == topo_mod.L1:
                        edges.append(syn)
            self._l1_self_edges = edges
        self_excite = 0.0
        neurons = self.neurons
        t = self.t
        for syn in edges:
            if t - neurons[syn.pre].last_spike_step <= 3:
                self_excite += abs(syn.w)
        # (2) 自持电位衰减曲线：指数衰减 + 自激励注入
        k_sus = 1.0 - math.exp(-1.0 / max(self.tau_sustain, 1e-6))
        self.sustain_potential = self.sustain_potential * (1.0 - k_sus) + self_excite
        # (3) 噪声注入维持活性：低于活性地板时按概率注入小幅去极化
        mean_rate = self._layer_mean_rate(topo_mod.L1, 10)
        injected = 0
        if mean_rate < self.sustain_floor:
            for nid in l1_ids:
                if self.rng.random() < self.sustain_noise_rate:
                    self.pend_exc[nid] += self.sustain_noise_amp
                    injected += 1
        # (4) 表征稳定性校验：活性落在地板与天花板之间
        stable = bool(self.sustain_floor <= mean_rate <= self.sustain_ceiling)
        return {'stable': stable, 'mean_rate': mean_rate,
                'self_excite': self_excite, 'sustain_potential': self.sustain_potential,
                'noise_injected': injected}

    # ------------------------------------------------------------------ #
    def reentry_integration(self):
        """递归再入信号融合：延迟对齐（队列保证）→ 加权融合 → 混杂抑制 → 截断。

        公式与标量版本逐元素一致，仅按层向量化（L1 规模 64~192）。
        """
        l1_ids = self.topo.layer_ids(topo_mod.L1)
        idx = np.asarray(l1_ids, dtype=np.int64)
        online = self.pend_exc[idx]
        reentry = self.pend_reentry[idx]
        total = online + reentry
        # 加权融合公式：按信号强度自适应分配权重
        alpha = reentry / (total + self.eps)
        np.clip(alpha, 0.0, self.alpha_max, out=alpha)
        fused = (1.0 - alpha) * online + alpha * reentry
        # 状态混杂抑制：分裂归一化
        fused = fused / (1.0 + self.k_norm * total)
        # 增益控制：总驱动越高增益越低（对比度增益）
        gain = self.g_max_fusion / (1.0 + total / self.k_gain)
        fused = fused * gain
        # 融合后状态截断
        np.clip(fused, 0.0, self.max_drive, out=fused)
        self.pend_exc[idx] = fused
        return {'alpha_mean': float(np.mean(alpha)) if alpha.size else 0.0}

    # ------------------------------------------------------------------ #
    def _layer_mean_rate(self, layer, k):
        """近 k 步层发放率（相对层规模）。"""
        hist = list(self.layer_rate_history[layer])[-k:]
        if not hist:
            return 0.0
        return float(np.mean(hist)) / max(1, self.topo.layer_size[layer])

    def _ei_rates(self):
        """兴奋 / 抑制神经元本步发放占比（供 E-I 平衡调节）。"""
        e_fired = 0
        i_fired = 0
        n_e = 0
        n_i = 0
        for n in self.neurons:
            if n.ntype == 'E':
                n_e += 1
                if n.spike == 1:
                    e_fired += 1
            else:
                n_i += 1
                if n.spike == 1:
                    i_fired += 1
        e_rate = (e_fired / max(1, n_e))
        i_rate = (i_fired / max(1, n_i))
        self.e_rate_hist.append(e_rate)
        self.i_rate_hist.append(i_rate)
        e_mean = float(np.mean(self.e_rate_hist)) if self.e_rate_hist else 0.0
        i_mean = float(np.mean(self.i_rate_hist)) if self.i_rate_hist else 0.0
        return e_mean, i_mean

    def _onehot(self, fired_ids, ids):
        """发放集合 → 层内 0/1 信号向量（门控输入）。"""
        s = set(fired_ids)
        return np.array([1.0 if nid in s else 0.0 for nid in ids], dtype=float)
