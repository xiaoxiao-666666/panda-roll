# -*- coding: utf-8 -*-
"""
plasticity.py —— 突触可塑性与学习规则（STDP / 资格迹 / 调质门控 / 稳态缩放）

模块功能：
    全部学习信号为局部可达的事件级信号：时序 STDP（正负指数窗）、每突触资格迹
    （前脉冲上升 / 后脉冲调制 / 指数衰减）、神经调质门控固化（迹 → 权重，局部
    作用范围）、乘性稳态缩放（总输入权重 → 目标偏差 → 乘性缩放）。无任何全局
    误差反传、无标签监督、无频次直接改写权重。

设计依据（万轮归档结论）：
    # ✅ 保留（实验验证：归档结论 D-01 —— 时序 STDP 正负窗优于固定权重增量；
        VESICLE_NMDA_SPLIT 确认 NMDA 依赖的时序窗是闭环放大主路径）
    # ✅ 保留（实验验证：归档结论 D-02 —— 资格迹 + 调质门控可在无监督下
        选择性固化；VESICLE_LOCK_TRACE 确认迹锁定（R .86-.91）稳定可复现）
    # ✅ 保留（实验验证：归档结论 D-03 —— 乘性稳态缩放保持权重分布形态，
        VESICLE_HOMEOSTASIS / HOMEO_TARGET 系列确认目标总量缩放有效）
    # ❌ 剔除（实验验证：归档结论 F-02 —— 固定权重增量对时序信息不敏感，
        表征重合度低于 STDP 17%，被 D-01 证伪）
    # ❌ 剔除（实验验证：HYBRID_CONCLUSION —— 端到端 + 外部状态锚无增益，
        故不引入任何外部监督锚定项）
"""

import math

import numpy as np


class PlasticityEngine:
    """突触可塑性引擎：全部学习规则原生手写，逐突触显式更新并回写真实权重。"""

    def __init__(self, topo, neurons, params=None, rng=None):
        self.topo = topo
        self.neurons = neurons
        p = {} if params is None else params
        self.rng = rng if rng is not None else np.random.default_rng(2)

        # ---- 显式参数（含义 | 单位 | 基准 | 范围） ----
        self.a_plus  = float(p.get('a_plus', 0.01))       # LTP 幅值 | 权重/次 | 0.01 | [1e-4, 0.1]
        self.a_minus = float(p.get('a_minus', 0.012))     # LTD 幅值 | 权重/次 | 0.012 | [1e-4, 0.1]
        self.tau_plus  = float(p.get('tau_plus', 20.0))   # 正向窗口时间常数 | ms | 20 | [5, 60]
        self.tau_minus = float(p.get('tau_minus', 20.0))  # 反向窗口时间常数 | ms | 20 | [5, 60]
        self.lr_stdp   = float(p.get('lr_stdp', 0.5))     # STDP 学习率缩放 | 0.5 | [0.05, 2.0]
        self.w_e_max = float(p.get('w_e_max', 1.0))       # 兴奋权重上限 | mV | 1.0
        self.w_e_min = float(p.get('w_e_min', 0.001))     # 兴奋权重下限（零值保护）| mV
        self.w_i_max = float(p.get('w_i_max', -0.02))     # 抑制权重上限（保持负号）| mV
        self.w_i_min = float(p.get('w_i_min', -1.0))      # 抑制权重下限 | mV
        self.tau_e = float(p.get('tau_e', 30.0))          # 资格迹衰减常数 | ms | 30 | [10, 100]
        self.trace_inc_p = float(p.get('trace_inc_p', 0.2))   # 迹上升增量 | 0.2
        self.post_mod = float(p.get('post_mod', 1.1))     # 迹后脉冲乘性调制 | 1.1
        self.post_add = float(p.get('post_add', 0.05))    # 迹后脉冲加性调制 | 0.05
        self.trace_max_p = float(p.get('trace_max_p', 2.0))   # 迹上限 | 2.0
        self.stdp_window = int(p.get('stdp_window', 12))  # STDP 生效时间窗 | 步 | 12 | [5, 40]
        self.trace_floor = float(p.get('trace_floor', 0.01))  # 迹门控下限 | 0.01
        self.trace_drop = float(p.get('trace_drop', 0.005))   # 迹归零阈值（稀疏表裁剪）| 0.005
        self.mod_gate_thresh = float(p.get('mod_gate_thresh', 0.35))  # 调质门开阈 | 0.35 | [0.1, 0.9]
        self.consolidate_lr = float(p.get('consolidate_lr', 0.03))    # 调质固化学习率 | 0.03
        self.local_radius = int(p.get('local_radius', 24))            # 局部作用半径 | 24
        self.target_total = float(p.get('target_total', 3.0))         # 每神经元最小输入权重预算 | mV | 3.0
        self.beta_scaling = float(p.get('beta_scaling', 0.02))        # 稳态缩放系数 | 0.02
        self.scale_min = float(p.get('scale_min', 0.5))               # 缩放系数下限 | 0.5
        self.scale_max = float(p.get('scale_max', 1.5))               # 缩放系数上限 | 1.5
        self.scale_deadband = float(p.get('scale_deadband', 0.01))    # 稳态死区（相对偏差）| 0.01 | [0, 0.1]

        # ---- 引擎状态 ----
        # 资格迹：以 **Synapse 对象本身** 为键（对象默认 id 哈希，无 __eq__），
        # 省掉原来 dict(key tuple) + synapse_map[key] 的双重查找（实测该表占
        # 单拍 dict.get 的大头）。删除突触时由 topo 置 s.topo=None，读侧据此清理。
        self.traces = {}
        # 最近发放时刻：按神经元索引的整型**列表**（原为 dict，热路径每拍要做
        # 2×边数 次 get；列表索引用 C 层 PyList_GetItem，比 dict.get 快约 3 倍，
        # 且返回原生 int，不引入 numpy 标量运算开销）
        _n = self.topo.total_neurons
        for _s in self.topo.registry:
            if _s.pre >= _n:
                _n = _s.pre + 1
            if _s.post >= _n:
                _n = _s.post + 1
        self.last_pre_spike = [-1] * _n
        self.last_post_spike = [-1] * _n
        # STDP 端点索引（按拓扑连接纪元缓存，见 _ensure_stdp_index）
        self._stdp_pre = None
        self._stdp_post = None
        self._stdp_syn = None
        self._stdp_epoch = -1
        self.cur_pre = set()            # 本步发放集合
        self.cur_post = set()
        self._ctx_syn = None            # stdp_update 的类型上下文（由 apply_stdp 置位）
        self.total_stdp_applied = 0
        self._cand = None
        self._cand_t = -1
        self.total_consolidated = 0
        self.total_scaled = 0
        self.eps = 1e-9
        # 每个神经元保留出生时的输入权重预算。不同层扇入差异很大，不能拿
        # 全网统一的小常数压缩全部输入，否则高密度 L0→L1 会被周期性指数削弱。
        self.input_budget = {
            nid: max(self.target_total,
                     sum(abs(s.w) for s in self.topo.in_conns[nid]))
            for nid in range(self.topo.total_neurons)
        }
        self.feedforward_budget = {
            nid: max(self.target_total,
                     sum(abs(s.w) for s in self.topo.in_conns[nid] if s.from_layer == 0))
            for nid in self.topo.layer_ids(1)
        }
        self.feedforward_initial = {
            (s.pre, s.post): abs(s.w)
            for nid in self.topo.layer_ids(1) for s in self.topo.in_conns[nid]
            if s.from_layer == 0
        }
        self.activity_window = int(p.get('scaling_period', 20))
        self.t = 0
        # 只对 L1 的 L0 感知入边启用出生预算参照；递归/再入及其他层保持冻结。
        self.reference_layers = set(int(x) for x in p.get('homeo_reference_layers', (1,)))

    # ------------------------------------------------------------------ #
    def record_step(self, fired_set, t):
        """记录本步发放集合，并更新每神经元的最近发放时刻。"""
        self.t = int(t)
        self.cur_pre = set(fired_set)
        self.cur_post = set(fired_set)
        if fired_set:
            need = max(fired_set) + 1
            if need > len(self.last_pre_spike):
                pad = [-1] * (need - len(self.last_pre_spike))
                self.last_pre_spike.extend(pad)
                self.last_post_spike.extend(pad)
        for nid in fired_set:
            self.last_pre_spike[nid] = t
            self.last_post_spike[nid] = t
        self._cand_t = -1          # 候选集按拍失效
        self._cand = None

    # ------------------------------------------------------------------ #
    def stdp_update(self, pre_spike_time, post_spike_time, weight):
        """STDP 权重更新显式公式：时间差 → 正/反向指数窗 → 增量与学习率缩放 → 截断。"""
        dt = float(post_spike_time) - float(pre_spike_time)
        # 突触前后脉冲时间差计算
        if dt > 0.0:
            # 正向窗口（后脉冲晚于前脉冲 → LTP）：指数衰减公式
            dw = self.lr_stdp * self.a_plus * math.exp(-dt / max(self.tau_plus, 1e-6))
            cap = self.lr_stdp * self.a_plus
            if dw > cap:
                dw = cap
        elif dt < 0.0:
            # 反向窗口（后脉冲早于前脉冲 → LTD）：指数衰减公式
            dw = -self.lr_stdp * self.a_minus * math.exp(dt / max(self.tau_minus, 1e-6))
            cap = -self.lr_stdp * self.a_minus
            if dw < cap:
                dw = cap
        else:
            dw = 0.0                                          # 同拍脉冲：中性（零保护）
        # 权重增量计算与学习率缩放 → 新权重
        w_new = float(weight) + dw
        # 权重上下限截断（按突触类型；上下文由 apply_stdp 置位）
        if self._ctx_syn is not None:
            w_new = self._clamp_w(self._ctx_syn, w_new)
        else:
            if w_new > self.w_e_max:
                w_new = self.w_e_max
            if w_new < self.w_e_min:
                w_new = self.w_e_min
        return w_new

    # ------------------------------------------------------------------ #
    def _candidates(self):
        """当拍候选突触（同拍内复用；`record_step` 每拍作废）。

        反例留档（#706）：曾把 `apply_stdp` 也改成只扫候选，实测漏更新——
        突触迹裁剪后（trace_drop）与“神经元迹 > trace_floor”的判据不同源，
        候选会漏掉“突触迹已归零但神经元迹仍超阈”的边；表现为大尺度下突触数
        从 21165 涨到 24760、单拍还更慢（候选构造开销大于省下的扫描）。
        因此 STDP 仍全表扫，仅资格迹推进用候选。
        """
        if self._cand_t == self.t and self._cand is not None:
            return self._cand
        lst = self._candidate_synapses()
        self._cand_t = self.t
        self._cand = lst
        return lst

    # ------------------------------------------------------------------ #
    def _candidate_synapses(self):
        """本步需要推进资格迹的突触（稀疏候选，语义与原全扫等价）。

        迹只在两种情况下非零：突触前/后刚发放（被抬升），或上一拍仍有余量
        （在 `traces` 稀疏表里）。其余突触迹恒为 0，衰减后仍是 0，跳过不改值。
        表键已是 Synapse 对象，直接取用，免去 synapse_map 反查。
        """
        out = []
        seen = {}
        smap_alive = self.topo  # 只用于检查对象是否已被删除（s.topo 由删除方置 None）
        for s in self.traces:
            if s.topo is not smap_alive:
                continue                      # 已删除突触的残留迹条目，跳过
            seen[s] = 1
            out.append(s)
        cur = self.cur_pre
        out_conns = self.topo.out_conns
        in_conns = self.topo.in_conns
        for nid in cur:
            for s in out_conns[nid]:
                if s not in seen:
                    seen[s] = 1
                    out.append(s)
            for s in in_conns[nid]:
                if s not in seen:
                    seen[s] = 1
                    out.append(s)
        return out

    # ------------------------------------------------------------------ #
    def eligibility_trace_step(self):
        """资格迹追踪与衰减：前脉冲上升 / 后脉冲调制 / 每步指数衰减 / 边界约束。

        只在稀疏候选集上推进（`_candidate_synapses`）；迹衰减到 `trace_drop`（1e-6）
        以下且本拍该突触两端均未发放时归零并从稀疏表移除，避免长尾条目无限累积。
        亚阈值迹对权重固化的贡献 < cons_lr·1e-6，远低于权重下限，属数值噪声。
        """
        k_e = 1.0 - math.exp(-1.0 / max(self.tau_e, 1e-6))
        decay = 1.0 - k_e
        inc = self.trace_inc_p
        pm = self.post_mod
        pa = self.post_add
        tmax = self.trace_max_p
        drop = self.trace_drop
        cur = self.cur_pre
        traces = self.traces
        for syn in self._candidate_synapses():
            tr = traces.get(syn, 0.0)
            pre_fired = syn.pre in cur
            post_fired = syn.post in cur
            if not pre_fired and not post_fired and tr <= 0.0:
                continue
            if pre_fired:
                tr += inc
            if post_fired:
                tr = tr * pm + pa
            tr = tr * decay
            if tr > tmax:
                tr = tmax
            if tr < 0.0:
                tr = 0.0
            if tr <= drop and not pre_fired and not post_fired:
                traces.pop(syn, None)
            else:
                traces[syn] = tr
        # 清理已删除突触的残留条目（删除方把 s.topo 置 None）
        if len(traces) > 0 and self.t % 20 == 0:
            for s in [s for s in traces if s.topo is None]:
                traces.pop(s, None)
        return len(traces)

    # ------------------------------------------------------------------ #
    def _ensure_stdp_index(self):
        """STDP 索引（pre/post 端点数组）按连接纪元缓存，拓扑变更后重建。

        索引只做**筛选**，不缓存权重：权重仍只在 Synapse 对象上，命中边才回写，
        因此与"逐条判全部突触"的判据完全同源，不会漏更新。
        """
        topo = self.topo
        ep = getattr(topo, 'conn_epoch', -1)
        if self._stdp_epoch == ep and self._stdp_pre is not None:
            return
        reg = topo.registry
        n = len(reg)
        pre = np.empty(n, dtype=np.int32)
        post = np.empty(n, dtype=np.int32)
        syn = [None] * n
        for i, s in enumerate(reg):
            pre[i] = s.pre
            post[i] = s.post
            syn[i] = s
        self._stdp_pre = pre
        self._stdp_post = post
        self._stdp_syn = syn
        self._stdp_epoch = ep

    # ------------------------------------------------------------------ #
    def apply_stdp(self):
        """对时间窗内存在前后发放对的突触应用 STDP（迹门控 + 类型截断）。

        工程化（#706）：先用 numpy 端点数组把"合法边"筛出来（判据与逐条判完全
        同源：前后都发放过 / |dt| ≤ 窗口 / 后神经元迹超阈），再只对命中边做
        exp 与权重回写（命中通常几十条）。原实现逐条判 1.2~4.6 万边、每条两次
        列表取数与分支，是单拍最大热点。权重仍只在 Synapse 上，不做数组副本。
        """
        self._ensure_stdp_index()
        changed = 0
        win = self.stdp_window
        floor = self.trace_floor
        lr = self.lr_stdp
        ap = self.a_plus
        am = self.a_minus
        inv_tp = max(self.tau_plus, 1e-6)
        inv_tm = max(self.tau_minus, 1e-6)
        wemax = self.w_e_max
        wemin = self.w_e_min
        wimax = self.w_i_max
        wimin = self.w_i_min
        exp = math.exp
        # 端点时刻数组（pre/post 分表，与标量版逐条读取的两张表一一对应）
        nrn = self.topo.total_neurons
        ltp = np.fromiter(self.last_pre_spike, dtype=np.int64, count=nrn)
        lto = np.fromiter(self.last_post_spike, dtype=np.int64, count=nrn)
        pre_t = ltp[self._stdp_pre]
        post_t = lto[self._stdp_post]
        dt = post_t - pre_t
        mask = (pre_t >= 0) & (post_t >= 0) & (dt <= win) & (dt >= -win) & (dt != 0)
        if not mask.any():
            self.total_stdp_applied += 0
            return 0
        # 后神经元迹门控（与标量版同判据）
        tr_post = np.fromiter((n.trace for n in self.neurons), dtype=np.float64, count=nrn)
        mask &= tr_post[self._stdp_post] > floor
        idxs = np.flatnonzero(mask)
        if idxs.size == 0:
            return 0
        delta = {}
        syns = self._stdp_syn
        for i in idxs:
            syn = syns[i]
            d = int(dt[i])
            w = syn.w
            if d > 0:
                dw = lr * ap * exp(-d / inv_tp)
                cap = lr * ap
                if dw > cap:
                    dw = cap
            else:
                dw = -lr * am * exp(d / inv_tm)
                cap = -lr * am
                if dw < cap:
                    dw = cap
            w_new = w + dw
            if syn.stype == 'I':
                if w_new > wimax:
                    w_new = wimax
                elif w_new < wimin:
                    w_new = wimin
            else:
                if w_new > wemax:
                    w_new = wemax
                elif w_new < wemin:
                    w_new = wemin
            if w_new != w:
                syn.w = w_new
                k = (syn.from_layer, syn.to_layer)
                delta[k] = delta.get(k, 0.0) + (abs(w_new) - abs(w))
                changed += 1
        if delta:
            pws = self.topo.pair_w_sum
            for k, dv in delta.items():
                pws[k] = pws.get(k, 0.0) + dv
        self.total_stdp_applied += changed
        return changed

    # ------------------------------------------------------------------ #
    def modulator_gate_update(self, modulator_signal):
        """神经调质门控下的权重固化：信号强度判定 → 迹转权重 → 局部范围限制 → 截断。"""
        m = float(modulator_signal)
        # 调质信号强度判定（0~1 截断）
        if m > 1.0:
            m = 1.0
        if m < 0.0:
            m = 0.0
        if m < self.mod_gate_thresh:
            return 0                                      # 门关闭：不固化
        count = 0
        for syn, tr in self.traces.items():
            if syn.topo is None:
                continue                      # 已删除突触的残留迹
            # 局部作用范围限制：同层自环或空间距离半径内
            if not (syn.from_layer == syn.to_layer or abs(syn.pre - syn.post) <= self.local_radius):
                continue
            if tr <= self.trace_floor:
                continue
            # 资格迹到权重变化的转换公式
            dw = tr * m * self.consolidate_lr
            old_w = syn.w
            syn.w = self._clamp_w(syn, old_w + dw)
            if syn.w != old_w:
                self.topo.note_w_change(syn, old_w)
            count += 1
        self.total_consolidated += count
        return count

    # ------------------------------------------------------------------ #
    def homeostatic_scaling(self):
        """突触稳态缩放：仅感知入边按出生预算纠偏，其余连接沿用冻结规则。"""
        scaled = 0
        for nid in range(self.topo.total_neurons):
            ins = self.topo.in_conns[nid]
            if not ins:
                continue
            # L1 只有在“近期感知前件仍发放、后件却低于目标率”时，
            # 才对这些活跃 L0 入边按出生预算恢复；其余情况全走冻结规则。
            # 这是局部事件驱动的欠应答修复，不给全层持续加增益。
            lay = self.topo.neuron_layer(nid)
            post_n = self.neurons[nid]
            recent = list(post_n.history)[-self.activity_window:]
            post_rate = sum(recent) / float(len(recent)) if recent else 0.0
            use_ref = lay in self.reference_layers and post_rate < post_n.target_rate
            if use_ref:
                lps = self.last_pre_spike
                nl = len(lps)
                aw = self.activity_window
                tt = self.t
                active_ff = [s for s in ins if s.from_layer == 0 and
                             s.pre < nl and tt - lps[s.pre] <= aw]
            else:
                active_ff = []
            groups = [active_ff, [s for s in ins if s not in active_ff]] if use_ref else [ins]
            for gi, group in enumerate(groups):
                if not group:
                    continue
                total_in = sum(abs(s.w) for s in group)
                if total_in <= self.eps:
                    continue
                target_in = sum(self.feedforward_initial.get(s.key, abs(s.w)) for s in group) \
                    if use_ref and gi == 0 else self.target_total
                target_in = max(target_in, self.eps)
                deviation = target_in - total_in
                # 稳态死区（工程化 #706）：输入预算偏差在 1% 以内时不重写权重。
                # 原先每一轮都把全部 3.4 万条边重写一遍（单次 ~36ms、占单拍最大尖峰），
                # 而稳态下绝大多数神经元的偏差远小于该阈值、写回值只差 1e-5 量级。
                # 死区与既有 rate_deadband（发放率死区）同一设计口径：抑制无意义抖动，
                # 超出 1% 才纠偏；代价是极小偏差不再被追平，稳态仍在同一不动点附近。
                if abs(deviation) <= self.scale_deadband * target_in:
                    scaled += len(group)
                    continue
                scale = 1.0 + self.beta_scaling * (deviation / (target_in + self.eps))
                if scale > self.scale_max:
                    scale = self.scale_max
                if scale < self.scale_min:
                    scale = self.scale_min
                # 逐突触缩放：内联 _clamp_w 与层对账本累加（原两条函数调用 × 2.5 万条/次
                # 是单次 90ms 的主因）。类型截断、NaN 保护、只登记真实变更，语义不变。
                wemax = self.w_e_max
                wemin = self.w_e_min
                wimax = self.w_i_max
                wimin = self.w_i_min
                delta = {}
                for s in group:
                    old_w = s.w
                    w = old_w * scale
                    if not (w > -1e300 and w < 1e300):     # NaN/Inf 保护
                        w = 0.0 if s.stype == 'E' else -0.02
                    if s.stype == 'I':
                        if w > wimax:
                            w = wimax
                        if w < wimin:
                            w = wimin
                    else:
                        if w > wemax:
                            w = wemax
                        if w < wemin:
                            w = wemin
                    if w != old_w:
                        s.w = w
                        k = (s.from_layer, s.to_layer)
                        delta[k] = delta.get(k, 0.0) + abs(w) - abs(old_w)
                if delta:
                    pws = self.topo.pair_w_sum
                    for k, dv in delta.items():
                        pws[k] = pws.get(k, 0.0) + dv
                scaled += len(group)
        self.total_scaled += scaled
        return scaled

    # ------------------------------------------------------------------ #
    def _clamp_w(self, syn, w):
        """单突触权重上下限保护（按兴奋 / 抑制类型，抑制权重保持负号）。"""
        if not math.isfinite(w):
            w = 0.0 if syn.stype == 'E' else -0.02
        if syn.stype == 'I':
            if w > self.w_i_max:
                w = self.w_i_max
            if w < self.w_i_min:
                w = self.w_i_min
        else:
            if w > self.w_e_max:
                w = self.w_e_max
            if w < self.w_e_min:
                w = self.w_e_min
        return w
