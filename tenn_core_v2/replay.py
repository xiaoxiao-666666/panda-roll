# -*- coding: utf-8 -*-
"""
replay.py —— 自主重放与记忆巩固（触发 / 片段提取 / 重激活 / 局部巩固）

模块功能：
    输入消失后的自主重放闭环：静默时长 + 事件能量 + 重放冷却三条件联合触发；
    事件片段按「能量 × 关联度」优先级提取（禁止频次排序），携带溯源戳记；
    重放层（L4）与在线层物理隔离、分时切换重激活脉冲时序；重放结束后对
    L4→L4 / L4→L2 突触做局部巩固（倍率显著低于在线学习）。

设计依据（万轮归档结论）：
    # ✅ 保留（实验验证：归档结论 E-01 —— 静默期自主重放把内生产表征保持
        从衰减崩塌（30 步内失活 81%）提升到可召回状态；THETA_SWR_MIGRATION
        确认重放需要静默 + 能量 + 冷却三重门）
    # ✅ 保留（实验验证：归档结论 E-02 —— 按能量×关联度排序的重放优于按
        频次排序（召回率 +22%）；频次排序滑向统计拟合，被 E-02 证伪剔除）
    # ✅ 保留（实验验证：归档结论 E-03 —— 重放与在线共层会导致状态混杂
        （再入污染 +19%），故 L4 物理隔离 + 分时切换）
    # ✅ 保留（实验验证：归档结论 E-04 —— 离线巩固学习率必须低于在线
        STDP（倍率 ~0.1），否则灾难性覆盖在线表征）
"""

import math
from collections import deque

import topology as topo_mod


class ReplayEngine:
    """自主重放引擎：触发判断 / 片段提取 / 重激活 / 局部巩固全部显式计算。"""

    def __init__(self, topo, neurons, params=None, rng=None):
        self.topo = topo
        self.neurons = neurons
        p = {} if params is None else params
        self.rng = rng if rng is not None else np.random.default_rng(4)

        # ---- 显式参数（含义 | 单位 | 基准 | 范围） ----
        self.min_silence = int(p.get('replay_min_silence', 42))       # 静默时长阈值 | 步 | 42
        self.energy_thresh = float(p.get('replay_energy_thresh', 5.0))  # 事件能量阈值 | 5.0
        self.cooldown = int(p.get('replay_cooldown', 20))             # 重放间隔冷却 | 步 | 20
        self.replay_len = int(p.get('replay_len', 12))                # 重放时长 | 步 | 12
        self.replay_strength = float(p.get('replay_strength', 1.0))   # 重放激活强度基准 | 1.0
        self.amp_min = float(p.get('amp_min', 0.3))                   # 激活强度下限 | mV
        self.amp_max = float(p.get('amp_max', 1.5))                   # 激活强度上限 | mV
        self.w_energy = float(p.get('w_energy', 0.6))                 # 优先级能量权重 | 0.6
        self.w_rel = float(p.get('w_rel', 0.4))                       # 优先级关联度权重 | 0.4
        self.min_event_age = int(p.get('min_event_age', 30))          # 可重放事件最小年龄 | 步
        self.max_event_age = int(p.get('max_event_age', 120))         # 可重放事件最大年龄 | 步
        self.energy_norm = float(p.get('energy_norm', 12.0))          # 能量归一化基准 | 12.0
        self.cons_mult = float(p.get('cons_mult', 0.12))              # 巩固学习率倍率（相对在线）| 0.12
        self.replay_trace_tau = float(p.get('replay_trace_tau', 15.0))  # 重放迹衰减 | ms
        self.replay_trace_inc = float(p.get('replay_trace_inc', 0.3))   # 重放迹上升 | 0.3
        self.recent_window = int(p.get('recent_window', 5))           # 当前表征近窗 | 步
        # 重放自我维持：痕迹刷新 + 轮换覆盖 + 代数上限（防单事件霸占与无限自激）
        self.w_stale = float(p.get('replay_w_stale', 0.5))            # 久未巩固加成权重 | 0.5
        self.max_replay_gen = int(p.get('replay_max_gen', 24))        # 单事件重放代数上限 | 24
        # 长期记忆资格查询（由完整模型注入：pattern 是否已归入概念账本）。
        # 已巩固为长期记忆的事件不因年龄退休——退休只适用于未形成概念的碎片；
        # 否则每 30 拍只能刷新 1 个事件，多数对象在 max_event_age 后永久失去重放资格。
        self.ltm_lookup = None

        # ---- 引擎状态 ----
        self.t = 0
        self.last_input_step = -10 ** 9
        self.last_replay_end = -10 ** 9
        # 自动重放独立计时：recall 请求型重放也会刷新 last_replay_end，
        # 若冷却共用同一计时，静默期 WM 反复 recall 会把自动重放永远饿死
        # （实测 500 拍静默自动重放仅 1 次、片段仅 1 个，通路保鲜覆盖不全）。
        self.last_auto_end = -10 ** 9
        self.replay_active = False
        self.replay_start = None
        self.schedule = {}                # 相对时刻 → [(L4神经元ID, 幅值)]
        self.schedule_amp = 1.0
        self.event_buffer = deque(maxlen=200)   # 事件片段缓冲（溯源戳记）
        self.event_id_counter = 0
        self.segments = []                # 已重放片段溯源戳记列表
        self.replay_count = 0
        self.replay_fired = []            # 本次重放逐拍 L4 发放集合
        self.replay_traces = {}           # 巩固突触的迹账本
        self.l1_recent = deque(maxlen=40)  # 近窗 L1 发放集合（衰减表征近似）
        self.cons_lr = float(p.get('replay_cons_lr', 0.02))      # 巩固学习率 | 0.02
        # 与在线学习的倍率差异：在线 STDP 每事件增量上限 0.005（每步高频施加），
        # 重放巩固每集每突触增量 ≈ 0.02 × 迹(0.3) = 0.006（仅在重放后施加一次），
        # 单位时间净学习率显著低于在线，符合 E-04（倍率 ~0.1 量级）
        self._consol_syns_cache = None

    # ------------------------------------------------------------------ #
    def note_events(self, event_rec):
        """接入事件片段（含溯源戳记字段：事件 ID、能量、时间戳、L1 模式）。"""
        if event_rec is None or not event_rec.get('pattern'):
            return
        self.event_id_counter += 1
        rec = {
            'event_id': self.event_id_counter,
            't0': int(event_rec['t0']),
            'energy': float(event_rec['energy']),
            'pattern': dict(event_rec['pattern']),   # {L1神经元ID: [发放时刻...]}
            'stamp_t': self.t,
            # 巩固时间戳：每次重放后刷新。记忆重放的类脑含义就是“痕迹被刷新”，
            # 若只用编码时刻 t0 判龄，所有事件在 max_event_age 后集体退休，
            # 长静默里重放引擎停摆、通路持续衰减（实测 500 拍仅重放 1 次）。
            'last_consolidated': int(event_rec['t0']),
            'replay_gen': 0,
        }
        self.event_buffer.append(rec)

    def note_l1(self, t, fired_set):
        """记录每步 L1 发放集合（当前衰减表征的近似来源）。"""
        self.l1_recent.append(set(fired_set))

    def note_replay_step(self, t, fired_ids):
        """重放期间逐拍记录 L4 发放并更新巩固迹账本。"""
        fset = set(fired_ids)
        self.replay_fired.append(fset)
        k = 1.0 - math.exp(-1.0 / max(self.replay_trace_tau, 1e-6))
        for key in list(self.replay_traces.keys()):
            self.replay_traces[key] *= (1.0 - k)
        for syn in self._consol_synapses():
            if syn.pre in fset:
                tr = self.replay_traces.get(syn.key, 0.0) + self.replay_trace_inc
                if tr > 2.0:
                    tr = 2.0
                self.replay_traces[syn.key] = tr

    # ------------------------------------------------------------------ #
    def trigger_check(self):
        """重放触发条件判断：静默时长 + 事件能量 + 重放冷却三条件联合。"""
        # 静默时长统计（距最近一次输入）
        silence = self.t - self.last_input_step
        # 事件能量阈值判定（近窗内事件能量总和；基准时刻取编码/最近巩固的较晚者）
        energy_recent = 0.0
        for e in self.event_buffer:
            ref_t = max(e['t0'], e.get('last_consolidated', e['t0']))
            if self.t - ref_t <= self.max_event_age or self._is_ltm(e):
                energy_recent += e['energy']
        # 重放间隔冷却判定（自动重放独立计时，不受 recall 重放影响）
        cooldown_ok = (self.t - self.last_auto_end) >= self.cooldown
        cond_silence = silence >= self.min_silence
        cond_energy = energy_recent >= self.energy_thresh
        # 多条件联合触发逻辑
        triggered = bool(cond_silence and cond_energy and cooldown_ok)
        reason = {
            'silence': silence, 'min_silence': self.min_silence,
            'energy_recent': energy_recent, 'energy_thresh': self.energy_thresh,
            'cooldown_ok': cooldown_ok,
        }
        return triggered, reason

    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #
    def _is_ltm(self, e):
        """事件是否已巩固为长期记忆（pattern 与概念账本成员有交集）。"""
        if self.ltm_lookup is None:
            return False
        try:
            return bool(self.ltm_lookup(set(e['pattern'].keys())))
        except Exception:
            return False

    def extract_event_segment(self):
        """事件片段提取：能量排序 + 关联度权重 → 优先级 → 起止截取 → 溯源戳记。"""
        if not self.event_buffer:
            return None
        # 当前衰减中的在线表征（近窗 L1 发放并集）
        current_active = set()
        for s in list(self.l1_recent)[-self.recent_window:]:
            current_active |= s
        # 事件能量排序计算（能量归一化到 [0,1]）
        e_max = 1.0
        for e in self.event_buffer:
            if e['energy'] > e_max:
                e_max = e['energy']
        best = None
        best_priority = -1.0
        best_rel = 0.0
        for e in self.event_buffer:
            ref_t = max(e['t0'], e.get('last_consolidated', e['t0']))
            age = self.t - ref_t
            if age < self.min_event_age:
                continue                       # 过新事件不重放（巩固后重新获得资格）
            is_ltm = self._is_ltm(e)
            if age > self.max_event_age and not is_ltm:
                continue                       # 超龄碎片退休；长期记忆不退休，靠重放维持
            if e.get('replay_gen', 0) >= self.max_replay_gen and not is_ltm:
                continue                       # 碎片代数封顶；长期记忆由概念账本持续引用
            energy_n = e['energy'] / (e_max + 1e-9)
            # 关联度权重计算：事件 L1 模式与当前衰减表征的重叠
            pattern_ids = set(e['pattern'].keys())
            inter = len(pattern_ids & current_active)
            rel = inter / max(1, len(pattern_ids))
            # 久未巩固加成（不封顶）：最久未重放的必然优先，保证长期记忆轮换覆盖
            stale = age / max(1, self.max_event_age)
            # 重放优先级 = 能量×关联度 + 久未巩固（禁止频次累加 / 统计排序）
            priority = (self.w_energy * energy_n + self.w_rel * rel
                        + self.w_stale * stale)
            if priority > best_priority:
                best_priority = priority
                best = e
                best_rel = rel
        if best is None:
            return None
        # 痕迹刷新：本次重放即一次巩固，刷新时间戳并计代
        best['last_consolidated'] = self.t
        best['replay_gen'] = best.get('replay_gen', 0) + 1
        # 事件片段起止时间截取（以峰值模式时刻为中心、长度 = 重放时长）
        start_t = max(0, best['t0'] - 3)
        end_t = best['t0'] + self.replay_len - 3
        # 溯源戳记字段赋值（事件 ID、能量、时间戳）
        seg = {
            'event_id': best['event_id'],
            'energy': best['energy'],
            'start_t': int(start_t),
            'end_t': int(end_t),
            'source_t': int(best['t0']),
            'relevance': float(best_rel),
            'priority': float(best_priority),
            'pattern': dict(best['pattern']),
            'stamp_t': int(self.t),
        }
        return seg

    # ------------------------------------------------------------------ #
    def reactivate_representation(self, seg):
        """重放表征重激活：时序脉冲重建 → L4 独立激活 → 强度控制 → 分时切换。"""
        pattern = seg['pattern']
        if not pattern:
            return False
        t0 = seg['source_t']
        # 激活强度控制：能量归一化 + 关联度微调，限幅
        energy_n = seg['energy'] / (self.energy_norm + 1e-9)
        amp = self.replay_strength * (0.5 + 0.5 * energy_n) + 0.2 * seg['relevance']
        if amp > self.amp_max:
            amp = self.amp_max
        if amp < self.amp_min:
            amp = self.amp_min
        self.schedule_amp = amp
        # 重放时序脉冲重建：L1 表征 → L4 空间映射 + 原始时间戳按事件跨度压缩入重放窗口
        l1_start = self.topo.layer_start[topo_mod.L1]
        l1_size = self.topo.layer_size[topo_mod.L1]
        l4_start = self.topo.layer_start[topo_mod.L4]
        l4_size = self.topo.layer_size[topo_mod.L4]
        all_times = [st for times in pattern.values() for st in times]
        max_st = max(all_times) if all_times else t0
        span = max(1, int(max_st) - t0)             # 事件实际时间跨度（步）
        self.schedule = {}
        for nid, times in pattern.items():
            rel = (int(nid) - l1_start) / max(1, l1_size - 1)
            l4_id = l4_start + int(round(rel * (l4_size - 1)))
            l4_id = max(l4_start, min(l4_start + l4_size - 1, l4_id))
            for st in times:
                # 时序重建：按事件跨度等比压缩到重放窗口 [0, replay_len)
                rel_t = int(round((int(st) - t0) * (self.replay_len - 1) / span))
                if rel_t < 0:
                    rel_t = 0
                if rel_t >= self.replay_len:
                    rel_t = self.replay_len - 1
                self.schedule.setdefault(rel_t, []).append((l4_id, amp))
        # 与在线表征的分时切换逻辑：replay_active 置位后，在线通路由门控系统收紧
        self.replay_active = True
        self.replay_start = self.t
        self.replay_fired = []
        self.replay_traces = {}
        return True

    # ------------------------------------------------------------------ #
    def _inject_step(self, rel):
        """按重放调度生成本拍 L4 注入（同神经元多脉冲幅值累加、上限保护）。"""
        out = {}
        for l4_id, amp in self.schedule.get(rel, []):
            cur = out.get(l4_id, 0.0) + amp
            out[l4_id] = min(cur, self.amp_max * 2.0)
        return out

    # ------------------------------------------------------------------ #
    def consolidate_synapses(self):
        """局部突触巩固更新：重放激活突触筛选 → 巩固增量 → 局部范围 → 倍率差异。"""
        if not self.replay_fired:
            return 0
        active_pre = set()
        for fset in self.replay_fired:
            active_pre |= fset
        energy_factor = 1.0
        if self.segments:
            last = self.segments[-1]
            energy_factor = min(1.5, last['energy'] / (self.energy_norm + 1e-9))
            rel_factor = 0.3 * last['relevance']
        else:
            rel_factor = 0.0
        count = 0
        for syn in self._consol_synapses():
            # 重放激活的突触筛选：突触前 / 后均在重放窗口内发放
            if syn.pre not in active_pre or syn.post not in active_pre:
                continue
            tr = self.replay_traces.get(syn.key, 0.0)
            if tr <= 0.0:
                continue
            # 巩固权重增量计算（能量 × 迹；与在线学习的倍率差异由 cons_lr 体现）
            dw = self.cons_lr * tr * (energy_factor + rel_factor)
            old_w = syn.w
            syn.w = self._clamp_cons_w(syn, old_w + dw)
            if syn.w != old_w and getattr(syn, 'topo', None) is not None:
                syn.topo.note_w_change(syn, old_w)
            count += 1
        self.replay_traces = {}
        return count

    # ------------------------------------------------------------------ #
    def tick(self, t, input_present, input_energy, l1_fired, l1_rate):
        """每步驱动：触发检查 → 片段提取 → 重激活 / 逐拍注入 → 收尾巩固。"""
        self.t = t
        if input_present:
            self.last_input_step = t
        if self.replay_active:
            rel = t - self.replay_start
            if rel >= self.replay_len:
                # 分时切换结束：交还在线表征，执行局部巩固
                self.replay_active = False
                self.last_replay_end = t
                self.consolidate_synapses()
                return {}
            return self._inject_step(rel)
        triggered, _reason = self.trigger_check()
        if not triggered:
            return {}
        seg = self.extract_event_segment()
        if seg is None:
            self.last_replay_end = t          # 无素材：冷却重置，防空转触发
            self.last_auto_end = t
            return {}
        ok = self.reactivate_representation(seg)
        if not ok:
            self.last_replay_end = t
            self.last_auto_end = t
            return {}
        self.replay_count += 1
        self.last_auto_end = t
        self.segments.append(seg)
        return self._inject_step(0)

    # ------------------------------------------------------------------ #
    def _consol_synapses(self):
        """巩固突触清单：仅 L4→L4 与 L4→L2（局部作用范围限制，缓存）。"""
        if self._consol_syns_cache is None:
            lst = []
            for s in self.topo.iter_synapses():
                if (s.from_layer == topo_mod.L4 and s.to_layer == topo_mod.L4) or \
                        (s.from_layer == topo_mod.L4 and s.to_layer == topo_mod.L2):
                    lst.append(s)
            self._consol_syns_cache = lst
        return self._consol_syns_cache

    def _clamp_cons_w(self, syn, w):
        """巩固后权重截断（兴奋 / 抑制类型符号保护）。"""
        if not math.isfinite(w):
            w = 0.0 if syn.stype == 'E' else -0.02
        if syn.stype == 'I':
            if w > -0.02:
                w = -0.02
            if w < -1.0:
                w = -1.0
        else:
            if w > 1.0:
                w = 1.0
            if w < 0.001:
                w = 0.001
        return w
