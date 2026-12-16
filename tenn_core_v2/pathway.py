# -*- coding: utf-8 -*-
"""
pathway.py —— 通路选择与并发调度（竞争 / 量子释放 / 并发 / 仲裁）

模块功能：
    层间投影通路的选择层：各通路按「能量 = 前层发放率 × 平均权重」参与竞争，
    经跨通路侧抑制得到胜出概率分布（保底混合保证不确定性下限）；每个脉冲
    发射时按「通路放行概率 × 囊泡量子释放概率（膜电位驱动）× 错峰相位」做
    概率性选路（禁止固定权重确定性路由）；并发通路数受限、资源按概率分配、
    相位错峰；目标神经元集合重叠的通路按「能量 × 信用」优先级仲裁，
    落败通路挂起 / 降级。

设计依据（万轮归档结论）：
    # ✅ 保留（实验验证：归档结论 H-02 / VESICLE_CLASSICAL_VERDICT ——
        囊泡释放是可解释、可复现的经典随机释放模型：膜电位 → 释放概率 →
        随机采样；概率须连续且有上下限，杜绝 0/1 锁定）
    # ✅ 保留（实验验证：归档结论 H-01 —— 通路侧抑制竞争 + 概率软胜出
        优于硬路由（多通路探索保持 +17%）；VESICLE_PATHWAY 确认通路级概率
        放行有效）
    # ✅ 保留（实验验证：归档结论 H-03 / VESICLE_PHASEGATE —— 错峰相位调度
        消除同拍并发冲突；H-04 冲突仲裁需挂起 / 降级双档而非直接删除）
    # ❌ 剔除（实验验证：归档结论 F-06 —— 固定权重 / 最大权重路由在输入
        消失后通路锁死（无探索自由度），被 H-02 证伪）
"""

import math
from collections import deque

import numpy as np

import topology as topo_mod


class Pathway:
    """层间投影通路：能量 / 概率 / 抑制标记 / 并发资源。"""

    __slots__ = ('name', 'frm', 'to', 'energy', 'prob', 'inhibit_until', 'phase',
                 'boosted', 'share', 'post_set', 'mean_w', 'idle_steps',
                 '_pt', '_pv')

    def __init__(self, name, frm, to, post_set):
        self.name = name
        self.frm = frm
        self.to = to
        self.energy = 0.0
        self.prob = 0.1
        self.inhibit_until = -1
        self.phase = 0
        self.boosted = False
        self.share = 1.0
        self.post_set = set(post_set)
        self.mean_w = 0.3
        self.idle_steps = 0
        self._pt = -1          # 放行概率缓存时刻（拍内不变，缓存在拍粒度）
        self._pv = 0.0


class PathwayScheduler:
    """通路竞争 + 囊泡量子选路 + 并发调度 + 冲突仲裁。"""

    def __init__(self, topo, params=None, rng=None):
        self.topo = topo
        p = {} if params is None else params
        self.rng = rng if rng is not None else np.random.default_rng(7)

        # ---- 显式参数（含义 | 单位 | 基准 | 范围） ----
        self.T_comp = float(p.get('T_comp', 1.5))              # 竞争 softmax 温度 | 1.5 | [0.1, 3]
        self.cross_inh = float(p.get('cross_inh', 0.12))       # 跨通路侧抑制系数 | 0.12 | [0.02, 0.5]
        self.base_mix = float(p.get('base_mix', 0.4))          # 概率分布均匀保底混合 | 0.4
        self.p_floor = float(p.get('p_floor', 0.02))           # 通路概率下限（保探索）| 0.02
        self.p_ceil = float(p.get('p_ceil', 0.9))              # 通路概率上限（保竞争）| 0.9
        self.release_base = float(p.get('release_base', 0.75)) # 基础放行概率（竞争外保底）| 0.75
        self.inhibit_p_thresh = float(p.get('inhibit_p_thresh', 0.05))  # 标记保留阈值（兼容）| 0.05
        self.mark_energy_floor = float(p.get('mark_energy_floor', 0.05))  # 休眠判定能量地板 | 0.05
        self.mark_min_total = float(p.get('mark_min_total', 1.0))         # 标记启用总流量阈值 | 1.0
        self.mark_idle_steps = int(p.get('mark_idle_steps', 15))          # 连续休眠标记阈值 | 步 | 15
        self.suspend_dur = int(p.get('suspend_dur', 5))        # 挂起时长 | 步 | 5
        self.demote_factor = float(p.get('demote_factor', 0.5))  # 降级倍率 | 0.5
        self.max_concurrent = int(p.get('max_concurrent', 4))  # 最大并发通路数 | 4
        self.slot_width = int(p.get('slot_width', 3))          # 错峰相位槽宽 | 步 | 3
        self.overlap_thresh = float(p.get('overlap_thresh', 0.4))  # 资源重叠冲突阈 | 0.4
        self.stagger_min = float(p.get('stagger_min', 0.3))    # 错峰因子下限 | 0.3
        self.p_rel_base = float(p.get('p_rel_base', 0.5))      # 囊泡基础释放概率 | 0.5
        self.v_half = float(p.get('v_half', -55.0))            # 释放概率半激活电位 | mV | -55
        self.k_v = float(p.get('k_v', 12.0))                   # 释放概率斜率 | mV | 12
        self.p_rel_min = float(p.get('p_rel_min', 0.02))       # 释放概率下限（不确定性保底）| 0.02
        self.p_rel_max = float(p.get('p_rel_max', 0.95))       # 释放概率上限（不确定性保底）| 0.95
        self.credit_boost = float(p.get('credit_boost', 0.5))  # 信用优先加成 | 0.5
        self.arbitrate_ratio = float(p.get('arbitrate_ratio', 0.35))  # 仲裁可比性阈值 | 0.35

        # ---- 通路注册（按拓扑中的层间投影对） ----
        self.pathways = []
        self.pathway_by_pair = {}
        for (frm, to) in sorted(topo.conn_prob.keys()):
            name = 'p%d%d_%s' % (frm, to, topo_mod.LAYER_NAMES[frm][:1] + '->' + topo_mod.LAYER_NAMES[to][:1])
            pw = Pathway(name, frm, to, topo.layer_ids(to))
            self.pathways.append(pw)
            self.pathway_by_pair[(frm, to)] = pw
        self.pathway_of_syn = {}
        self.recent_counts = {l: deque(maxlen=10) for l in range(6)}
        self.t = 0
        self.credit = 0
        self.release_decisions = deque(maxlen=200)
        self.arbitrations = []

    # ------------------------------------------------------------------ #
    def set_credit(self, c):
        """环境二元信用信号（输出通路优先级加成用）。"""
        if c > 0:
            self.credit = 1
        elif c < 0:
            self.credit = -1
        else:
            self.credit = 0

    # ------------------------------------------------------------------ #
    def step(self, t, layer_counts):
        """每步调度入口：流量统计 → 通路竞争 → 并发调度 → 冲突仲裁。"""
        self.t = t
        for l in range(6):
            self.recent_counts[l].append(int(layer_counts.get(l, 0)))
        # 各通路平均权重：读拓扑层对增量账本（原实现每拍全扫突触求和，
        # 工程化热点；账本随权重写入/生长/修剪增量维护，数值等价）
        means = self.topo.pair_mean_w()
        for key, pw in self.pathway_by_pair.items():
            if key in means:
                pw.mean_w = means[key]
        probs = self.pathway_competition()
        conflicts = self.concurrent_schedule()
        self.conflict_arbitration(conflicts)
        return probs

    # ------------------------------------------------------------------ #
    def pathway_competition(self):
        """通路竞争：能量 → 侧抑制 → 胜出概率分布 → 休眠通路临时抑制标记。"""
        # 各通路能量值计算：近窗前层发放率 × 通路平均权重
        energies = {}
        for pw in self.pathways:
            hist = list(self.recent_counts[pw.frm])
            rate = float(np.mean(hist)) if hist else 0.0
            pw.energy = rate * pw.mean_w
            energies[pw.name] = pw.energy
        # 竞争抑制（侧抑制）：每通路减去其余通路能量的加权和
        inhibited = {}
        for pw in self.pathways:
            lateral = 0.0
            for q in self.pathways:
                if q is pw:
                    continue
                lateral += self.cross_inh * q.energy
            inhibited[pw.name] = max(pw.energy - lateral, 0.0)
        # 胜出通路概率分布生成：softmax(能量/温度) + 均匀保底混合
        exp_scores = [math.exp(inhibited[pw.name] / max(self.T_comp, 1e-6)) for pw in self.pathways]
        z = sum(exp_scores)
        if z <= 0.0:
            z = 1.0
        probs = []
        for i, pw in enumerate(self.pathways):
            soft = exp_scores[i] / z
            raw = (1.0 - self.base_mix) * soft + self.base_mix * (1.0 / max(1, len(self.pathways)))
            # 不确定性上下限约束
            pp = raw
            if pp > self.p_ceil:
                pp = self.p_ceil
            if pp < self.p_floor:
                pp = self.p_floor
            pw.prob = pp
            probs.append(pp)
        # 临时抑制标记：连续长时休眠（能量低于地板且持续超过阈值步数）的通路
        # 挂起窗口。判据基于“连续休眠计数”而非瞬时概率，避免
        # “挂起→无流量→概率更低→再挂起”的死亡螺旋；一旦源层恢复发放，
        # 能量回升、休眠计数清零，挂起窗口到期后自然恢复放行。
        total_energy = sum(energies.values())
        for pw in self.pathways:
            if pw.energy < self.mark_energy_floor:
                pw.idle_steps += 1
            else:
                pw.idle_steps = 0
            if total_energy > self.mark_min_total and pw.idle_steps > self.mark_idle_steps:
                if pw.inhibit_until < self.t + self.suspend_dur:
                    pw.inhibit_until = self.t + self.suspend_dur
        return probs

    # ------------------------------------------------------------------ #
    def quantum_release_route(self, v_pre):
        """囊泡量子选路概率：膜电位 → 释放概率公式 → 随机采样 → 选路结果。"""
        # 囊泡释放概率公式（基于突触前膜电位的 S 形曲线）
        z = (float(v_pre) - self.v_half) / max(self.k_v, 1e-6)
        p_rel = self.p_rel_base * (1.0 + math.tanh(z))
        # 不确定性上下限约束（杜绝 0/1 锁定，保留量子自由度）
        if p_rel > self.p_rel_max:
            p_rel = self.p_rel_max
        if p_rel < self.p_rel_min:
            p_rel = self.p_rel_min
        # 量子随机采样实现
        u = self.rng.random()
        release = bool(u < p_rel)
        # 选路结果输出（记入统计账本）
        self.release_decisions.append((self.t, float(v_pre), p_rel, 1 if release else 0))
        return release

    # ------------------------------------------------------------------ #
    def concurrent_schedule(self):
        """子回路并发调度：并发数限制 → 资源分配 → 时序错峰 → 冲突检测。"""
        # 最大并发数限制：按概率降序取前 k 条（挂起中的通路不参与）
        eligible = [pw for pw in self.pathways if self.t >= pw.inhibit_until]
        order = sorted(eligible, key=lambda pw: pw.prob, reverse=True)
        top = order[:self.max_concurrent]
        z = sum(pw.prob for pw in top)
        if z <= 0.0:
            z = 1.0
        for pw in self.pathways:
            pw.boosted = False
            pw.share = 1.0
        for idx, pw in enumerate(top):
            pw.boosted = True
            # 通路资源分配计算：按胜出概率占比分配释放资源
            pw.share = pw.prob / z
            # 时序错峰调度：相位序号 → 三角错峰窗口
            pw.phase = idx
        # 冲突检测：资源重叠（目标神经元集合重叠率）判定
        conflicts = []
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                a, b = top[i], top[j]
                if not a.post_set or not b.post_set:
                    continue
                overlap = len(a.post_set & b.post_set) / float(min(len(a.post_set), len(b.post_set)))
                if overlap > self.overlap_thresh:
                    conflicts.append((a, b, overlap))
        return conflicts

    # ------------------------------------------------------------------ #
    def conflict_arbitration(self, conflicts):
        """冲突仲裁：资源重叠 / 时序冲突 → 优先级计算 → 挂起 / 降级。"""
        decisions = []
        for a, b, overlap in conflicts:
            # 优先级计算：能量 × 信用加成（输出通路在成功信用下加权）
            pa = a.energy * (1.0 + (self.credit_boost if (self.credit == 1 and a.to == topo_mod.L5) else 0.0))
            pb = b.energy * (1.0 + (self.credit_boost if (self.credit == 1 and b.to == topo_mod.L5) else 0.0))
            # 冲突强度判定：优先级悬殊（支配通路）时不构成真实冲突，不做挂起/降级
            hi = max(pa, pb)
            if hi <= 0.0:
                # 双方空闲：无仲裁动作（零值保护）
                decisions.append({'t': self.t, 'winner': a.name, 'loser': b.name,
                                  'overlap': overlap, 'pa': pa, 'pb': pb, 'action': 'idle'})
                continue
            if min(pa, pb) / hi < self.arbitrate_ratio:
                decisions.append({'t': self.t, 'winner': (a if pa >= pb else b).name,
                                  'loser': (b if pa >= pb else a).name, 'overlap': overlap,
                                  'pa': pa, 'pb': pb, 'action': 'dominate'})
                continue
            if pa >= pb:
                winner, loser = a, b
            else:
                winner, loser = b, a
            # 落败通路处置：重度重叠且优先级紧咬 → 挂起（禁放窗口）；
            # 否则仅降级（概率折半，保留基础放行与量子探索）
            tight = min(pa, pb) / hi
            if overlap >= 0.7 and tight >= 0.6:
                loser.boosted = False
                if loser.inhibit_until < self.t + self.suspend_dur:
                    loser.inhibit_until = self.t + self.suspend_dur
                action = 'suspend'
            else:
                loser.boosted = False
                loser.prob = max(loser.prob * self.demote_factor, self.p_floor)
                action = 'demote'
            # 仲裁结果输出
            decisions.append({'t': self.t, 'winner': winner.name, 'loser': loser.name,
                              'overlap': overlap, 'pa': pa, 'pb': pb, 'action': action})
        self.arbitrations.extend(decisions)
        # 观测账本定量裁剪（工程化 #706）：每拍最多数条，无上限会长跑线性涨。
        if len(self.arbitrations) > 3000:
            del self.arbitrations[:1000]
        return decisions

    # ------------------------------------------------------------------ #
    def stagger_factor(self, pw, t):
        """错峰因子：按通路相位在调度周期内做三角窗口起伏（时序错峰）。"""
        if not pw.boosted:
            return 1.0
        cycle = max(1, self.max_concurrent) * self.slot_width
        phase_pos = ((t % cycle) + pw.phase * self.slot_width) % cycle
        mid = cycle / 2.0
        f = 1.0 - abs(phase_pos - mid) / mid
        if f < 0.0:
            f = 0.0
        return self.stagger_min + (1.0 - self.stagger_min) * (0.5 + 0.5 * f)

    # ------------------------------------------------------------------ #
    def release_prob(self, syn, neuron, t):
        """突触放行概率：基础放行 × 并发资源加成（份额） × 错峰因子（0~1 连续）。"""
        pw = self.pathway_of_syn.get(syn.key)
        if pw is None:
            key = (syn.from_layer, syn.to_layer)
            pw = self.pathway_by_pair.get(key)
            self.pathway_of_syn[syn.key] = pw
        if pw is None:
            return 0.0
        # 拍内缓存：放行概率只依赖 (通路, 拍)，与具体突触无关。同一拍内每条
        # 出边都要算一次，这是发放密集时的热点；按拍缓存后每通路每拍只算一次。
        # 安全性：boosted / share / phase / inhibit_until 均在 scheduler.step 内
        # 于本拍 _emit 之前定型，拍内不再变化。
        if pw._pt == t:
            return pw._pv
        # 挂起 / 临时抑制标记：直接不释放
        if t < pw.inhibit_until:
            pw._pt = t
            pw._pv = 0.0
            return 0.0
        # 基础放行概率（竞争之外的活动保底，量子不确定性仍由 release_route 承担）
        p = self.release_base
        if pw.boosted:
            # 通路资源分配加成：份额越大加成越高（上限保护）
            p = p * (1.0 + pw.share)
            p = p * self.stagger_factor(pw, t)       # 时序错峰（仅并发集内）
        # 概率上下限保护
        if p > 0.95:
            p = 0.95
        if p < 0.02:
            p = 0.02
        pw._pt = t
        pw._pv = p
        return p
