# -*- coding: utf-8 -*-
"""
pathway.py —— 内生选路与并发（扩展通路：感知/回忆/思考/输出，量子释放保留）

职责：
    为完整模型的内生通路（三模态感知注入、记忆回忆、推理思考、四路输出）
    实现与基座同一套已验证选路机制：能量 = 流量 × 平均连接强度 → 跨通路
    侧抑制 → softmax 概率分布（均匀保底混合）→ 连续长时休眠标记（防死亡
    螺旋）→ 前 k 条资源加成与相位错峰 → 资源重叠冲突按「能量 × 信用」
    仲裁（支配判定 / 降级 / 挂起三档）→ 每次发射按膜电位驱动量子释放
    采样（上下限保护，禁止 0/1 锁定）。基座核心 6 层通路仍由基座
    PathwayScheduler 负责，本类不触碰。

本文件不是什么：
    - 不是固定权重/最大权重/频次排序路由（台账 F-06 证伪）；
    - 不是硬编码通路开关：所有放行都是概率性的，且被下一拍真实消费。

✅ 保留（台账 H-01/H-02/H-03/H-04 + VESICLE_CLASSICAL_VERDICT：
    竞争软胜出 / 膜电位量子释放 / 错峰调度 / 冲突仲裁双档）
✅ 保留（基座实践结论：休眠标记必须用连续空闲计数，防止
    “挂起→无流量→概率更低→再挂起”死亡螺旋）
"""

import math
from collections import deque

import numpy as np


class ExtendedPathway:
    """内生通路：能量 / 概率 / 挂起窗口 / 资源份额 / 空闲计数。"""

    def __init__(self, name, kind):
        self.name = name
        self.kind = kind          # 'input' | 'recall' | 'thought' | 'output'
        self.energy = 0.0
        self.prob = 0.1
        self.inhibit_until = -1
        self.boosted = False
        self.share = 1.0
        self.phase = 0
        self.mean_w = 0.5
        self.idle_steps = 0


class FullPathwayScheduler:
    """完整模型内生通路调度（基座通路之外的通路，机制与基座一致）。"""

    def __init__(self, params=None, rng=None):
        p = {} if params is None else params
        self.rng = rng if rng is not None else np.random.default_rng(11)
        self.T_comp = float(p.get('T_comp', 1.5))            # 竞争温度 | 1.5
        self.cross_inh = float(p.get('cross_inh', 0.12))     # 侧抑制系数 | 0.12
        self.base_mix = float(p.get('base_mix', 0.4))        # 均匀保底混合 | 0.4
        self.p_floor = float(p.get('p_floor', 0.02))         # 概率下限 | 0.02
        self.p_ceil = float(p.get('p_ceil', 0.9))            # 概率上限 | 0.9
        self.release_base = float(p.get('release_base', 0.75))  # 基础放行 | 0.75
        self.mark_energy_floor = float(p.get('mark_energy_floor', 0.05))  # 休眠地板 | 0.05
        self.mark_min_total = float(p.get('mark_min_total', 1.0))        # 标记总流量阈 | 1.0
        self.mark_idle_steps = int(p.get('mark_idle_steps', 15))         # 休眠标记步数 | 15
        self.suspend_dur = int(p.get('suspend_dur', 5))       # 挂起时长 | 步 | 5
        self.demote_factor = float(p.get('demote_factor', 0.5))  # 降级倍率 | 0.5
        self.max_concurrent = int(p.get('max_concurrent', 2))  # 最大并发 | 2
        self.slot_width = int(p.get('slot_width', 3))          # 错峰槽宽 | 3
        self.overlap_thresh = float(p.get('overlap_thresh', 0.4))  # 冲突重叠阈 | 0.4
        self.stagger_min = float(p.get('stagger_min', 0.4))    # 错峰下限 | 0.4
        self.arbitrate_ratio = float(p.get('arbitrate_ratio', 0.35))  # 仲裁可比性 | 0.35
        self.p_rel_base = float(p.get('p_rel_base', 1.2))      # 量子释放基准 | 1.2
        self.v_half = float(p.get('v_half', -52.0))            # 释放半激活电位 | mV
        self.k_v = float(p.get('k_v', 6.0))                    # 释放斜率 | mV
        self.p_rel_min = float(p.get('p_rel_min', 0.05))       # 释放下限（不确定性保底）
        self.p_rel_max = float(p.get('p_rel_max', 0.95))       # 释放上限（不确定性保底）
        self.credit_boost = float(p.get('credit_boost', 0.5))  # 信用加成 | 0.5
        self.credit = 0
        self.pathways = [
            ExtendedPathway('p_in_vis', 'input'), ExtendedPathway('p_in_aud', 'input'),
            ExtendedPathway('p_in_txt', 'input'), ExtendedPathway('p_recall', 'recall'),
            ExtendedPathway('p_thought', 'thought'),
            ExtendedPathway('p_out_vis', 'output'), ExtendedPathway('p_out_aud', 'output'),
            ExtendedPathway('p_out_speech', 'output'), ExtendedPathway('p_out_lang', 'output'),
        ]
        self.by_name = {pw.name: pw for pw in self.pathways}
        self.recent_traffic = {pw.name: deque(maxlen=10) for pw in self.pathways}
        self.t = 0
        self.arbitrations = []

    # ------------------------------------------------------------------ #
    def set_credit(self, c):
        if c > 0:
            self.credit = 1
        elif c < 0:
            self.credit = -1
        else:
            self.credit = 0

    # ------------------------------------------------------------------ #
    def step(self, t, traffic, mean_weights):
        """每步调度：流量与平均连接强度 → 能量 → 竞争 → 并发 → 仲裁。"""
        self.t = int(t)
        for pw in self.pathways:
            self.recent_traffic[pw.name].append(float(traffic.get(pw.name, 0.0)))
            if pw.name in mean_weights:
                pw.mean_w = float(mean_weights[pw.name])
        self._competition()
        self._concurrent_schedule()
        return {pw.name: pw.prob for pw in self.pathways}

    # ------------------------------------------------------------------ #
    def _competition(self):
        """通路竞争：能量 → 侧抑制 → softmax + 保底混合 → 概率。"""
        energies = {}
        for pw in self.pathways:
            hist = list(self.recent_traffic[pw.name])
            rate = float(np.mean(hist)) if hist else 0.0
            pw.energy = rate * pw.mean_w
            energies[pw.name] = pw.energy
        inhibited = {}
        for pw in self.pathways:
            lateral = sum(self.cross_inh * q.energy for q in self.pathways if q is not pw)
            inhibited[pw.name] = max(pw.energy - lateral, 0.0)
        exp_scores = [math.exp(inhibited[pw.name] / max(self.T_comp, 1e-6))
                      for pw in self.pathways]
        z = sum(exp_scores) or 1.0
        for i, pw in enumerate(self.pathways):
            soft = exp_scores[i] / z
            raw = (1.0 - self.base_mix) * soft + self.base_mix * (1.0 / len(self.pathways))
            pp = raw
            if pp > self.p_ceil:
                pp = self.p_ceil
            if pp < self.p_floor:
                pp = self.p_floor
            pw.prob = pp
        # 连续长时休眠标记（防死亡螺旋：空闲计数，激活即清零）
        total_energy = sum(energies.values())
        for pw in self.pathways:
            if pw.energy < self.mark_energy_floor:
                pw.idle_steps += 1
            else:
                pw.idle_steps = 0
            if total_energy > self.mark_min_total and pw.idle_steps > self.mark_idle_steps:
                if pw.inhibit_until < self.t + self.suspend_dur:
                    pw.inhibit_until = self.t + self.suspend_dur

    # ------------------------------------------------------------------ #
    def _concurrent_schedule(self):
        """并发调度：前 k 条资源加成与错峰相位 + 冲突仲裁（支配/降级/挂起）。"""
        eligible = [pw for pw in self.pathways if self.t >= pw.inhibit_until]
        order = sorted(eligible, key=lambda pw: pw.prob, reverse=True)
        top = order[:self.max_concurrent]
        z = sum(pw.prob for pw in top) or 1.0
        for pw in self.pathways:
            pw.boosted = False
            pw.share = 1.0
        for idx, pw in enumerate(top):
            pw.boosted = True
            pw.share = pw.prob / z
            pw.phase = idx
        # 冲突检测：同 kind 通路资源重叠（输出通路共享执行器带宽）
        conflicts = []
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                a, b = top[i], top[j]
                if a.kind == b.kind and a.kind in ('output', 'input'):
                    conflicts.append((a, b, 0.6))
        for a, b, overlap in conflicts:
            pa = a.energy * (1.0 + (self.credit_boost if self.credit == 1 else 0.0))
            pb = b.energy * (1.0 + (self.credit_boost if self.credit == 1 else 0.0))
            hi = max(pa, pb)
            if hi <= 0.0:
                action = 'idle'
            elif min(pa, pb) / hi < self.arbitrate_ratio:
                action = 'dominate'
            elif overlap >= 0.7 and min(pa, pb) / hi >= 0.6:
                loser = a if pa < pb else b
                loser.boosted = False
                if loser.inhibit_until < self.t + self.suspend_dur:
                    loser.inhibit_until = self.t + self.suspend_dur
                action = 'suspend'
            else:
                loser = a if pa < pb else b
                loser.boosted = False
                loser.prob = max(loser.prob * self.demote_factor, self.p_floor)
                action = 'demote'
            self.arbitrations.append((self.t, a.name, b.name, action))
            # 观测账本定量裁剪（工程化 #706）：仲裁记录每拍一条，无上限会长跑线性涨。
            if len(self.arbitrations) > 3000:
                del self.arbitrations[:1000]

    # ------------------------------------------------------------------ #
    def quantum_release_route(self, v_pre):
        """囊泡量子选路：膜电位 → 释放概率 → 采样（上下限保护）。"""
        z = (float(v_pre) - self.v_half) / max(self.k_v, 1e-6)
        p_rel = self.p_rel_base * (1.0 + math.tanh(z))
        if p_rel > self.p_rel_max:
            p_rel = self.p_rel_max
        if p_rel < self.p_rel_min:
            p_rel = self.p_rel_min
        return bool(self.rng.random() < p_rel)

    # ------------------------------------------------------------------ #
    def release(self, name, v_pre=-50.0):
        """通路放行判定：挂起→0；基础放行 × 资源加成 × 错峰 × 量子采样。"""
        pw = self.by_name.get(name)
        if pw is None:
            return False
        if self.t < pw.inhibit_until:
            return False
        p = self.release_base
        if pw.boosted:
            p = p * (1.0 + pw.share)
            cycle = max(1, self.max_concurrent) * self.slot_width
            pos = ((self.t % cycle) + pw.phase * self.slot_width) % cycle
            mid = cycle / 2.0
            f = 1.0 - abs(pos - mid) / mid
            f = max(0.0, f)
            stagger = self.stagger_min + (1.0 - self.stagger_min) * (0.5 + 0.5 * f)
            p = p * stagger
        if p > 0.95:
            p = 0.95
        if p < 0.02:
            p = 0.02
        if self.rng.random() >= p:
            return False
        return self.quantum_release_route(v_pre)
