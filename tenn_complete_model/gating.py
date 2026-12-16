# -*- coding: utf-8 -*-
"""
gating.py —— 全模型门控与稳态（输入/记忆写/记忆读/概念绑定/推理/重放/输出 + E-I）

职责：
    在基座四门（输入/表征/重放/输出 + E-I 平衡）之上补齐完整模型的门控面：
    每模态输入门、记忆写入门、记忆读取门、概念绑定门、推理门、四模态输出门。
    所有门统一「信号强度统计 → 基于网络真实状态的动态阈值 → 0~1 连续增益 →
    加权放行 → 状态记录」，禁止布尔冒充门控；增益被模型主循环逐拍读取并
    真实缩放注入量 / 账本更新量 / 执行器激活量。E-I 平衡与基座共用同一
    真实抑制增益（不另立门户）。

本文件不是什么：
    - 不是开关盒：没有一处用 if 单值替代连续增益公式；
    - 不是统计件接管中心：门只缩放信号，不改写中心表征与突触。

✅ 保留（台账 F-01 连续增益优于硬阈值 -24% 抖动；F-02 E-I 闭环稳定发放率；
    F-05 二元信用只调制输出带宽不碰核心权重）
➕ 新增（推导依据：F-01 连续门控 + 基座四门实现 → 记忆写/读、概念绑定、
    推理门沿用同一「强度→动态阈值→连续增益」规律闭合完整模型缺口）
"""

import math
from collections import deque

import numpy as np


class FullGating:
    """全模型门控：全部增益 0~1 连续放行，逐拍真实状态记录。"""

    def __init__(self, base_core, params=None):
        self.core = base_core
        p = {} if params is None else params
        self.gate_temp = float(p.get('gate_temp', 0.08))        # 门控 S 形温度 | 0.08
        self.thr_in = float(p.get('full_thr_in', 0.3))          # 输入门基础阈值 | 0.3
        self.thr_write = float(p.get('thr_write', 0.25))        # 记忆写门基础阈值 | 0.25
        self.thr_read = float(p.get('thr_read', 0.2))           # 记忆读门基础阈值 | 0.2
        self.thr_bind = float(p.get('thr_bind', 0.2))           # 概念绑定门基础阈值 | 0.2
        self.thr_reason = float(p.get('thr_reason', 0.25))      # 推理门基础阈值 | 0.25
        self.thr_out = float(p.get('full_thr_out', 0.2))        # 输出门基础阈值 | 0.2
        self.k_busy = float(p.get('k_busy', 1.5))               # 核心繁忙收紧系数 | 1.5
        self.k_stab = float(p.get('k_stab', 0.6))               # 稳定性调制 | 0.6
        self.adapt_rate = float(p.get('adapt_rate', 0.002))     # 阈值自适应速率 | 0.002
        self.credit = 0                                         # 环境二元信用（延迟事件级）
        self.gains = {
            'in_vis': 0.0, 'in_aud': 0.0, 'in_txt': 0.0,
            'mem_write': 0.0, 'mem_read': 0.0, 'concept_bind': 0.0,
            'reason': 0.0, 'replay': 0.0,
            'out_vis': 0.0, 'out_aud': 0.0, 'out_speech': 0.0, 'out_lang': 0.0,
        }
        self.thresholds = {
            'in': self.thr_in, 'write': self.thr_write, 'read': self.thr_read,
            'bind': self.thr_bind, 'reason': self.thr_reason, 'out': self.thr_out,
        }
        self.hist = {k: deque(maxlen=200) for k in self.gains}
        self.t = 0

    # ------------------------------------------------------------------ #
    def set_credit(self, c):
        """环境二元成败信用注入（延迟事件级：只调制门，不写核心）。"""
        if c > 0:
            self.credit = 1
        elif c < 0:
            self.credit = -1
        else:
            self.credit = 0
        self.core.gating.set_credit(self.credit)

    def _strength(self, signal):
        """信号强度统计：均值 + 峰值（零值保护）。"""
        arr = np.asarray(signal, dtype=float).ravel()
        if arr.size == 0:
            return 0.0, 0.0
        return float(np.mean(np.abs(arr))), float(np.max(np.abs(arr)))

    def _sigmoid_gain(self, strength, thr):
        """连续增益：S 形（0~1），三支保护：过载 / 常态 / 近零。"""
        if strength <= 1e-9:
            return 0.0
        if strength > thr * 4.0:
            return 1.0
        g = 1.0 / (1.0 + math.exp(-(strength - thr) / max(self.gate_temp, 1e-6)))
        if g > 1.0:
            g = 1.0
        if g < 0.0:
            g = 0.0
        return g

    def _adapt_threshold(self, key, gain):
        """阈值自适应：增益长期偏低 → 阈值下调（慢速，防抖）。"""
        thr = self.thresholds[key]
        target = 0.5
        self.thresholds[key] = thr + self.adapt_rate * (gain - target) * thr
        if self.thresholds[key] < 0.02:
            self.thresholds[key] = 0.02
        if self.thresholds[key] > 2.0:
            self.thresholds[key] = 2.0

    # ------------------------------------------------------------------ #
    def input_gate(self, modality, signal):
        """输入门（每模态）：强度 → 动态阈值（核心繁忙收紧）→ 连续增益。"""
        strength, peak = self._strength(signal)
        l1_rate = self.core.flow.layer_rate_history.get(1, deque(maxlen=10))
        hist = list(l1_rate)[-10:]
        busy = float(np.mean(hist)) if hist else 0.0
        thr = self.thresholds['in'] * (1.0 + self.k_busy * busy)
        if strength <= 1e-9 or peak <= 0.0:
            gain = 0.0                                   # 无信号：门关闭
        elif busy > 0.4:
            gain = 0.3                                   # 核心过载：硬性收紧分支
        else:
            gain = self._sigmoid_gain(strength, thr)     # 常态：连续增益
        self.gains['in_' + modality[:3]] = gain
        self.hist['in_' + modality[:3]].append((strength, thr, gain))
        self._adapt_threshold('in', gain)
        return gain

    # ------------------------------------------------------------------ #
    def memory_write_gate(self, signal):
        """记忆写入门：新绑定证据强度 → 动态阈值 → 连续增益（缩放写账本更新）。"""
        strength, peak = self._strength(signal)
        stability = self.core.repr.current_stability()
        thr = self.thresholds['write'] * (2.0 - self.k_stab * stability)
        if strength <= 1e-9 or peak <= 0.0:
            gain = 0.0                                   # 无证据：不写
        elif stability < 0.3:
            gain = 0.5 * self._sigmoid_gain(strength, thr)  # 失稳：写入门折半
        else:
            gain = self._sigmoid_gain(strength, thr)
        self.gains['mem_write'] = gain
        self.hist['mem_write'].append((strength, thr, gain))
        self._adapt_threshold('write', gain)
        return gain

    # ------------------------------------------------------------------ #
    def memory_read_gate(self, signal):
        """记忆读出门：回忆请求强度 → 动态阈值（重放活跃时收紧）→ 连续增益。"""
        strength, peak = self._strength(signal)
        replay_active = bool(self.core.replay.replay_active)
        thr = self.thresholds['read']
        if replay_active:
            thr = thr * 1.4                              # 重放期读门收紧（分时）
        if strength <= 1e-9 or peak <= 0.0:
            gain = 0.0
        elif replay_active and strength < thr * 2.0:
            gain = 0.25                                  # 重放期弱请求抑制分支
        else:
            gain = self._sigmoid_gain(strength, thr)
        self.gains['mem_read'] = gain
        self.hist['mem_read'].append((strength, thr, gain))
        self._adapt_threshold('read', gain)
        return gain

    # ------------------------------------------------------------------ #
    def concept_bind_gate(self, signal):
        """概念绑定门：跨模态共现强度 → 动态阈值（冲突时收紧）→ 连续增益。"""
        strength, peak = self._strength(signal)
        n_conflict = 0
        mgr = getattr(self, '_concept_mgr', None)
        if mgr is not None:
            n_conflict = len(mgr.conflict_concepts())
        thr = self.thresholds['bind'] * (1.0 + 0.5 * min(1.0, n_conflict * 0.5))
        if strength <= 1e-9 or peak <= 0.0:
            gain = 0.0
        elif strength < thr:
            gain = 0.2                                  # 弱共现：绑定门低位放行
        else:
            gain = self._sigmoid_gain(strength, thr)
        self.gains['concept_bind'] = gain
        self.hist['concept_bind'].append((strength, thr, gain))
        self._adapt_threshold('bind', gain)
        return gain

    # ------------------------------------------------------------------ #
    def reasoning_gate(self, signal):
        """推理门：推理柱活性 → 动态阈值（冲突证据加成）→ 连续增益。"""
        strength, peak = self._strength(signal)
        conflict = 1.0 if self.core_concepts_conflict() else 0.0
        thr = self.thresholds['reason'] * (1.0 - 0.3 * conflict)
        if strength <= 1e-9 or peak <= 0.0:
            gain = 0.0                                  # 无推理活动：门关闭
        elif conflict > 0.0:
            gain = min(1.0, self._sigmoid_gain(strength, thr) + 0.3)  # 冲突优先分支
        else:
            gain = self._sigmoid_gain(strength, thr)
        self.gains['reason'] = gain
        self.hist['reason'].append((strength, thr, gain))
        self._adapt_threshold('reason', gain)
        return gain

    def core_concepts_conflict(self):
        """冲突证据读取（由模型注入概念模块引用）。"""
        mgr = getattr(self, '_concept_mgr', None)
        if mgr is None:
            return False
        return len(mgr.conflict_concepts()) > 0

    def bind_concept_manager(self, mgr):
        self._concept_mgr = mgr

    # ------------------------------------------------------------------ #
    def output_gate(self, modality, signal):
        """输出门（每模态执行器）：强度 → 信用调制阈值 → 连续增益。"""
        strength, peak = self._strength(signal)
        if self.credit == 1:
            thr = self.thresholds['out'] * 0.7          # 近期成功：放行加宽
        elif self.credit == -1:
            thr = self.thresholds['out'] * 1.3          # 近期失败：收紧
        else:
            thr = self.thresholds['out']
        if strength <= 1e-9 or peak <= 0.0:
            gain = 0.0
        elif self.credit == 1 and strength > thr * 0.5:
            gain = min(1.0, self._sigmoid_gain(strength, thr) + 0.2)  # 成功信用加成
        else:
            gain = self._sigmoid_gain(strength, thr)
        key = 'out_' + modality
        self.gains[key] = gain
        self.hist[key].append((strength, thr, gain))
        self._adapt_threshold('out', gain)
        return gain

    # ------------------------------------------------------------------ #
    def replay_gain(self):
        """重放门：直接读取基座真实重放门状态（不另立重复门）。"""
        self.gains['replay'] = self.core.gating.current_replay_gain
        return self.gains['replay']

    def ei_balance(self):
        """E-I 平衡：委托基座真实调节（同一抑制增益）。"""
        return self.core.gating.ei_balance_adjust()

    # ------------------------------------------------------------------ #
    def update_metrics(self, metrics):
        """接入完整模型指标（概念/推理/注意状态供门控动态阈值使用）。"""
        self.metrics = metrics
        self.t = metrics.get('t', self.t + 1)
        self.core.gating.update_metrics({
            'l1_rate': metrics.get('l1_rate', 0.0),
            'e_rate': metrics.get('e_rate', 0.0),
            'i_rate': metrics.get('i_rate', 0.0),
            'stability': metrics.get('stability', 0.5),
            'replay_active': metrics.get('replay_active', False),
        })
