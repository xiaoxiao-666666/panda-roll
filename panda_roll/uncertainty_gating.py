# -*- coding: utf-8 -*-
"""
uncertainty_gating.py —— 门控与稳态（八类真实门 + 不确定性调制 + E-I/饱和）

职责：
    在冻结门控之上补齐八类门：输入、概念绑定、记忆读写、目标进入、推理、
    探索、重放、输出，各自「信号强度 → 动态阈值（含不确定性调制）→
    0~1 连续增益 → 加权放行 → 记录」；兴奋-抑制平衡、阈值自适应、增益
    上限与饱和保护显式处理。所有增益写入共享状态，被注入/账本/推理/
    输出真实读取。禁止布尔冒充门控。

本文件不是什么：
    - 不是开关盒：每门连续增益 + 三支以上分支；
    - 不是统计接管：门只缩放信号，不改写中心表征与突触。

✅ 保留（F-01 连续增益、F-02 E-I 平衡、F-05 信用调制输出）
➕ 新增（推导依据：G-03 三档决策 → 不确定性提升阈值；台账
    「冲突下收紧绑定」结论 → 冲突调制概念绑定门）
"""

import math
from collections import deque

import numpy as np


class UncertaintyGating:
    """八类不确定性调制门：连续增益 + 稳态保护。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.gate_temp = float(p.get('ug_temp', 0.08))        # 门温度 | 0.08
        self.thr = {'input': 0.3, 'bind': 0.2, 'mem_write': 0.25,
                    'mem_read': 0.2, 'goal': 0.3, 'reason': 0.25,
                    'explore': 0.2, 'replay': 0.2, 'output': 0.25}
        self.k_uncertain = float(p.get('ug_k_unc', 1.5))      # 不确定性收紧系数 | 1.5
        self.k_conflict = float(p.get('ug_k_conf', 1.2))      # 冲突收紧系数 | 1.2
        self.adapt_rate = float(p.get('ug_adapt', 0.002))     # 阈值自适应 | 0.002
        self.gains = {k: 0.0 for k in self.thr}
        self.hist = {k: deque(maxlen=200) for k in self.thr}
        self.t = 0

    # ------------------------------------------------------------------ #
    def _strength(self, signal):
        arr = np.asarray(signal, dtype=float).ravel()
        if arr.size == 0:
            return 0.0, 0.0
        return float(np.mean(np.abs(arr))), float(np.max(np.abs(arr)))

    def _gain(self, strength, thr):
        """连续增益三支：无信号/过载/常态。"""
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

    def _adapt(self, key, gain):
        thr = self.thr[key]
        self.thr[key] = thr + self.adapt_rate * (gain - 0.5) * thr
        if self.thr[key] < 0.02:
            self.thr[key] = 0.02
        if self.thr[key] > 2.0:
            self.thr[key] = 2.0

    def _uncertainty(self):
        """当前不确定性（元认知状态，真实读取）。"""
        meta = getattr(self.contract.model, 'meta_states', {})
        return min(1.0, 0.4 * float(meta.get('uncertain_count', 0)) / 3.0 +
                   0.6 * float(meta.get('abstain', False)))

    def _conflict(self):
        return min(1.0, 0.5 * len(self.contract.concept_mgr().conflict_concepts()))

    # ------------------------------------------------------------------ #
    def input_gate(self, signal):
        strength, peak = self._strength(signal)
        thr = self.thr['input'] * (1.0 + self.k_uncertain * self._uncertainty())
        if strength <= 1e-9 or peak <= 0.0:
            g = 0.0
        elif self._conflict() > 0.5:
            g = 0.4                                    # 冲突期输入收紧分支
        else:
            g = self._gain(strength, thr)
        self.gains['input'] = g
        self.hist['input'].append((strength, thr, g))
        self._adapt('input', g)
        return g

    def concept_bind_gate(self, signal):
        strength, peak = self._strength(signal)
        thr = self.thr['bind'] * (1.0 + self.k_conflict * self._conflict())
        if strength <= 1e-9 or peak <= 0.0:
            g = 0.0
        elif self._conflict() > 0.0:
            g = 0.5 * self._gain(strength, thr)        # 冲突期绑定折半
        else:
            g = self._gain(strength, thr)
        self.gains['bind'] = g
        self.hist['bind'].append((strength, thr, g))
        self._adapt('bind', g)
        return g

    def memory_gates(self, write_signal, read_signal):
        """记忆读写门：写（绑定证据）读（回忆请求）分别真实计算。"""
        ws, wp = self._strength(write_signal)
        rs, rp = self._strength(read_signal)
        u = self._uncertainty()
        gw = 0.0 if ws <= 1e-9 else self._gain(ws, self.thr['mem_write'])
        gr = 0.0 if rs <= 1e-9 else self._gain(
            rs, self.thr['mem_read'] * (1.0 - 0.3 * u))   # 不确定时放宽读门
        self.gains['mem_write'] = gw
        self.gains['mem_read'] = gr
        self.hist['mem_write'].append((ws, gw))
        self.hist['mem_read'].append((rs, gr))
        self._adapt('mem_write', gw)
        self._adapt('mem_read', gr)
        return gw, gr

    def goal_gate(self, signal):
        strength, peak = self._strength(signal)
        u = self._uncertainty()
        thr = self.thr['goal'] * (1.0 + 0.8 * u)
        g = 0.0 if strength <= 1e-9 else self._gain(strength, thr)
        self.gains['goal'] = g
        self.hist['goal'].append((strength, thr, g))
        self._adapt('goal', g)
        return g

    def reasoning_gate(self, signal, confidence):
        strength, peak = self._strength(signal)
        thr = self.thr['reason'] * (2.0 - min(1.0, float(confidence)))
        if strength <= 1e-9 or peak <= 0.0:
            g = 0.0
        elif float(confidence) < 0.4:
            g = 0.3                                    # 低置信：推理门收紧分支
        else:
            g = self._gain(strength, thr)
        self.gains['reason'] = g
        self.hist['reason'].append((strength, thr, g))
        self._adapt('reason', g)
        return g

    def explore_gate(self, signal):
        strength, peak = self._strength(signal)
        g = 0.0 if strength <= 1e-9 else self._gain(strength, self.thr['explore'])
        self.gains['explore'] = g
        self.hist['explore'].append((strength, g))
        self._adapt('explore', g)
        return g

    def replay_gate(self, signal):
        strength, peak = self._strength(signal)
        thr = self.thr['replay'] * (1.0 + self.k_conflict * self._conflict())
        g = 0.0 if strength <= 1e-9 else self._gain(strength, thr)
        self.gains['replay'] = g
        self.hist['replay'].append((strength, thr, g))
        self._adapt('replay', g)
        return g

    def output_gate(self, signal, abstain):
        strength, peak = self._strength(signal)
        if abstain:
            g = 0.0                                    # abstain：输出闸断（真实拒答）
        elif strength <= 1e-9 or peak <= 0.0:
            g = 0.0
        elif self.contract.gating_sys().credit == 1:
            g = min(1.0, self._gain(strength, self.thr['output'] * 0.7) + 0.1)
        else:
            g = self._gain(strength, self.thr['output'])
        self.gains['output'] = g
        self.hist['output'].append((strength, g))
        self._adapt('output', g)
        return g

    # ------------------------------------------------------------------ #
    def ei_and_saturation(self):
        """E-I 平衡委托冻结门控；饱和保护：全部增益显式截断。"""
        self.contract.gating_sys().ei_balance()
        for k in self.gains:
            if self.gains[k] > 1.0:
                self.gains[k] = 1.0
            if self.gains[k] < 0.0:
                self.gains[k] = 0.0
        return dict(self.gains)
