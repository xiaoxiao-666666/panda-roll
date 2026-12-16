# -*- coding: utf-8 -*-
"""
global_workspace.py —— 全局调度（自下而上竞争 + 自上而下递归，胜出内容全链共享）

职责：
    六个专门处理件的产出（感知新异、概念冲突、WM 目标、记忆线索、推理
    结论、不确定性）由脉冲竞标细胞经侧抑制竞争进入全局工作空间；同时
    当前目标经递归偏置（自上而下）调制竞标能量。胜出内容写入共享工作
    空间账本 workspace，并被下一拍的注意、门控、记忆读写、输出真实读取
    （决定注入预算与输出组织）。自下而上与自上而下同时存在，禁止只做
    一个方向。

本文件不是什么：
    - 不是黑板打印：胜出内容必须改变后续真实状态流；
    - 不是统计决策器：竞标细胞是三态脉冲神经元，无梯度无标签。

✅ 保留（H-01 侧抑制竞争 + 概率软胜出）
➕ 新增（推导依据：B05 类「自顶向下注意」正结论 → 目标递归偏置；
    F-01 连续增益 → 胜出份额按能量占比分配）
"""

import math
from collections import deque

import numpy as np

from base_memory import LIFNeuron


class GlobalWorkspace:
    """六通道全局工作空间：竞标细胞 + 递归偏置 + 胜出广播。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.channels = ['perception_novelty', 'concept_conflict', 'wm_goal',
                         'recall_cue', 'reasoning_conclusion', 'uncertainty']
        self.T_comp = float(p.get('gw_T', 0.4))          # 竞争温度 | 0.4
        self.cross_inh = float(p.get('gw_cross', 0.3))   # 侧抑制 | 0.3
        self.topdown_gain = float(p.get('gw_topdown', 1.2))  # 递归偏置增益 | 1.2
        self.floor = float(p.get('gw_floor', 0.03))      # 份额下限 | 0.03
        pn = {'tau_m': 20.0, 'v_thr0': -50.0, 'v_leak': -70.0, 'v_reset': -65.0,
              'refrac_dur': 1, 'theta_min': -60.0, 'theta_max': -40.0}
        self.cells = [LIFNeuron(i, -1, 'E', dict(pn)) for i in range(len(self.channels))]
        self.energy_hist = {ch: deque(maxlen=8) for ch in self.channels}
        self.workspace = {'content': None, 'channel': None, 'share': 0.0, 't': -1}
        self.history = []
        self.t = 0

    # ------------------------------------------------------------------ #
    def _bottom_up(self):
        """自下而上：六个专门件产出 → 竞标能量（真实状态读取，显式）。"""
        energy = {}
        op = getattr(self.contract.model, 'open_perception', None)
        energy['perception_novelty'] = float(len(op.unknowns()) > 0) if op else 0.0
        energy['concept_conflict'] = float(len(self.contract.concept_mgr().conflict_concepts()) > 0)
        energy['wm_goal'] = float(any(s['goal'] and s['content'] is not None
                                      for s in self.contract.wm().slots))
        energy['recall_cue'] = 0.5 if self.contract.model._recall_requested() else 0.0
        concl = self.contract.last_conclusion()
        energy['reasoning_conclusion'] = 1.0 if (concl is not None and
                                                 self.t - concl.get('t', -99) <= 4) else 0.0
        meta = getattr(self.contract.model, 'meta_states', {})
        energy['uncertainty'] = float(meta.get('uncertain_count', 0) > 0 or
                                      meta.get('abstain', False))
        return energy

    # ------------------------------------------------------------------ #
    def update(self, t, goal_bias):
        """每拍：竞标细胞积分 → 竞争 → 递归偏置 → 胜出广播（显式分步）。"""
        self.t = int(t)
        energy = self._bottom_up()
        # (1) 竞标细胞驱动（自下而上 + 目标递归偏置）
        for i, ch in enumerate(self.channels):
            drive = float(energy[ch])
            if ch == 'wm_goal' or ch == 'recall_cue':
                drive += self.topdown_gain * float(goal_bias)
            self.cells[i].now = self.t
            self.cells[i].step((drive, 0.0))
            self.energy_hist[ch].append(float(self.cells[i].spike))
        # (2) 侧抑制竞争 + softmax 份额（下限保底）
        e2 = {}
        for i, ch in enumerate(self.channels):
            hist = list(self.energy_hist[ch])
            e = float(np.mean(hist)) if hist else 0.0
            lateral = sum(self.cross_inh * (float(np.mean(list(self.energy_hist[q])))
                                            if self.energy_hist[q] else 0.0)
                          for q in self.channels if q != ch)
            e2[ch] = max(e - lateral, 0.0)
        exps = [math.exp(e2[ch] / max(self.T_comp, 1e-6)) for ch in self.channels]
        z = sum(exps) or 1.0
        shares = {}
        for i, ch in enumerate(self.channels):
            s = exps[i] / z
            if s < self.floor:
                s = self.floor
            shares[ch] = s
        # (3) 胜出广播：份额最高者进入工作空间（全链下一拍读取）
        winner = max(shares, key=lambda ch: shares[ch])
        self.workspace = {'content': winner, 'channel': winner,
                          'share': float(shares[winner]), 't': self.t}
        self.history.append((self.t, winner, round(shares[winner], 3)))
        # (4) 胜出内容 → 真实状态写入（改变后续注意/记忆/门控）
        self._broadcast(winner, shares[winner])
        return dict(self.workspace)

    # ------------------------------------------------------------------ #
    def _broadcast(self, winner, share):
        """广播落地：胜出内容调制真实状态（下一拍被读取）。"""
        model = self.contract.model
        if winner == 'perception_novelty' and share > 0.2:
            model.attention_request = {'vision': 1.0, 'audio': 0.6}
        elif winner == 'wm_goal':
            model.attention_request = {'thought': 1.0}
        elif winner == 'recall_cue':
            model.attention_request = {'recall': 1.0}
        elif winner == 'uncertainty':
            setattr(model, 'workspace_uncertain', True)
            model.attention_request = {'recall': 0.8, 'thought': 0.8}
        elif winner == 'reasoning_conclusion':
            model.attention_request = {'thought': 0.5}

    def current(self):
        return dict(self.workspace)
