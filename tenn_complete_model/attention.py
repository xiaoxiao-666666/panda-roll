# -*- coding: utf-8 -*-
"""
attention.py —— 注意与中枢调度（看/听/回忆/思考的多模态竞争）

职责：
    决定当前看哪里、听什么、回忆什么、思考哪条路径。五个注意单元（视觉/
    听觉/文本/回忆/思考）由 TENN 同类三态脉冲神经元承担，输入来自真实
    状态（感知新异度、事件强度、工作记忆目标优先级、概念冲突、推理请求），
    经侧抑制竞争 + softmax 概率分布（保底下限）得到连续注意增益；增益被
    模型主循环逐拍读取：缩放各模态注入量、回忆线索注入量、推理输入量，
    并调制记忆读写门。支持并发上限（前 2 目标全增益，其余折半）与冲突
    处理（冲突证据 → 回忆注意强制提升，复查记忆）。

本文件不是什么：
    - 不是"标准注意力"：没有 QKV 矩阵、没有全局打分；全部由局部竞争与
      膜状态驱动；
    - 不是装饰：增益必须真实改变下一拍注入与门控，否则等于不存在。

✅ 保留（台账 H-01 侧抑制竞争 + 概率软胜出；F-01 连续增益）
➕ 新增（推导依据：H-01 通路竞争规律迁移到多模态注意目标竞争；
    台账 WORLD_SLOTS/冲突证据类结论：冲突出现时需强制复查记忆）
"""

import math
from collections import deque

import numpy as np

from base_memory import LIFNeuron


class AttentionScheduler:
    """五单元注意中枢：真实脉冲单元 + 侧抑制竞争 + 连续增益输出。"""

    def __init__(self, params=None, rng=None):
        p = {} if params is None else params
        self.rng = rng if rng is not None else np.random.default_rng(12)
        self.targets = ['vision', 'audio', 'text', 'recall', 'thought']
        self.T_comp = float(p.get('att_T', 0.8))          # 竞争温度 | 0.8
        self.cross_inh = float(p.get('att_cross', 0.25))  # 侧抑制系数 | 0.25
        self.floor = float(p.get('att_floor', 0.08))      # 增益下限（保底）| 0.08
        self.max_concurrent = int(p.get('att_max_conc', 2))  # 并发上限 | 2
        self.tau_att = float(p.get('att_tau', 15.0))      # 注意单元膜时间常数 | ms | 15
        self.novelty_weight = float(p.get('att_novelty_w', 1.0))   # 新异度权重 | 1.0
        self.salience_weight = float(p.get('att_salience_w', 0.8)) # 显著度权重 | 0.8
        self.goal_weight = float(p.get('att_goal_w', 1.2))         # 目标权重 | 1.2
        self.conflict_recall_boost = float(p.get('att_conflict_boost', 1.5))  # 冲突回忆加成 | 1.5
        # 五个注意单元：TENN 同类三态脉冲神经元（真实膜动力学）
        pn = {'tau_m': self.tau_att, 'v_thr0': -50.0, 'v_leak': -70.0,
              'v_reset': -65.0, 'refrac_dur': 1, 'tau_trace': 15.0,
              'theta_min': -60.0, 'theta_max': -40.0}
        self.units = [LIFNeuron(i, -1, 'E', dict(pn)) for i in range(len(self.targets))]
        self.energy_hist = {name: deque(maxlen=10) for name in self.targets}
        self.gains = {name: 0.1 for name in self.targets}
        self.conflict_flag = False
        self.t = 0

    # ------------------------------------------------------------------ #
    def step(self, t, signals):
        """每步：信号 → 单元膜积分 → 能量 → 侧抑制竞争 → 连续增益。"""
        self.t = int(t)
        for u in self.units:
            u.now = self.t
        # signals: {'novelty': {target: float}, 'salience': {...},
        #           'goal_priority': {...}, 'conflict': bool}
        novelty = signals.get('novelty', {})
        salience = signals.get('salience', {})
        goals = signals.get('goal_priority', {})
        self.conflict_flag = bool(signals.get('conflict', False))
        # (1) 各单元输入驱动 = 新异度 + 显著度 + 目标优先级（显式加权累加）
        for i, name in enumerate(self.targets):
            drive = self.novelty_weight * float(novelty.get(name, 0.0)) + \
                self.salience_weight * float(salience.get(name, 0.0)) + \
                self.goal_weight * float(goals.get(name, 0.0))
            # 冲突证据 → 回忆注意强制提升（复查记忆分支）
            if name == 'recall' and self.conflict_flag:
                drive += self.conflict_recall_boost
            self.units[i].step((drive, 0.0))
            self.energy_hist[name].append(float(self.units[i].spike))
        # (2) 能量 = 近窗发放率；侧抑制竞争
        energies = {}
        for name in self.targets:
            hist = list(self.energy_hist[name])
            e = float(np.mean(hist)) if hist else 0.0
            lateral = sum(self.cross_inh * (float(np.mean(list(self.energy_hist[q])))
                                            if self.energy_hist[q] else 0.0)
                          for q in self.targets if q != name)
            energies[name] = max(e - lateral, 0.0)
        # (3) softmax 概率分布（保底下限：不确定性保底）
        exps = [math.exp(energies[name] / max(self.T_comp, 1e-6)) for name in self.targets]
        z = sum(exps) or 1.0
        probs = {}
        for i, name in enumerate(self.targets):
            raw = exps[i] / z
            if raw < self.floor:
                raw = self.floor
            probs[name] = raw
        # (4) 并发上限：前 k 目标全增益，其余折半（资源限制，显式排序）
        order = sorted(self.targets, key=lambda n: -probs[n])
        for i, name in enumerate(order):
            if i < self.max_concurrent:
                self.gains[name] = probs[name]
            else:
                self.gains[name] = 0.5 * probs[name]
        return dict(self.gains)

    def gain(self, name):
        return self.gains.get(name, 0.1)
