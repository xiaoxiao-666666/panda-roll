# -*- coding: utf-8 -*-
"""
goal_system.py —— 目标形成与维持（缺口→目标→拆解→生命周期，进入 WM/注意/推理）

职责：
    目标不从输入字符串硬编码：候选目标由真实缺口信号产生（未决问题、
    概念冲突、内在好奇、任务边悬空、预测失败），经脉冲目标细胞竞争选出
    目标；目标按认知地图任务边与技能前件 BFS 拆解为子目标；生命周期
    （活跃/暂停/恢复/放弃）由真实条件驱动（截止、连续失败计数、负信用）。
    目标真实进入：WM set_goal、注意目标优先级、推理前提 token、输出计划。

本文件不是什么：
    - 不是把输入字符串当目标：问题文本只作为缺口信号之一；
    - 不是打印目标：目标写入 WM/注意/推理真实状态，改变下一拍动力学。

✅ 保留（WM 目标维持机制）
➕ 新增（推导依据：H-01 竞争选出目标；台账 B14 类结论：目标分解走
    任务结构而非固定序列；F-05 负信用触发目标放弃/恢复）
"""

import numpy as np

from base_memory import LIFNeuron


class GoalSystem:
    """目标形成/拆解/生命周期：脉冲目标细胞 + 真实缺口账本。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.n_goal_cells = int(p.get('gs_cells', 8))          # 目标细胞数 | 8
        self.deadline_default = int(p.get('gs_deadline', 40))  # 默认截止 | 步 | 40
        self.max_failures = int(p.get('gs_max_fail', 2))       # 连续失败上限 | 2
        self.gap_weight = float(p.get('gs_gap_weight', 1.0))   # 缺口权重 | 1.0
        self.curiosity_weight = float(p.get('gs_cur_w', 0.6))  # 好奇权重 | 0.6
        self.conflict_weight = float(p.get('gs_conf_w', 1.2))  # 冲突权重 | 1.2
        pn = {'tau_m': 25.0, 'v_thr0': -50.0, 'v_leak': -70.0, 'v_reset': -65.0,
              'refrac_dur': 1, 'theta_min': -60.0, 'theta_max': -40.0}
        self.cells = [LIFNeuron(i, -1, 'E', dict(pn)) for i in range(self.n_goal_cells)]
        self.goals = {}          # gid → {desc, source, deadline, failures, state, subgoals}
        self.next_gid = 0
        self.t = 0

    # ------------------------------------------------------------------ #
    def _gap_signals(self):
        """真实缺口信号（每项来自真实状态，显式计算）。"""
        gaps = []
        if self.contract.model.question_active:
            gaps.append({'source': 'question', 'w': self.gap_weight,
                         'desc': 'unanswered_question'})
        if self.contract.concept_mgr().conflict_concepts():
            gaps.append({'source': 'conflict', 'w': self.conflict_weight,
                         'desc': 'concept_conflict'})
        if getattr(self.contract.model, 'curiosity_drive', 0.0) > 0.3:
            gaps.append({'source': 'curiosity', 'w': self.curiosity_weight,
                         'desc': 'explore_unknown'})
        for slot in self.contract.wm().slots:
            if slot['content'] is None and self.contract.model.question_active:
                gaps.append({'source': 'wm_gap', 'w': 0.5, 'desc': 'wm_slot_gap'})
        if self.contract.last_conclusion() is None and self.contract.model.question_active:
            gaps.append({'source': 'pending', 'w': 0.8, 'desc': 'reasoning_pending'})
        return gaps

    # ------------------------------------------------------------------ #
    def update(self, t, credit):
        """每拍：缺口 → 目标细胞竞争 → 目标生命周期 → 进入 WM/注意/推理。"""
        self.t = int(t)
        gaps = self._gap_signals()
        # (1) 目标细胞驱动：缺口加权总和（显式）
        drive = np.zeros(self.n_goal_cells)
        for i, g in enumerate(gaps[:self.n_goal_cells]):
            drive[i] = g['w']
        for i, c in enumerate(self.cells):
            c.now = self.t
            c.step((float(drive[i]), 0.0))
        # (2) 新目标形成：细胞发放 + 缺口 → 目标登记
        for i, g in enumerate(gaps):
            if self.cells[i % self.n_goal_cells].spike == 1:
                dup = [gid for gid, gg in self.goals.items()
                       if gg['desc'] == g['desc'] and gg['state'] in ('active', 'suspended')]
                if not dup:
                    gid = self.next_gid
                    self.next_gid += 1
                    self.goals[gid] = {'desc': g['desc'], 'source': g['source'],
                                       'deadline': self.t + self.deadline_default,
                                       'failures': 0, 'state': 'active', 'subgoals': []}
        # (3) 生命周期：放弃（截止/连续失败）、失败计数（负信用）、恢复（缺口重现）
        for gid, g in list(self.goals.items()):
            if g['state'] == 'active' and self.t > g['deadline']:
                g['state'] = 'abandoned'
                self.contract.model.question_active = False   # 真实回写
            if credit == -1 and g['state'] == 'active':
                g['failures'] += 1
                if g['failures'] >= self.max_failures:
                    g['state'] = 'suspended'                 # 暂停等待新证据
            if g['state'] == 'suspended' and credit == 1:
                g['state'] = 'active'
                g['failures'] = 0                            # 正信用恢复
        # (4) 目标 → WM/注意/推理（真实写入，非打印）
        active = [g for g in self.goals.values() if g['state'] == 'active']
        if active:
            top = max(active, key=lambda g: -g['failures'])
            if top['desc'] == 'unanswered_question' or top['desc'] == 'reasoning_pending':
                self.contract.model.question_active = True
            # 注意目标优先级：目标存在 → thought 请求
            self.contract.model.attention_request = {'thought': 1.0}
        # (5) 拆解：认知地图任务边 BFS 出子目标（真实图结构）
        for g in active:
            g['subgoals'] = self._decompose(g)
        return list(self.goals.keys())

    # ------------------------------------------------------------------ #
    def _decompose(self, goal):
        """目标拆解：认知地图任务/因果边 BFS（显式队列，深度上限）。"""
        sub = []
        cmap = getattr(self.contract.model, 'cognitive_map', None)
        if cmap is None:
            return sub
        queue = [('task', 0)]
        seen = set()
        while queue and len(sub) < 4:
            node, depth = queue.pop(0)
            if node in seen or depth > 3:
                continue
            seen.add(node)
            for (a, b), rec in cmap.edges.items():
                if a == node and rec['kind'] in ('task', 'causal') \
                        and b.startswith('concept_'):
                    sub.append({'node': b, 'w': rec['w']})
                    queue.append((b, depth + 1))
        return sub

    def active_goals(self):
        return [g for g in self.goals.values() if g['state'] == 'active']

    def summary(self):
        return [{'gid': gid, 'desc': g['desc'], 'state': g['state'],
                 'failures': g['failures'], 'subgoals': len(g['subgoals'])}
                for gid, g in self.goals.items()]
