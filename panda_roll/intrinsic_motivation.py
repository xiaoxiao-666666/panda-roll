# -*- coding: utf-8 -*-
"""
intrinsic_motivation.py —— 内在驱动与主动探索（好奇不是随机数）

职责：
    对未知、冲突、预测失败、信息缺口产生可追踪的探索倾向：四个漏积分器
    （新异驱动、冲突驱动、预测失败、信息缺口）各自由真实状态供给并指数
    衰减；合成探索驱动 curiosity_drive，落到真实动作上：注意 explore 请求、
    内部提问事件（注入推理前提）、重放请求（replay_general 优先级）、
    候选动作（注入技能/目标系统）。禁止用随机数冒充好奇，禁止奖励统计
    接管中心。

本文件不是什么：
    - 不是随机探索：每个驱动分量都有明确的真实状态来源与显式衰减；
    - 不是奖励统计：驱动不写中心权重，只调制注意/提问/重放/候选。

✅ 保留（F-01 连续增益规律迁移到驱动合成）
➕ 新增（推导依据：台账 B12 类「自主表征探索」正结论 → 好奇由信息缺口
    驱动；L40 负结果「纯随机扰动无收益」→ 禁止随机好奇）
"""

import math


class IntrinsicMotivation:
    """四分量内在驱动：真实来源 → 漏积分 → 合成 → 真实动作。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.tau = float(p.get('im_tau', 20.0))          # 驱动衰减常数 | 步 | 20
        self.explore_thresh = float(p.get('im_explore_thresh', 0.35))  # 探索阈值 | 0.35
        self.drives = {'novelty': 0.0, 'conflict': 0.0,
                       'prediction_error': 0.0, 'info_gap': 0.0}
        self.curiosity_drive = 0.0
        self.actions = []          # 本拍探索动作（真实请求，被通用总装读取）
        self.t = 0

    # ------------------------------------------------------------------ #
    def update(self, t, open_tags, meta_states):
        """每拍：四分量供给 → 漏积分 → 合成 → 动作生成（显式分步）。"""
        self.t = int(t)
        k = 1.0 - math.exp(-1.0 / max(self.tau, 1e-6))
        # (1) 供给：新异 = unknown 标签；冲突 = 概念冲突/模态冲突；
        #     预测失败 = 元认知 prediction_error；信息缺口 = abstain/uncertain
        supply = {'novelty': 0.0, 'conflict': 0.0,
                  'prediction_error': 0.0, 'info_gap': 0.0}
        for tg in (open_tags or []):
            if tg.get('kind') == 'unknown':
                supply['novelty'] += tg.get('intensity', 0.5)
        if self.contract.concept_mgr().conflict_concepts():
            supply['conflict'] += 1.0
        if meta_states.get('prediction_error', 0.0) > 0.2:
            supply['prediction_error'] += meta_states['prediction_error']
        if meta_states.get('uncertain_count', 0) > 0 or meta_states.get('abstain', False):
            supply['info_gap'] += 1.0
        # (2) 漏积分：指数衰减 + 供给（每分量显式）
        for name in self.drives:
            self.drives[name] = self.drives[name] * (1.0 - k) + \
                min(1.0, float(supply[name]))
        # (3) 合成：加权和（权重显式）
        self.curiosity_drive = min(1.0,
                                   0.4 * self.drives['novelty'] +
                                   0.3 * self.drives['conflict'] +
                                   0.2 * self.drives['prediction_error'] +
                                   0.2 * self.drives['info_gap'])
        # 模型侧同步（目标系统读取）
        self.contract.model.curiosity_drive = self.curiosity_drive
        # (4) 动作生成：超阈 → 探索请求 + 提问 + 重放 + 候选动作（真实写入）
        self.actions = []
        if self.curiosity_drive >= self.explore_thresh:
            self.actions.append({'kind': 'attention_explore', 'w': self.curiosity_drive})
        if self.drives['info_gap'] >= 0.4:
            self.actions.append({'kind': 'internal_question',
                                 'tokens': ['what', 'is', 'missing']})
        if self.drives['conflict'] >= 0.4:
            self.actions.append({'kind': 'replay_request', 'why': 'conflict'})
        if self.drives['novelty'] >= 0.5:
            self.actions.append({'kind': 'candidate_action',
                                 'target': 'inspect_unknown'})
        return self.actions

    def summary(self):
        return {'drives': {k: round(v, 3) for k, v in self.drives.items()},
                'curiosity': round(self.curiosity_drive, 3),
                'n_actions': len(self.actions)}
