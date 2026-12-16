# -*- coding: utf-8 -*-
"""
external_internal_attention.py —— 内外注意切换（看听外界 vs 回忆/推理/重放）

职责：
    在冻结五单元注意之上加内外通道仲裁：外部通道（视觉/听觉/文本）与
    内部通道（回忆/推理/重放）各有注入预算；切换门由目标、缺口、冲突、
    内部状态驱动（连续增益，非布尔）；外生事件与内生事件显式打源标签、
    时间戳对齐（同一全局步序）、按竞争份额仲裁注入预算。切换真实改变
    下一拍各模态注入量与重放/回忆放行量。

本文件不是什么：
    - 不是混成一团的事件泵：外/内事件全程可区分可对齐；
    - 不是开关：切换门是连续增益。

✅ 保留（五单元注意竞争机制）
➕ 新增（推导依据：B05 类「自顶向下注意」+ E-03 在线/离线分时 →
    内外预算仲裁；台账「内外混入造成状态混杂」负结果 → 源标签强制）
"""

import math


class ExtIntAttention:
    """内外注意仲裁：源标签 + 预算竞争 + 切换门（连续增益）。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.tau_switch = float(p.get('eia_tau', 15.0))     # 切换门积分常数 | 步 | 15
        self.external_bias = float(p.get('eia_ext_bias', 0.5))  # 外部先验偏置 | 0.5
        self.gap_weight = float(p.get('eia_gap_w', 0.8))        # 缺口权重 | 0.8
        self.conflict_weight = float(p.get('eia_conf_w', 0.9))  # 冲突权重 | 0.9
        self.switch = 0.5          # 内/外切换门（0=全外部，1=全内部）
        self.budget_external = 0.6  # 外部注入预算份额
        self.budget_internal = 0.4  # 内部注入预算份额
        self.switch_log = []
        self.t = 0

    # ------------------------------------------------------------------ #
    def update(self, t, open_tags, meta_states, attention_gains):
        """每拍：切换信号 → 漏积分 → 预算仲裁 → 预算写入共享状态。"""
        self.t = int(t)
        k = 1.0 - math.exp(-1.0 / max(self.tau_switch, 1e-6))
        # (1) 切换信号：内部需求（缺口/冲突/abstain/回忆请求）vs 外部新异
        internal_need = 0.0
        if meta_states.get('abstain', False):
            internal_need += self.gap_weight
        if self.contract.concept_mgr().conflict_concepts():
            internal_need += self.conflict_weight
        if self.contract.model._recall_requested():
            internal_need += 0.6
        external_need = 0.0
        for tg in (open_tags or []):
            if tg.get('kind') in ('unknown', 'combination'):
                external_need += 0.5
        raw = self.external_bias + external_need - internal_need
        # (2) 漏积分：切换门连续演化（0~1 截断）
        self.switch = self.switch * (1.0 - k) + (1.0 - raw) * k
        if self.switch > 1.0:
            self.switch = 1.0
        if self.switch < 0.0:
            self.switch = 0.0
        # (3) 预算仲裁：总预算 1.0 按切换门分配（内部份额 = 0.2 + 0.6×门）
        self.budget_internal = 0.2 + 0.6 * self.switch
        self.budget_external = 1.0 - self.budget_internal
        # (4) 预算写入共享状态（下一拍模型注入按份额缩放，真实生效）
        self.contract.model.ext_int_budget = {
            'external': self.budget_external, 'internal': self.budget_internal,
            'switch': self.switch}
        self.switch_log.append((self.t, round(self.switch, 3),
                                round(self.budget_internal, 3)))
        return self.contract.model.ext_int_budget

    def tag_event(self, event, origin):
        """事件源标签：外生/内生 显式标记（时间戳沿用全局步序）。"""
        ev = dict(event)
        ev['origin'] = origin
        return ev

    def summary(self):
        return {'switch': round(self.switch, 3),
                'budget': {'external': round(self.budget_external, 3),
                           'internal': round(self.budget_internal, 3)}}
