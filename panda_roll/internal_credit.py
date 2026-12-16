# -*- coding: utf-8 -*-
"""
internal_credit.py —— 内生信用生成回路（#606 模块三，合规口径严格）

职责：
    从四类内部事件派生内生信用标量 ic ∈ [−1, +1]：
      ① 预测不符：上拍推理结论 winner 身份 ∉ 本拍活跃概念身份集；
      ② 通路冲突：概念账本存在冲突概念 / 本拍反例标记；
      ③ 特征新奇性：开放感知 unknown 标签强度（正性，驱动探索预算）；
      ④ 结构不匹配：推理证据缺口数超阈。
    合规红线（绝对）：
      - ic 绝不当标签、绝不直接写任何突触权重；
      - ic 只作三处外围调度增益：a) 通用重放优先级提级；b) 弱侧巩固预算
        放行；c) 外部信用到达时的门控增益调制（±30%，落权事件源仍唯一
        来自外部二元信用）；
      - latch_guard：ic 连续高位超限强制回落，防自激锁存（封族 #288 教训）。

本文件不是什么：
    - 不是奖励模型：无任何学习目标、无值函数、无梯度；
    - 不是标签通路：ic 从不进入 concept/reasoning 的判别证据计算。
"""

import math


class InternalCredit:
    """内生信用：四分量派生 + EMA 平滑 + 防自激护栏 + 只读账本。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.enabled = bool(p.get('ic_enabled', True))    # 病变开关（隔离对照）
        self.w_pred = float(p.get('ic_w_pred', 0.35))     # 预测不符权重（负性）
        self.w_conf = float(p.get('ic_w_conf', 0.30))     # 通路冲突权重（负性）
        self.w_novel = float(p.get('ic_w_novel', 0.20))   # 新奇性权重（正性）
        self.w_gap = float(p.get('ic_w_gap', 0.15))       # 结构不匹配权重（负性）
        self.tau_ema = float(p.get('ic_tau_ema', 8.0))    # EMA 平滑时间常数 | 拍
        self.gap_thresh = float(p.get('ic_gap_thresh', 0.25))  # 缺口证据阈 | 0.25
        self.latch_hi = float(p.get('ic_latch_hi', 0.9))  # 高位判定 | 0.9
        self.latch_len = int(p.get('ic_latch_len', 20))   # 高位持续限 | 拍
        self.ic = 0.0                 # 当前内生信用（EMA 后）
        self._high_run = 0            # 高位连续计数
        self.latch_guard_events = 0   # 护栏触发次数（账本）
        self.log = []                 # 分量来源账本（只读）
        self.t = 0

    # ------------------------------------------------------------------ #
    def _components(self, t):
        """四分量只读采集（全部来自既有账本，无新状态写回）。"""
        model = self.contract.model
        # ① 预测不符：上拍结论 winner 身份 ∉ 本拍活跃概念身份集
        pred = 0.0
        concl = model.last_conclusion
        active = self.contract.concept_mgr().active_concepts()
        if concl is not None and active:
            winner = concl.get('winner')
            if winner is not None and winner not in active:
                pred = 1.0
        # ② 通路冲突：冲突概念非空（反例账本经 conflict_concepts 派生）
        conf = 1.0 if self.contract.concept_mgr().conflict_concepts() else 0.0
        # ③ 新奇性：unknown 标签强度和（上拍开放感知账本）
        novel = 0.0
        tags = getattr(model, 'open_perception', None)
        if tags is not None:
            s = sum(tg.get('intensity', 0.0) for tg in tags.open_tags
                    if tg.get('kind') == 'unknown')
            novel = min(1.0, s / 2.0)
        # ④ 结构不匹配：证据缺口（推理缺口数 / 归一上限 4）。
        # 口径：pending 无结论期（last_conclusion 为空）属正常求知，缺口不计负，
        # 不把等待压成负平衡；仅结论已存在但仍缺证据时才计负。ic 仍只作外围
        # 调度增益，不写权重、不作标签直连判别通路。
        gaps = len(getattr(model, 'reasoning_gaps', []) or [])
        if concl is not None and model.question_active:
            gap = min(1.0, gaps / 4.0)
        else:
            gap = 0.0
        return pred, conf, novel, gap

    # ------------------------------------------------------------------ #
    def update(self, t):
        """每拍：四分量派生 → ic_raw → EMA → latch_guard → 共享状态写回。"""
        self.t = int(t)
        if not self.enabled:
            self.ic = 0.0
            self.contract.model.internal_credit = 0.0
            return self.ic
        pred, conf, novel, gap = self._components(self.t)
        ic_raw = (-self.w_pred * pred - self.w_conf * conf +
                  self.w_novel * novel - self.w_gap * gap)
        # EMA 平滑（τ=8 拍）
        alpha = 1.0 - math.exp(-1.0 / max(self.tau_ema, 1e-6))
        self.ic += alpha * (max(-1.0, min(1.0, ic_raw)) - self.ic)
        # latch_guard：连续高位超限 → 强制回落（防自激锁存）
        if abs(self.ic) > self.latch_hi:
            self._high_run += 1
            if self._high_run > self.latch_len:
                self.ic = 0.0
                self._high_run = 0
                self.latch_guard_events += 1
        else:
            self._high_run = 0
        # 共享状态写回（调度增益消费方读取；判别证据计算不读此值）
        self.contract.model.internal_credit = self.ic
        if self.t % 20 == 0:
            self.log.append({'t': self.t, 'ic': round(self.ic, 4),
                             'pred': pred, 'conf': conf,
                             'novel': round(novel, 3), 'gap': gap})
            # 观测账本定量裁剪（工程化 #706）：每 20 拍一条，长跑无界。
            if len(self.log) > 1000:
                del self.log[:400]
        return self.ic

    # ------------------------------------------------------------------ #
    def summary(self):
        return {'ic': round(self.ic, 4), 'enabled': self.enabled,
                'latch_guard_events': self.latch_guard_events,
                'log_len': len(self.log)}
