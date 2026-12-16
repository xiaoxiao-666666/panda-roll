# -*- coding: utf-8 -*-
"""
reasoning_core.py —— 升级推理（反事实/多步规划/失败回滚/证据缺口/置信/abstain）

职责：
    在冻结推理柱（前提→假设→验证→结论 + 子目标递归）之上加：
    反事实（翻转假设重验）、多步规划（认知地图任务边 + 技能步骤合成
    子目标序列）、失败回滚（负信用 → 撤销结论、降置信、回假设阶段）、
    显式证据/缺口/置信记录、abstain 结论类型（证据不足且复核超限 →
    输出“未知”结论而非硬编答案）。推理结果仍写入冻结柱真实状态与
    结论事件，改变下一拍查询/注意/记忆/输出。

本文件不是什么：
    - 不是固定推理步骤：所有分支由真实证据/信用/状态驱动；
    - 不是事后解释器：证据与置信在推理当时显式记录。

✅ 保留（推理柱假设验证 + 子目标递归机制）
➕ 新增（推导依据：G-03 三档决策 → 加 abstain 第四档；B14 类规划
    结论 → 任务边+技能合成计划；E-04 负信用 → 回滚不叠加）
"""


import math


class ReasoningCore:
    """升级推理：反事实/规划/回滚/置信/abstain 包裹冻结推理柱。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.conf_floor = float(p.get('rc_conf_floor', 0.55))   # 置信下限 | 0.55
        self.counterfactual_window = int(p.get('rc_cf_window', 6))  # 反事实窗口 | 步 | 6
        self.max_plan_steps = int(p.get('rc_plan_steps', 4))    # 规划步数上限 | 4
        self.freeze_decay = float(p.get('rc_freeze_decay', 0.999))  # 冻结慢遗忘 | 每步 | 0.999
        # ---- 本地闸门式 WTA 竞争置信（#612，推理侧外围校准，不写权重/不直连判别通路）----
        self.temperature = float(p.get('rc_conf_temp', 0.8))      # softmax 温度 | 0.8（#623 外围校准：还原高 margin 候选置信，不写权重）
        self.bg_inhibition = float(p.get('rc_bg_inh', 0.35))      # 全局抑制系数 | 0.35
        # 当前视觉区分证据权重：判别不只听声音，把"当前看到的颜色"等区分特征共现证据
        # 一并计入候选打分。共享特征(形状)各概念证据接近、不提供区分度，区分特征(颜色)
        # 提供区分度——共享"圆"的蓝圆/红圆由此可按颜色分开（证据皆脉冲共现派生，不写权重）。
        self.vision_weight = float(p.get('rc_vision_weight', 1.0))  # 视觉区分证据权重 | 1.0
        self.margin_threshold = float(p.get('rc_margin_thr', 0.25))  # 竞争裕量阈 | 0.25
        # ---- 分级闸门双支路（卡点 6，外围读数，不写权重/不直连判别通路）----
        # 探测支路：允许开探测/请求重放/写候选假设，不写结论；
        # 决策支路：conf≥conf_decide 且 margin≥margin_decide 才写出结论驱动输出。
        self.conf_decide = float(p.get('rc_conf_decide', self.conf_floor))  # 决策置信阈 | 0.55
        self.margin_decide = float(p.get('rc_margin_decide', self.margin_threshold))  # 决策裕量阈 | 0.25
        self.conf_explore = float(p.get('rc_conf_explore', 0.30))   # 探测置信阈 | 0.30
        self.margin_explore = float(p.get('rc_margin_explore', 0.10))  # 探测裕量阈 | 0.10
        self.last_branch = 'abstain'   # 本拍放行支路：decide/explore/abstain
        # 双支路降级总开关（A/B 对照用；False 时只算 branch 观测、不把 concluded 降级）
        self.new_mech = bool(p.get('new_mechanisms', True))
        self._snapshots = {}       # 概念原始音频证据快照（权威账本，慢遗忘）
        self._prev_raw = {}        # 上一拍冻结层原始值（增量计算基准）
        self.evidence_log = []     # {t, cands, evidence, gap, confidence, decision}
        self.plan = []             # 当前计划（子目标序列）
        self.last_decision = None
        self.last_margin = 0.0     # 最近一拍 WTA 第一−第二裕量
        self.last_winner = None    # 竞争首候选（推理侧读数，不改冻结结论 winner）
        self.t = 0

    # ------------------------------------------------------------------ #
    def _freeze_inactive_evidence(self):
        """证据冻结 + 慢遗忘（快照完全接管音频原始证据，真实账本写回）：
        每步 快照 = 快照×0.999；活跃且自底向上驱动（或目标）的概念叠加
        本拍新增共现增量（取正增量，丢弃冻结层 0.9/周期的快衰减）；
        其余概念只慢遗忘——残留下游活动无法污染或侵蚀不在场对象的证据，
        长程保留半衰期 ≈690 步。"""
        ext_present = bool(getattr(self.contract.model, 'external_present', False))
        tags = set(self.contract.model.queried_audio_tags) | {'low', 'high',
                                                              'onset', 'rhythm'}
        for cid, oc in self.contract.concepts().items():
            cur = oc.get('raw', {}).get('audio', {})
            prev = self._prev_raw.get(cid, {})
            snap = self._snapshots.get(cid)
            if snap is None:
                snap = {}
                self._snapshots[cid] = snap
            active = oc.get('active', 0.0) > 0.02
            goal = any(s['content'] == cid and s['goal']
                       for s in self.contract.wm().slots)
            accum_ok = (active and ext_present) or goal
            for tag in tags:
                delta = cur.get(tag, 0.0) - prev.get(tag, 0.0)
                s = snap.get(tag, 0.0) * self.freeze_decay
                if accum_ok and delta > 0.0:
                    s += delta                      # 活跃：真实共现增量入记忆
                if s > 60.0:
                    s = 60.0                        # 饱和上限保护
                snap[tag] = s
                oc.setdefault('raw', {}).setdefault('audio', {})[tag] = s
            self._prev_raw[cid] = dict(cur)

    # ------------------------------------------------------------------ #
    def _confidence(self, ev_a=0.0, ev_b=0.0):
        """本地闸门式 WTA 竞争置信（#612）。

        在活跃候选上取音频证据（evidence_for 饱和映射 [0,1)），全局抑制后
        排序；margin = 第一 − 第二；置信 = 首候选在温度 softmax 下的概率。
        仅做推理侧外围置信/裕量读数，不改冻结结论 winner、不写权重。
        返回 (confidence, margin, winner_cid)。
        """
        tags = list(self.contract.model.queried_audio_tags)
        vtags = list(getattr(self.contract.model, 'queried_vision_tags', []))
        cands = list(self.contract.concept_mgr().active_concepts())
        if not cands:
            cands = list(self.contract.concepts())
        ev = {}
        for cid in cands[:8]:
            ev_a = float(self.contract.concept_mgr().evidence_for(cid, 'audio', tags))
            # 当前视觉区分证据（颜色等），让共享形状的对象可按颜色/区分特征分开
            ev_v = float(self.contract.concept_mgr().evidence_for(
                cid, 'vision', vtags)) if vtags else 0.0
            ev[cid] = ev_a + self.vision_weight * ev_v
        if len(ev) < 2:
            e = next(iter(ev.values()), 0.0)
            return min(1.0, 0.5 + e * 0.5), 0.0, next(iter(ev), None)
        total = sum(ev.values())
        score = {c: ev[c] - self.bg_inhibition * (total - ev[c]) for c in ev}
        order = sorted(ev, key=lambda c: -score[c])
        top1, top2 = order[0], order[1]
        margin = max(0.0, score[top1] - score[top2])
        z = [max(score[c], -30.0) / max(self.temperature, 1e-6) for c in ev]
        zmax = max(z)
        ex = [math.exp(x - zmax) for x in z]
        es = sum(ex)
        prob = {c: ex[i] / es for i, c in enumerate(ev)}
        return min(1.0, prob[top1]), margin, top1

    # ------------------------------------------------------------------ #
    def update(self, t, credit):
        """每拍：读冻结柱状态 → 置信/缺口 → abstain → 反事实 → 回滚/规划。"""
        self.t = int(t)
        # (0) 非当前概念证据冻结 + 慢遗忘（真实账本写回，下一拍证据计算读取）
        self._freeze_inactive_evidence()
        eng = self.contract.reasoning_engine()
        concl = self.contract.last_conclusion()
        ev = concl.get('evidence', {'A': 0.0, 'B': 0.0}) if concl else {'A': 0.0, 'B': 0.0}
        conf, margin, winner = self._confidence(ev.get('A', 0.0), ev.get('B', 0.0))
        self.last_margin = margin
        self.last_winner = winner
        # (1) 证据缺口：候选概念中缺乏查询模态证据的清单（真实读取）
        gaps = []
        cands = list(self.contract.concept_mgr().active_concepts()) or \
            [c for c in self.contract.concepts()]
        for cid in cands[:6]:
            e = self.contract.concept_mgr().evidence_for(
                cid, 'audio', self.contract.model.queried_audio_tags)
            if e < 0.2:
                gaps.append({'cid': cid, 'modality': 'audio', 'evidence': round(e, 3)})
        # (2) abstain：结论存在但置信低于下限 / 竞争裕量不足，且复核超限 → 未知结论档
        # 每拍先复位外围状态位，再按本拍结论重算，避免上一拍 abstain 残留粘滞
        # （仅复位外围状态标志，不写权重、不进判别通路）。
        decision = None
        self.contract.model.abstain_flag = False
        low_conf = conf < self.conf_floor
        low_margin = margin < self.margin_threshold
        if concl is not None and (low_conf or low_margin) and \
                eng.subgoal_attempts >= eng.max_subgoal_attempts:
            decision = 'abstain'
            self.contract.model.abstain_flag = True
        elif concl is not None:
            decision = 'concluded'
        self.last_decision = decision
        # (2.5) 分级闸门双支路（卡点 6）：探测/决策分别放行，高 conf 低 margin 只探测不决策。
        #   decide:  conf≥conf_decide 且 margin≥margin_decide → 允许写结论驱动输出；
        #   explore: conf≥conf_explore 且 margin≥margin_explore → 只探测/重放/写候选，不写结论；
        #   其余 → abstain。决策支路未放行时，把 concluded 降级为 explore 并置拒答位。
        if conf >= self.conf_decide and margin >= self.margin_decide:
            self.last_branch = 'decide'
        elif conf >= self.conf_explore and margin >= self.margin_explore:
            self.last_branch = 'explore'
        else:
            self.last_branch = 'abstain'
        if decision == 'concluded' and self.last_branch != 'decide' and self.new_mech:
            decision = 'explore'
            self.last_decision = 'explore'
            self.contract.model.abstain_flag = True
        self.contract.model.reasoning_branch = self.last_branch
        # (3) 反事实：结论后窗口内翻转假设重验（显式第二次证据比较）
        if concl is not None and 0 < self.t - concl.get('t') <= self.counterfactual_window:
            flipped = {'A': ev.get('B', 0.0), 'B': ev.get('A', 0.0)}
            self.evidence_log.append({'t': self.t, 'kind': 'counterfactual',
                                      'original': ev, 'flipped': flipped,
                                      'confidence': conf})
        # (4) 失败回滚：负信用 → 撤销结论驱动、降置信、回假设阶段（真实写回）
        if credit == -1 and concl is not None:
            self.contract.model.last_conclusion = None
            self.contract.model.question_active = True
            eng.subgoal_attempts = 0
            eng.stage = 'idle'
            self.evidence_log.append({'t': self.t, 'kind': 'rollback',
                                      'reason': 'negative_credit', 'confidence': conf})
        # (5) 多步规划：认知地图任务边 + 技能步骤合成子目标序列（真实读取）
        if self.contract.model.question_active and not self.plan:
            self.plan = self._build_plan()
        if concl is not None:
            self.plan = []
        # (6) 推理结论 → 计划/置信写入共享状态（输出与元认知读取）
        self.contract.model.reasoning_confidence = conf
        self.contract.model.reasoning_gaps = gaps
        self.evidence_log.append({'t': self.t, 'decision': decision,
                                  'evidence': ev, 'gaps': len(gaps),
                                  'confidence': round(conf, 3),
                                  'margin': round(margin, 4),
                                  'winner': winner})
        # 观测账本定量裁剪（工程化 #706）：证据链逐拍追加，长跑线性吃内存。保留最近 3000 拍。
        if len(self.evidence_log) > 3000:
            del self.evidence_log[:1000]
        return {'decision': decision, 'confidence': conf, 'gaps': gaps}

    # ------------------------------------------------------------------ #
    def _build_plan(self):
        """规划合成：认知地图任务边 + 技能步骤（真实结构，深度上限）。"""
        plan = []
        cmap = getattr(self.contract.model, 'cognitive_map', None)
        if cmap is not None:
            for (a, b), rec in sorted(cmap.edges.items(), key=lambda kv: -kv[1]['w']):
                if rec['kind'] == 'task' and b.startswith('concept_') \
                        and len(plan) < self.max_plan_steps:
                    plan.append({'kind': 'verify_concept', 'target': b, 'w': rec['w']})
        steps = getattr(self.contract.model, 'skill_steps', None)
        if steps:
            for s in steps:
                if len(plan) >= self.max_plan_steps:
                    break
                plan.append({'kind': 'skill_step', 'target': s})
        return plan

    def summary(self):
        return {'decision': self.last_decision, 'plan': self.plan[:4],
                'confidence': round(getattr(self.contract.model,
                                            'reasoning_confidence', 0.0), 3),
                'margin': round(self.last_margin, 4),
                'winner': self.last_winner,
                'branch': self.last_branch,
                'log_len': len(self.evidence_log)}
