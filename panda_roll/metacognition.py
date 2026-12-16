# -*- coding: utf-8 -*-
"""
metacognition.py —— 元认知与边界（已知/记得/推断/不确定/冲突/不知道 + abstain）

职责：
    对每个概念与当前答案维护显式认知状态：known / remembered / inferred /
    uncertain / conflict / unknown，全部由真实状态派生（绑定年龄、原始
    证据强度、冲突标记、推理置信、证据缺口）。信息不足时真实动作：
    暂停输出（abstain_flag）、补查（注入内部提问/回忆请求）、重放
    （replay_general 请求）、降置信（写入共享状态）。错误假设如何被发现
    与修订写入 revision_log（负信用 + 推理链记录）。禁止“自信输出”
    掩盖缺口。

本文件不是什么：
    - 不是自信度打印：状态改变输出门/推理/重放的真实行为；
    - 不是事后审计：状态与动作在当拍计算并生效。

✅ 保留（G-02 漂移校正、G-03 三档决策）
➕ 新增（推导依据：台账「错误假设被发现即修订」类结论 → revision_log
    绑定推理链；F-05 负信用 → abstain 触发）
"""


class Metacognition:
    """元认知：认知状态账本 + abstain/补查/重放/修订真实动作。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.known_age = int(p.get('mc_known_age', 120))          # 记得→已知年龄阈 | 步 | 120
        self.evidence_thresh = float(p.get('mc_ev_thresh', 0.35))  # 证据强度阈 | 0.35
        self.confidence_floor = float(p.get('mc_conf_floor', 0.55))  # 置信下限 | 0.55
        self.states = {}           # cid → 认知状态
        self.revision_log = []     # 错误假设修订记录
        self.abstain_flag = False
        self.t = 0

    # ------------------------------------------------------------------ #
    def update(self, t, credit):
        """每拍：派生认知状态 → abstain/补查/重放动作 → 修订记录（显式）。"""
        self.t = int(t)
        concl = self.contract.last_conclusion()
        # (1) 概念认知状态派生（真实状态 → 状态标签，显式规则）
        for cid, oc in self.contract.concepts().items():
            age = self.t - oc.get('born', self.t)
            ev = self.contract.concept_mgr().evidence_for(
                cid, 'audio', self.contract.model.queried_audio_tags)
            if oc.get('status') == 'conflict':
                state = 'conflict'
            elif oc.get('code') is None:
                state = 'unknown'
            elif age >= self.known_age and ev >= self.evidence_thresh:
                state = 'known'
            elif ev >= self.evidence_thresh:
                state = 'remembered'
            elif ev > 0.05:
                state = 'inferred'
            else:
                state = 'uncertain'
            self.states[cid] = {'state': state, 'age': age,
                                'evidence': round(ev, 3)}
        # (2) 答案级 abstain：无结论且问题在途 → 暂停输出 + 补查
        conf = getattr(self.contract.model, 'reasoning_confidence', 0.0)
        has_answer = concl is not None
        self.abstain_flag = bool(
            getattr(self.contract.model, 'abstain_flag', False) or
            (self.contract.model.question_active and not has_answer and
             self.t - getattr(self.contract.model, 'question_since', 0) > 30) or
            (has_answer and conf < self.confidence_floor))
        self.contract.model.meta_states = {
            'abstain': self.abstain_flag,
            'uncertain_count': sum(1 for s in self.states.values()
                                   if s['state'] in ('uncertain', 'conflict', 'unknown')),
            'prediction_error': 1.0 if credit == -1 else 0.0,
        }
        # (3) 补查/重放请求：abstain → 真实请求（被下一拍注意/重放读取）
        if self.abstain_flag:
            self.contract.model.attention_request = {'recall': 0.8, 'thought': 0.6}
        # (4) 修订记录：负信用 → 记录错误假设与推理链（真实记录）
        if credit == -1 and concl is not None:
            chain_tail = self.contract.reasoning_engine().history()[-4:]
            self.revision_log.append({'t': self.t, 'wrong_winner': concl.get('winner'),
                                      'chain': [(c['stage'], c['detail'][:30])
                                                for c in chain_tail]})
        return dict(self.states)

    def state_of(self, cid):
        return self.states.get(cid, {}).get('state', 'unknown')

    def summary(self):
        counts = {}
        for s in self.states.values():
            counts[s['state']] = counts.get(s['state'], 0) + 1
        return {'states': counts, 'abstain': self.abstain_flag,
                'revisions': len(self.revision_log)}
