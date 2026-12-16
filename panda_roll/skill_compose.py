# -*- coding: utf-8 -*-
"""
skill_compose.py —— 技能与过程组合（推理/操作/验证过程沉淀为可复用结构）

职责：
    把真实发生的「前提 → 假设验证 → 结论」过程（来自推理链 + 环境信用）
    沉淀为技能（过程结构账本）；新任务到达时优先按前提签名匹配组合已有
    技能，把技能步骤作为子目标序列注入推理柱；执行失败 → 回滚事件
    （撤销已注入步骤、回主链复核）。技能不是无中心黑箱：调用、失败、
    修正全部回到推理/目标/WM 真实状态。

本文件不是什么：
    - 不是固定答案库：技能是可复用的过程结构，执行仍由脉冲动力学完成；
    - 不是「迁移成功」打印：技能注入改变推理下一步真实输入。

✅ 保留（推理链记录、延迟信用机制）
➕ 新增（推导依据：W6 类「过程复用优于重写」结论 → 技能=验证过的
    过程模板；E-04 巩固倍率 → 技能权重按信用固化）
"""


class SkillComposer:
    """技能沉淀/匹配/组合/回滚：真实过程结构账本。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.match_thresh = float(p.get('sc_match_thresh', 0.5))  # 前提匹配阈 | 0.5
        self.credit_consolidate = float(p.get('sc_cons', 0.2))    # 信用固化 | 0.2
        self.max_steps = int(p.get('sc_max_steps', 4))            # 技能步数上限 | 4
        self.skills = []           # {'pre', 'steps', 'w', 'uses', 'fails'}
        self.active_skill = None   # 当前执行中的技能（注入序列）
        self.rollbacks = []
        self.t = 0

    # ------------------------------------------------------------------ #
    def _pre_signature(self):
        """当前任务前提签名：目标描述 + 候选概念属性集合（真实状态）。"""
        tokens = tuple(sorted(self.contract.model.last_question_tokens))
        attrs = tuple(sorted(
            str(oc['attrs']) for oc in self.contract.concepts().values()
            if oc.get('active', 0) > 0.02))
        return (tokens, attrs)

    def _pre_distance(self, a, b):
        """前提签名距离（token 重合 + 属性重合，显式）。"""
        ta, aa = a
        tb, bb = b
        inter = len(set(ta) & set(tb))
        d_tok = 1.0 - inter / max(1, max(len(set(ta)), len(set(tb))))
        inter_a = len(set(aa) & set(bb))
        d_att = 1.0 - inter_a / max(1, max(len(set(aa)), len(set(bb))))
        return 0.5 * d_tok + 0.5 * d_att

    # ------------------------------------------------------------------ #
    def update(self, t, credit):
        """每拍：沉淀（结论+信用）→ 匹配 → 组合注入 → 失败回滚（显式）。"""
        self.t = int(t)
        self.rollbacks = []
        # (1) 沉淀：真实结论 + 正信用 → 技能
        concl = self.contract.last_conclusion()
        if concl is not None and concl.get('t') == self.t and credit == 1:
            steps = []
            for ch in self.contract.reasoning_engine().history():
                if ch['stage'] in ('premise', 'hypothesize', 'verify', 'conclude'):
                    steps.append(ch['stage'])
            if steps and len(steps) <= self.max_steps + 1:
                self.skills.append({'pre': self._pre_signature(), 'steps': steps,
                                    'w': 0.5 + self.credit_consolidate,
                                    'uses': 0, 'fails': 0})
        # (2) 匹配：当前前提 vs 技能前提（距离显式）
        if self.active_skill is None and self.contract.model.question_active:
            cur = self._pre_signature()
            best = None
            best_score = 1.0
            for sk in self.skills:
                d = self._pre_distance(cur, sk['pre'])
                if d < best_score:
                    best_score = d
                    best = sk
            if best is not None and (1.0 - best_score) >= self.match_thresh:
                self.active_skill = best
                best['uses'] += 1
                # (3) 组合注入：技能步骤作为推理子目标序列（真实写入）
                self.contract.model.skill_steps = list(best['steps'])
        # (4) 执行失败回滚：负信用 → 撤销注入 + 回主链复核
        if credit == -1 and self.active_skill is not None:
            self.active_skill['fails'] += 1
            self.active_skill['w'] = max(0.1, self.active_skill['w'] * 0.8)
            self.rollbacks.append({'t': self.t, 'skill': self.active_skill['steps'][:2],
                                   'action': 'rollback_to_reasoning'})
            self.active_skill = None
            self.contract.model.skill_steps = []
            self.contract.model.question_active = True   # 真实回主链复核
        # 成功完成：释放活动技能
        if self.active_skill is not None and concl is not None \
                and concl.get('t') == self.t:
            self.active_skill = None
            self.contract.model.skill_steps = []
        return len(self.skills)

    def summary(self):
        return {'n_skills': len(self.skills),
                'skills': [{'w': round(s['w'], 3), 'uses': s['uses'],
                            'fails': s['fails'], 'steps': s['steps'][:2]}
                           for s in self.skills],
                'rollbacks': self.rollbacks[-3:]}
