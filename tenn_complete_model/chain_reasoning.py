# -*- coding: utf-8 -*-
"""
chain_reasoning.py —— 长程多步链式推理控制器（结论回注串联，挂主链 LIF 推理柱）。

机制（红线合规）：
    复用 ReasoningEngine 的 48 个同类三态 LIF 推理柱做"每一步"的假设验证，
    本控制器只做链式调度：当前节点 →（空间关系证据选出最佳后继作为假设 A，
    其余为干扰 B）→ 推理柱验证（ev_a>=floor 且 ev_a-ev_b>=margin 才接受）→
    结论 winner **回注**为新的当前节点 → 重置状态机进入下一步，直到目标/步数上限。
    每一步的证据来自概念账本的真实空间位置 vis_channel（脉冲共现派生），
    选择/确认由 LIF 推理柱的脉冲活性与证据阈值完成，不是旁路统计模型。
    推理全程无需外部刺激：训练后脱离输入，纯内部多步链式推理，目标持续保持。

与单步判别的区别：单步是"从所有概念里选一个匹配查询的"，链式是"结论回注成
下一步前提，沿关系链多步推进"，解决长程推理的串联与目标保持。
"""

import math


class ChainReasoner:
    """多步链式推理调度器：驱动 model.reasoning 的 LIF 推理柱逐步回注推进。"""

    def __init__(self, model):
        self.m = model
        self.active = False
        self.done = False
        self.cur = None
        self.target = None
        self.rel = 'right_of'
        self.path = []
        self.steps = 0
        self.max = 6
        self.tau = 10.0
        self.pending_best = None
        self.last_concl_t = -1
        self.stall = 0

    # ------------------------------------------------------------------ #
    def start(self, start_cid, target_cid=None, max_steps=6, tau=10.0, rel='right_of'):
        self.cur = start_cid
        self.target = target_cid
        self.max = int(max_steps)
        self.tau = float(tau)
        self.rel = rel  # 'right_of' 向右 / 'left_of' 向左 / 'succ' 时序因果后继链
        self.path = [start_cid]
        self.steps = 0
        self.pending_best = None
        self.last_concl_t = -1
        self.stall = 0
        self.active = True
        self.done = False
        # 清空推理柱状态，从 idle 起链
        rc = self.m.reasoning
        rc.stage = 'idle'
        rc.last_conclusion = None
        rc.subgoal_stack = []

    # ------------------------------------------------------------------ #
    def _vc(self, cid):
        return self.m.concept.concepts.get(cid, {}).get('vis_channel')

    def _best_successor(self):
        """当前节点沿 self.rel 的最佳后继。
        rel='right_of'/'left_of'：空间关系证据 exp(-|d|/tau)，d=真实质心通道差。
        rel='succ'：时序/因果后继账本共现最强者（边强度饱和映射，事件先后共现派生）。
        返回 (best_cid, ev_best, ev_second, second_cid)；无后继返回 None。"""
        if self.rel == 'succ':
            return self._best_succ()
        cc = self._vc(self.cur)
        if cc is None:
            return None
        cands = []
        for cid, oc in self.m.concept.concepts.items():
            if cid == self.cur:
                continue
            vc = oc.get('vis_channel')
            if vc is None:
                continue
            if self.rel == 'right_of' and vc <= cc:
                continue
            if self.rel == 'left_of' and vc >= cc:
                continue
            ev = math.exp(-abs(vc - cc) / self.tau)
            cands.append((cid, ev))
        if not cands:
            return None
        cands.sort(key=lambda x: -x[1])
        best, ev_best = cands[0]
        ev_second = cands[1][1] if len(cands) > 1 else 0.0
        second = cands[1][0] if len(cands) > 1 else None
        return best, ev_best, ev_second, second

    def _best_succ(self):
        """时序/因果后继：succ 账本中当前概念共现强度最大的有效后继；次强为干扰。
        证据=边强度本身（0~1 先后共现强度，与空间链 exp(-d/tau) 同口径），
        不套证据饱和映射；账本为空返回 None。"""
        row = self.m.concept.succ.get(self.cur)
        if not row:
            return None
        ranked = [(b, e) for b, e in row.items() if b in self.m.concept.concepts]
        if not ranked:
            return None
        ranked.sort(key=lambda kv: -kv[1])
        best, e = ranked[0]
        ev_best = e
        ev_second = 0.0
        second = None
        if len(ranked) > 1:
            second, e2 = ranked[1]
            ev_second = e2
        return best, ev_best, ev_second, second

    # ------------------------------------------------------------------ #
    def make_inputs(self):
        """每拍提供当前步的推理输入；链结束返回 None。"""
        if self.steps >= self.max or (self.target is not None and self.cur == self.target):
            self.active = False
            self.done = True
            return None
        bs = self._best_successor()
        if bs is None:
            self.active = False
            self.done = True
            return None
        best, ev_best, ev_second, second = bs
        self.pending_best = best
        cur_id = self.m.concept._identity_of(self.m.concept.concepts[self.cur])
        return {'premise': [str(cur_id)],
                'goal': [str(self.target)],
                'hyp_a': [best],
                'hyp_b': [second] if second is not None else [],
                'verify': {'A': ev_best, 'B': ev_second},
                'gate': float(self.m.gating.gains.get('reason', 1.0))}

    def on_step(self):
        """每拍在 reasoning.step 后调用：检测结论并回注，串联下一步。"""
        rc = self.m.reasoning
        lc = rc.last_conclusion
        if lc and lc.get('t', -1) != self.last_concl_t:
            self.last_concl_t = lc['t']
            if lc.get('side') == 'A' and self.pending_best is not None:
                self.cur = self.pending_best
                self.path.append(self.cur)
                self.steps += 1
            else:
                # 未接受最佳后继（证据不足/歧义）→ 链停（诚实终止，不硬推）
                self.active = False
                self.done = True
            rc.stage = 'idle'
            rc.last_conclusion = None
            rc.subgoal_stack = []
            self.stall = 0
        else:
            self.stall += 1
            if self.stall > 60:
                # 状态机长时间无结论（卡死兜底）→ 终止，不死锁
                self.active = False
                self.done = True
