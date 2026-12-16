# -*- coding: utf-8 -*-
"""
goal_stack.py —— 长程推理目标栈（卡点 4：多步推理链保持与重锚定）

职责：
    多步推理不只在单链状态机里推进，另设目标栈维持「根目标 → 中间步骤」的
    层级。根目标锚定不衰减，中间步骤按 τ_plan 衰减；每完成一步弹栈并立即对
    新栈顶目标做一次回忆重锚定，防止上下文漂移。当前活跃锚点集合若与栈顶
    目标的预期锚点集合连续 6 拍无交集，判定跑偏，强制回忆栈顶目标。

合规边界：
    - 不写核心权重/电导；链保持手段是「目标栈账本 + 合法回忆重放重锚定」；
    - 目标栈深度上限 max_depth，单次规划步数上限 plan_steps，超出分轮执行；
    - 目标身份来自真实推理/提问派生的概念 cid，不硬编码。

接线：
    每拍 reasoning_core.update 之后调用 update(t)；读取 reasoning_engine 的
    pending_subgoal 与 concept 活跃锚点；通过 replay_sys.request_recall_replay
    做重锚定。current_goal() 供推理核与输出读取。
"""


class GoalStack:
    """目标栈：层级维持 + 每步重锚定 + 跑偏检测 + 空转解除。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.tau_plan = float(p.get('gs_tau_plan', 60.0))   # 中间步骤衰减 | 拍 | 60
        self.max_depth = int(p.get('gs_max_depth', 3))      # 栈深上限 | 3
        self.plan_steps = int(p.get('gs_plan_steps', 4))    # 单轮规划步数上限 | 4
        self.drift_window = int(p.get('gs_drift_window', 6))  # 跑偏判定窗 | 拍 | 6
        self.stall_window = int(p.get('gs_stall_window', 40))  # 空转判定窗 | 拍 | 40
        self.stack = []           # [{cid, charge, born, root:bool}]
        self.drift_count = 0
        self.last_progress = 0
        self.t = 0
        self.reanchor_log = []    # 重锚定审计 {t, cid, reason}

    # ------------------------------------------------------------------ #
    def push(self, cid, root=False):
        """压入目标。深度超限则不压（由调用方分轮）。"""
        if cid is None or len(self.stack) >= self.max_depth:
            return False
        self.stack.append({'cid': cid, 'charge': 1.0, 'born': self.t,
                           'root': bool(root) or not self.stack})
        self.last_progress = self.t
        return True

    def pop(self):
        """弹栈（完成一步），返回被弹出的目标。"""
        if not self.stack:
            return None
        done = self.stack.pop()
        self.last_progress = self.t
        # 弹栈后立即对新栈顶重锚定
        if self.stack:
            self._reanchor(self.stack[-1]['cid'], 'after_pop')
        return done

    # ------------------------------------------------------------------ #
    def _reanchor(self, cid, reason):
        """经合法回忆重放通路对目标重锚定（不写权重）。"""
        if cid in self.contract.concepts():
            self.contract.replay_sys().request_recall_replay(cid)
            self.reanchor_log.append({'t': self.t, 'cid': cid, 'reason': reason})

    def _expected_anchors(self):
        """栈顶目标的预期锚点集合：该目标概念的成员簇。"""
        if not self.stack:
            return set()
        top = self.stack[-1]
        oc = self.contract.concepts().get(top['cid'])
        return set(oc.get('cluster_ids', [])) if oc else set()

    # ------------------------------------------------------------------ #
    def update(self, t):
        """每拍：中间步骤衰减 → 子目标收口弹栈 → 跑偏检测重锚定 → 空转解除。"""
        import math
        self.t = int(t)
        if not self.stack:
            self.drift_count = 0
            return 0
        # (1) 中间步骤衰减（根目标锚定不衰减）
        k = math.exp(-1.0 / max(self.tau_plan, 1e-6))
        for g in self.stack:
            if not g['root']:
                g['charge'] *= k
        # (2) 推理柱子目标收口 → 对应步骤完成弹栈
        eng = self.contract.reasoning_engine()
        if eng.pending_subgoal() is None and len(self.stack) > 1:
            # 无挂起子目标且栈深 >1：认为当前中间步骤已收口
            self.pop()
        # (3) 跑偏检测：活跃锚点与栈顶预期锚点连续无交集
        expected = self._expected_anchors()
        active_members = set()
        for cid in self.contract.concept_mgr().active_concepts():
            oc = self.contract.concepts().get(cid)
            if oc:
                active_members |= set(oc.get('cluster_ids', []))
        if expected and not (expected & active_members):
            self.drift_count += 1
        else:
            self.drift_count = 0
        if self.drift_count >= self.drift_window:
            self._reanchor(self.stack[-1]['cid'], 'drift')
            self.drift_count = 0
        # (4) 空转解除：栈顶超 stall_window 无进展 → 弹回根目标并重锚定
        if self.t - self.last_progress >= self.stall_window and len(self.stack) > 1:
            self.stack = [self.stack[0]]
            self._reanchor(self.stack[0]['cid'], 'stall')
            self.last_progress = self.t
        return len(self.stack)

    # ------------------------------------------------------------------ #
    def current_goal(self):
        return self.stack[-1]['cid'] if self.stack else None

    def root_goal(self):
        return self.stack[0]['cid'] if self.stack else None

    def summary(self):
        return {'depth': len(self.stack),
                'goals': [g['cid'] for g in self.stack],
                'root': self.root_goal(),
                'drift_count': self.drift_count,
                'n_reanchor': len(self.reanchor_log)}
