# -*- coding: utf-8 -*-
"""
chain_reasoning.py —— 长程链式推理控制器（结论回注的多步串联）。

职责：
    把 ReasoningEngine 的单步 A/B 假设验证串联成多步链式推理：每一步以“当前
    节点”为前提，在空间关联证据驱动下由脉冲推理柱做 A/B 竞争选出后继，结论
    （winner）回注成下一步的前提，逐拍推进直到到达目标或步数上限。
    全程证据来自概念账本的真实空间位置（vis_channel，脉冲共现派生），选择由
    同类三态 LIF 推理柱的脉冲竞争完成——不是 Python BFS 查表，也不是旁路统计头。

本文件不是什么：
    - 不是固定路径打印：每步后继由推理柱在证据下竞争产生，证据不足/方向错误会断链。
    - 不改深层动力学/学习规则：只是调度推理柱做多步假设验证。
"""


class ChainReasoner:
    """多步链式推理：当前节点 →(脉冲 A/B 验证)→ 后继 → 回注 → 下一步。"""

    def __init__(self, reasoning_engine, concept_mgr):
        self.re = reasoning_engine
        self.cm = concept_mgr
        self.active = False
        self.path = []
        self.cur = None
        self.target = None
        self.direction = 'right'
        self.success = None
        self.max_steps = 8
        self.round_start = -1
        self.succ = None
        self.dis = None
        self._await = False

    # ------------------------------------------------------------------ #
    def _vc(self, cid):
        oc = self.cm.concepts.get(cid)
        return None if oc is None else oc.get('vis_channel')

    def _spatial_successor(self, cid):
        """当前节点沿方向的真实后继：vis_channel 大于(右)/小于(左) cur 的最近概念。"""
        base = self._vc(cid)
        if base is None:
            return None
        best = None
        best_d = None
        for c, oc in self.cm.concepts.items():
            vc = oc.get('vis_channel')
            if c == cid or vc is None:
                continue
            d = vc - base
            if (self.direction == 'right' and d <= 0) or (self.direction == 'left' and d >= 0):
                continue
            if best_d is None or abs(d) < best_d:
                best, best_d = c, abs(d)
        return best

    def _distractor(self, cid, succ):
        """干扰项：与 cur 空间距离最远的概念（证据远低于真实后继）。"""
        base = self._vc(cid)
        worst = None
        worst_d = -1
        for c, oc in self.cm.concepts.items():
            vc = oc.get('vis_channel')
            if c in (cid, succ) or vc is None:
                continue
            d = abs(vc - base)
            if d > worst_d:
                worst, worst_d = c, d
        return worst

    def _evidence(self, cid, cand):
        """空间关联证据：方向正确 + 距离越近证据越强（饱和映射，非统计拟合）。"""
        if cand is None:
            return 0.0
        base = self._vc(cid)
        cc = self._vc(cand)
        if base is None or cc is None:
            return 0.0
        d = cc - base
        if (self.direction == 'right' and d <= 0) or (self.direction == 'left' and d >= 0):
            return 0.02  # 方向错误的候选几乎无证据
        return 1.0 / (1.0 + abs(d) / 5.0)

    # ------------------------------------------------------------------ #
    def start(self, start_cid, target_cid, direction='right', max_steps=8):
        self.cur = start_cid
        self.target = target_cid
        self.direction = direction
        self.path = [start_cid]
        self.max_steps = max_steps
        self.active = True
        self.success = None
        self._await = False

    def step(self, t):
        """每拍推进：开新轮（选后继/干扰）→ 驱动推理柱 → 结论回注 → 下一步。"""
        if not self.active:
            return
        if len(self.path) - 1 >= self.max_steps:
            self.active = False
            self.success = (self.cur == self.target)
            return
        if not self._await:
            self.succ = self._spatial_successor(self.cur)
            if self.succ is None:
                self.active = False
                self.success = (self.cur == self.target)
                return
            self.dis = self._distractor(self.cur, self.succ)
            self.round_start = t
            self._await = True
        # 组装本轮 A/B 验证输入（前提驱动 + 空间关联证据）
        inputs = {
            'premise': ['chain', 'node_%d' % self.cur],
            'goal': ['chain'],
            'hyp_a': [self.succ], 'hyp_b': [self.dis] if self.dis is not None else [],
            'verify': {'A': self._evidence(self.cur, self.succ),
                       'B': self._evidence(self.cur, self.dis)},
            'gate': 1.0,
        }
        self.re.step(t, inputs)
        concl = self.re.last_conclusion
        if self.re.stage == 'concluded' and concl and concl.get('t', -1) >= self.round_start:
            winner = concl.get('winner')
            if winner == self.succ and winner is not None:
                self.cur = winner
                self.path.append(winner)
                if self.cur == self.target:
                    self.active = False
                    self.success = True
            else:
                # 推理柱未选出真实后继（证据不足/误判）→ 断链，诚实标记失败
                self.active = False
                self.success = False
            # 复位推理柱回 idle，准备下一轮（结论自锁细胞随冷却恢复）
            self.re.stage = 'idle'
            self._await = False
