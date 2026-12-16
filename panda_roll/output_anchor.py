# -*- coding: utf-8 -*-
"""
output_anchor.py —— 输出锚定与执行回环（卡点 9：核心表征 → 可执行输出）

职责：
    把核心推理结论稳定映射为可执行的结构化输出。输出以「锚点 + 参数槽」组织：
    每个动作带前置条件（所需锚点证据下限），前置条件不足则不发动作、改发补查。
    输出连接挂在锚点上，与概念连接共用同一套「迹登记 → 门控固化 → 延迟信用
    落权」规则：正确结论反复出现会压实对应输出通路，错误结论被负信用削弱。

合规边界：
    - 动作动词表由环境层给出（环境标签，不进核心）；本件只做结构化组装与
      前置条件校验，不引入监督信号修改核心；
    - 输出连接的迹/固化/落权走既有 FullPlasticity 通道，不硬写权重；
    - 前置条件不满足时不发动作，保证「推理结果可落地」与「不盲目执行」兼得。

接线：
    每拍输出相调用 update(t)；读 last_conclusion、anchor_graph、concept 证据；
    写 output_links 迹（经 model.plasticity）；返回结构化动作或补查请求。
"""


class OutputAnchor:
    """输出锚定：结构化动作 + 前置条件 + 输出连接执行回环。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.precondition_ev = float(p.get('oa_precondition_ev', 0.18))  # 前置证据下限 | 0.18
        self.out_channels = int(p.get('oa_channels', 4))   # 输出通道数 | 4
        self.trace_inc = float(p.get('oa_trace_inc', 0.2))  # 输出迹增量 | 0.2
        # 环境给定的动作动词表（环境层标签）：动词 → 所需前置证据模态
        self.verbs = dict(p.get('oa_verbs', {
            'name': 'text',        # 命名：需要文本证据
            'point': 'vision',     # 指示：需要视觉证据
            'match_sound': 'audio',  # 声音匹配：需要听觉证据
        }))
        self.last_action = None
        self.action_log = []      # 执行审计 {t, verb, anchor, ok}
        self.t = 0

    # ------------------------------------------------------------------ #
    def _anchor_of_winner(self, winner):
        ag = getattr(self.contract.model, 'anchor_graph', None)
        if ag is not None:
            return ag.anchor_of(winner)
        return winner

    def _register_output_trace(self, anchor):
        """结论产生时对获胜锚点的输出通道登记迹（经既有可塑性账本）。"""
        fp = getattr(self.contract.model, 'plasticity', None)
        if fp is None or anchor is None:
            return
        for ch in range(self.out_channels):
            key = (anchor, ch)
            rec = fp.output_links.get(key)
            if rec is None:
                fp.output_links[key] = {'w': 0.0, 'trace': 0.0, 'born': self.t,
                                        'last_active': self.t, 'protect': 0}
                rec = fp.output_links[key]
            rec['trace'] = min(getattr(fp, 'trace_max', 2.0),
                               rec.get('trace', 0.0) + self.trace_inc)
            rec['last_active'] = self.t

    # ------------------------------------------------------------------ #
    def build_action(self, verb, winner):
        """按前置条件构造结构化动作；前置不足返回补查请求。

        前置证据 = 概念活性与其在该模态原始共现证据的较大者（命名走 name 字段
        而非 raw text 证据，故不能只用 evidence_for(text)）。"""
        anchor = self._anchor_of_winner(winner)
        need_mod = self.verbs.get(verb, 'audio')
        cm = self.contract.concept_mgr()
        oc = cm.concepts.get(winner) if winner is not None else None
        ev = 0.0
        if oc is not None:
            ev = float(oc.get('active', 0.0))
            d = oc.get('raw', {}).get(need_mod, {})
            s = sum(d.values())
            if s > 0:
                ev = max(ev, s / (getattr(cm, 'evidence_k', 1.0) + s))
        ok = ev >= self.precondition_ev
        action = {'verb': verb, 'target_anchor': anchor, 'winner': winner,
                  'params': {'evidence': round(ev, 3), 'modality': need_mod},
                  'precondition_met': bool(ok)}
        if not ok:
            action['recheck'] = {'modality': need_mod, 'winner': winner}
        return action

    # ------------------------------------------------------------------ #
    def update(self, t):
        """每拍：结论存在时登记输出迹并按需构造动作；记录执行回环。"""
        self.t = int(t)
        concl = self.contract.last_conclusion()
        if concl is None:
            self.last_action = None
            return None
        winner = concl.get('winner')
        anchor = self._anchor_of_winner(winner)
        # 输出迹登记（执行回环的「迹」侧；固化与落权由既有可塑性完成）
        self._register_output_trace(anchor)
        # 默认动作：有命名通路则命名，否则声音匹配（环境动词表）
        cm = self.contract.concept_mgr()
        info = cm.recall(winner) if winner is not None else None
        verb = 'name' if (info and info.get('name')) else 'match_sound'
        action = self.build_action(verb, winner)
        self.last_action = action
        self.action_log.append({'t': self.t, 'verb': verb, 'anchor': anchor,
                                'ok': action['precondition_met']})
        return action

    # ------------------------------------------------------------------ #
    def summary(self):
        fp = getattr(self.contract.model, 'plasticity', None)
        n_out = len(getattr(fp, 'output_links', {})) if fp is not None else 0
        return {'last_action': self.last_action,
                'n_output_links': n_out,
                'n_actions': len(self.action_log),
                'n_precondition_fail': sum(1 for a in self.action_log if not a['ok'])}
