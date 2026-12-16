# -*- coding: utf-8 -*-
"""cross_modal.py —— 跨模态召回与属性互查（读账本，不写权重）。

它解决什么：
    "教会它 圆=低音，它能不能只听到低音就知道是圆？"
    这不是新机制，是**已有绑定账本的读取路径**。共现把视觉/音频/文本绑到同一
    cid（概念形成层已做），这里只是按模态签名去账本里查同一个 cid，再把该 cid
    在另一模态的属性读出来。所以它不训练、不写突触、不做统计匹配——
    查的是"共现证据落在哪个锚点上"，返回的是那个锚点已经带有的属性。

合规边界（红线）：
    - 只读 `contract.concepts()` 的 sig/attrs/name，不写 sig、不写权重、不建新概念；
    - 打分用 sig 里已累积的标签权重（共现产物），不引入外部标签或向量相似度；
    - 没有足够证据时返回 None（显式"不知道"），不硬猜。

和其他件的关系：
    - `ConceptRelation._concept_of_sig` 是"视觉签名→概念"的单模态入口；
      这里把入口扩成三模态、并且补"概念→另一模态属性"的反向读出。
    - 推理链（chain_reasoner/chain）吃的是 cid，所以只要 cid 是跨模态归并的，
      关系推理天然可跨模态起头——本模块提供 `cid_of_modality` 做这个转换。
"""


class CrossModalRecall:
    """跨模态召回：模态签名 ↔ cid ↔ 其他模态属性。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.min_score = float(p.get('xm_min_score', 0.05))   # 最低证据分 | 0.05
        self.last_trace = None                               # 最近一次召回轨迹（可解释）

    # ------------------------------------------------------------------ #
    @staticmethod
    def _is_pitch_tag(tag):
        if not isinstance(tag, str):
            return False
        if tag in ('low', 'mid', 'high'):
            return True
        if len(tag) > 1 and tag[0] == 'p' and (tag[1:].isdigit()
                                               or (tag[1] == '-' and tag[2:].isdigit())):
            return True
        return False

    @staticmethod
    def _shape_of(oc):
        """概念的形状：attrs 优先（已锚定身份），签名主导兜底。"""
        a = oc.get('attrs') or {}
        sh = a.get('vision_shape')
        if sh is not None:
            return sh
        vis = (oc.get('sig') or {}).get('vision') or {}
        cands = [(t, v) for t, v in vis.items()
                 if (t in ('circle', 'square', 'triangle', 'quad', 'blob'))
                 or (isinstance(t, str) and t.startswith('g') and 'v' in t and 'k' in t)]
        return max(cands, key=lambda kv: kv[1])[0] if cands else None

    @staticmethod
    def _color_of(oc):
        a = oc.get('attrs') or {}
        c = a.get('vision_color')
        if c is not None:
            return c
        vis = (oc.get('sig') or {}).get('vision') or {}
        cands = [(t, v) for t, v in vis.items() if isinstance(t, str)
                 and t.startswith('color_')]
        return max(cands, key=lambda kv: kv[1])[0] if cands else None

    @classmethod
    def _pitch_of(cls, oc):
        a = oc.get('attrs') or {}
        p = a.get('audio')
        if p is not None:
            return p
        aud = (oc.get('sig') or {}).get('audio') or {}
        cands = [(t, v) for t, v in aud.items() if cls._is_pitch_tag(t)]
        return max(cands, key=lambda kv: kv[1])[0] if cands else None

    @staticmethod
    def _timbre_of(oc):
        aud = (oc.get('sig') or {}).get('audio') or {}
        cands = [(t, v) for t, v in aud.items()
                 if isinstance(t, str) and t.startswith('timbre_')]
        return max(cands, key=lambda kv: kv[1])[0] if cands else None

    @staticmethod
    def _texts_of(oc):
        txt = (oc.get('sig') or {}).get('text') or {}
        return sorted(txt.keys())

    # ------------------------------------------------------------------ #
    def attributes(self, cid):
        """概念的跨模态属性快照（只读）。"""
        oc = self.contract.concepts().get(cid)
        if oc is None:
            return None
        return {'cid': cid,
                'name': oc.get('name'),
                'shape': self._shape_of(oc),
                'color': self._color_of(oc),
                'pitch': self._pitch_of(oc),
                'timbre': self._timbre_of(oc),
                'texts': self._texts_of(oc),
                'cluster_n': len(oc.get('cluster_ids') or ())}

    # ------------------------------------------------------------------ #
    def recall_by(self, modality, token, topk=3, pitch_match_tol=None):
        """按单一模态签名召回概念（返回 [(cid, score, attrs)]，按分降序）。

        modality: 'vision_shape' / 'vision_color' / 'audio_pitch' / 'audio_timbre' / 'text'
        token:    该模态的标签（如 'circle' / 'color_2' / 'p6' / 'low' / 'almond'）
        打分即该标签已累积的共现证据；文本优先读 raw（真实同拍强度），其余模态读 sig。
        不做向量距离或统计相似度。
        """
        scores = []
        for cid, oc in self.contract.concepts().items():
            sig = oc.get('sig') or {}
            if modality == 'vision_shape':
                s = (sig.get('vision') or {}).get(token, 0.0)
            elif modality == 'vision_color':
                s = (sig.get('vision') or {}).get(token, 0.0)
            elif modality == 'audio_pitch':
                s = (sig.get('audio') or {}).get(token, 0.0)
                if s == 0.0 and pitch_match_tol:
                    # 允许"邻近桶"弱召回：只用于报告诊断，不参与主判定
                    for k, v in (sig.get('audio') or {}).items():
                        if self._is_pitch_tag(k) and abs(self._bin(k) - self._bin(token)) <= pitch_match_tol:
                            s = max(s, v * 0.5)
            elif modality == 'audio_timbre':
                s = (sig.get('audio') or {}).get(token, 0.0)
            elif modality == 'text':
                # 词召回读原始共现证据。sig 是模态内归一化占比，早期错名可能
                # 长期占高位；raw 随事件衰减并累积真实同拍证据，能让后到的
                # 正确对齐证据翻案。不是向量匹配，也不是重新训练。
                rt = (oc.get('raw') or {}).get('text') or {}
                s = rt.get(token, None)
                if s is None:
                    s = (sig.get('text') or {}).get(token, 0.0)
                # 长期名召回：短期事件证据可以衰减到零，已巩固的 attrs['text']
                # 仍是该概念的名字。强度取巩固时记录的事件证据；旧快照缺该字段
                # 时给最低召回阈，语义等价于“记得名字，但当前没有新证据”。
                if (oc.get('attrs') or {}).get('text') == token:
                    ltm = oc.get('text_consolidated') or {}
                    long_ev = float(ltm.get('strength', self.min_score))
                    s = max(float(s), max(self.min_score, long_ev))
            else:
                s = 0.0
            if s > 0:
                scores.append((cid, float(s), oc))
        scores.sort(key=lambda x: -x[1])
        out = [(cid, sc, self.attributes(cid)) for cid, sc, _oc in scores[:topk]]
        self.last_trace = {'modality': modality, 'token': token,
                           'hits': [(c, round(s, 3)) for c, s, _ in out]}
        return out

    @staticmethod
    def _bin(tag):
        try:
            if tag in ('low', 'mid', 'high'):
                return {'low': -12, 'mid': 0, 'high': 12}[tag]
            return int(tag[1:])
        except (ValueError, IndexError):
            return 0

    def best(self, modality, token):
        """单条召回（最高分），证据不足返回 None。"""
        hits = self.recall_by(modality, token, topk=1)
        if not hits:
            return None
        cid, sc, _ = hits[0]
        return cid if sc >= self.min_score else None

    # ------------------------------------------------------------------ #
    def translate(self, from_modality, token, to_field):
        """跨模态翻译：给 A 模态的签名，读出同一概念的 B 模态属性。

        例：translate('audio_pitch', 'p-12', 'shape') → 该音的视觉形状。
        返回 (value, cid, score)；无证据 (None, None, 0.0)。
        """
        hits = self.recall_by(from_modality, token, topk=1)
        if not hits:
            return None, None, 0.0
        cid, sc, attrs = hits[0]
        if sc < self.min_score or attrs is None:
            return None, None, sc
        return attrs.get(to_field), cid, sc

    # ------------------------------------------------------------------ #
    def cid_of_modality(self, modality, token):
        """模态签名 → cid（供关系链/推理柱起头用；跨模态推理的入口）。"""
        return self.best(modality, token)

    def binding_report(self):
        """当前账本里"至少绑了两个模态"的概念（跨模态绑定体检）。"""
        rep = []
        for cid, oc in self.contract.concepts().items():
            a = self.attributes(cid)
            mods = [m for m, v in (('vision', a['shape'] or a['color']),
                                   ('audio', a['pitch']),
                                   ('text', a['texts'])) if v]
            if len(mods) >= 2:
                rep.append({'cid': cid, 'name': a['name'], 'mods': mods,
                            'shape': a['shape'], 'color': a['color'],
                            'pitch': a['pitch'], 'texts': a['texts']})
        return rep

    def summary(self):
        return {'concepts': len(self.contract.concepts()),
                'multi_modal': len(self.binding_report()),
                'last_trace': self.last_trace}
