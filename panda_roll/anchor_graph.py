# -*- coding: utf-8 -*-
"""
anchor_graph.py —— 锚点图（卡点 1：概念分裂的锚点归并与条件通路索引）

职责：
    在冻结概念账本（concept.concepts，键为 cid）之上维护一层「锚点索引」：
    同一实体的多条多模态/多时序条件通路共享一个 anchor_id。归并判据完全
    复用基座已验证的同源判定（concept._sibling_match：身份码相同 / 三模态
    主导一致 / 视觉主锚点一致，且视觉不互斥），不做统计聚类、不算向量距离。
    active_anchors() 把当前活跃概念按锚点去重，同一实体在推理候选里只占一席，
    消除「同框对象被当不同概念」造成的并列误连与混绑。

本文件不是什么：
    - 不是新概念层：不写突触权重、不改深层动力学，只维护 cid→anchor 的映射账本；
    - 不是统计分类头：归并只依据基座同源判定与真实共现派生签名；
    - 不删除概念：原始 cid 账本保持不动，锚点只是索引视图，可追溯。

接线：
    每拍 concept_rel 之后调用 update(t)；reasoning_core / 输出层可调用
    active_anchors() 与 anchor_of(cid) 读取去重后的候选视图。
"""

from concept import ConceptFormation  # noqa: F401  （仅文档锚定，不实例化）


class AnchorGraph:
    """锚点索引：cid → anchor_id，条件通路登记，活跃锚点去重视图。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        # 归并冷却（形成周期数）：防止同一对概念在相邻周期间反复拆并抖动
        self.merge_cooldown = int(p.get('ag_merge_cooldown', 4))
        # 通路登记最小签名内容：两概念签名实质标签数下限，低于不建通路
        self.min_sig_labels = int(p.get('ag_min_sig_labels', 2))
        self.anchor_of_cid = {}     # cid → anchor_id
        self.anchors = {}           # anchor_id → {members:[cid], pathways:{cid:cond}, born, last_merge}
        self.next_anchor = 0
        self.t = 0
        self.merge_log = []         # 归并审计 {t, anchor, absorbed_cid}
        self.candidate_index = bool(p.get('ag_candidate_index', True))
        self.last_pair_candidates = 0

    @staticmethod
    def _add_group_pairs(groups, candidates):
        """组内下标对加入候选；组号只来自原同源判据的必要条件。"""
        for group in groups.values():
            for x in range(len(group)):
                for y in range(x + 1, len(group)):
                    i, j = group[x], group[y]
                    candidates.add((min(i, j), max(i, j)))

    def _candidate_pairs(self, items, labels, cm):
        """`_sibling_match_pre` 三条入口的严格超集，不替代原同源判据。"""
        candidates = set()
        by_code, by_labels, by_visual_exact = {}, {}, {}
        by_geo = {}
        for i, (cid, oc) in enumerate(items):
            code = oc.get('code')
            if code is not None:
                by_code.setdefault(code, []).append(i)
            la = labels[cid]
            if all(la[k] is not None for k in range(3)):
                by_labels.setdefault(tuple(la), []).append(i)
            if la[0] is not None and la[1] is not None:
                by_visual_exact.setdefault((la[0], la[1]), []).append(i)
                geo = cm._geo_vec(la[0])
                if geo is not None:
                    by_geo.setdefault((geo[1], geo[2], la[1]), []).append(i)
        self._add_group_pairs(by_code, candidates)
        self._add_group_pairs(by_labels, candidates)
        self._add_group_pairs(by_visual_exact, candidates)
        # 角点档允许差 1、凸度/闭合/颜色必须同档；同组再过滤角点差。
        for group in by_geo.values():
            for x in range(len(group)):
                for y in range(x + 1, len(group)):
                    i, j = group[x], group[y]
                    ga = cm._geo_vec(labels[items[i][0]][0])
                    gb = cm._geo_vec(labels[items[j][0]][0])
                    if abs(ga[0] - gb[0]) <= 1:
                        candidates.add((min(i, j), max(i, j)))
        out = {}
        for i, j in candidates:
            out.setdefault(i, []).append(j)
        for js in out.values():
            js.sort()
        self.last_pair_candidates = len(candidates)
        return out

    # ------------------------------------------------------------------ #
    def _cm(self):
        return self.contract.concept_mgr()

    def _condition_of(self, oc):
        """条件通路的模态标签：该概念签名里出现的模态集合（多模态/视角标记）。"""
        sig = oc.get('sig', {})
        return '|'.join(sorted(m for m in sig if sig.get(m)))

    def _new_anchor(self, cid, oc):
        aid = self.next_anchor
        self.next_anchor += 1
        self.anchor_of_cid[cid] = aid
        self.anchors[aid] = {'members': [cid],
                             'pathways': {cid: self._condition_of(oc)},
                             'born': self.t, 'last_merge': -10 ** 9}
        return aid

    # ------------------------------------------------------------------ #
    def update(self, t):
        """每拍同步锚点索引：新 cid 建锚点；同源 cid 归并到同一锚点。"""
        self.t = int(t)
        cm = self._cm()
        concepts = self.contract.concepts()
        # (1) 新出现的 cid：尚无锚点则先独立建锚点
        for cid, oc in concepts.items():
            if cid not in self.anchor_of_cid:
                self._new_anchor(cid, oc)
        # (2) 已消失的 cid（被基座回并删除）：从索引清除，保留审计
        for cid in list(self.anchor_of_cid.keys()):
            if cid not in concepts:
                aid = self.anchor_of_cid.pop(cid)
                anc = self.anchors.get(aid)
                if anc and cid in anc['members']:
                    anc['members'].remove(cid)
                    anc['pathways'].pop(cid, None)
        # (3) 同源归并：同一实体被登记成多个 cid 时，收回同一锚点
        items = [(cid, oc) for cid, oc in concepts.items()
                 if sum(len(d) for d in oc.get('sig', {}).values()) >= self.min_sig_labels]
        # 工程化（#709）：主导标签每概念算一次，配对时复用。原实现每对重算两侧
        # `_dominant_labels`（100 拍 28 万次，占整拍 48%），判据完全不变。
        labels = {cid: cm._dominant_labels(oc['sig']) for cid, oc in items}
        candidate_map = self._candidate_pairs(items, labels, cm) if self.candidate_index else None
        if not self.candidate_index:
            self.last_pair_candidates = len(items) * max(0, len(items) - 1) // 2
        for i in range(len(items)):
            cid_a, a = items[i]
            aid_a = self.anchor_of_cid.get(cid_a)
            if aid_a is None:
                continue
            anc_a = self.anchors.get(aid_a)
            if anc_a is None:
                continue
            if self.t - anc_a['last_merge'] < self.merge_cooldown:
                continue
            la = labels[cid_a]
            later = candidate_map.get(i, ()) if candidate_map is not None else range(i + 1, len(items))
            for j in later:
                cid_b, b = items[j]
                aid_b = self.anchor_of_cid.get(cid_b)
                if aid_b is None or aid_b == aid_a:
                    continue
                # 同源判定完全复用基座：身份码/三模态主导/视觉主锚点，且视觉不互斥
                if not cm._sibling_match_pre(a, b, la, labels[cid_b]):
                    continue
                # 归并：b 的锚点成员并入 a 的锚点，条件通路按模态登记
                anc_b = self.anchors.get(aid_b)
                for cid in list(anc_b['members']) if anc_b else [cid_b]:
                    if cid not in anc_a['members']:
                        anc_a['members'].append(cid)
                    anc_a['pathways'][cid] = self._condition_of(concepts.get(cid, b))
                    self.anchor_of_cid[cid] = aid_a
                anc_a['last_merge'] = self.t
                if anc_b is not None and not anc_b['members']:
                    self.anchors.pop(aid_b, None)
                self.merge_log.append({'t': self.t, 'anchor': aid_a,
                                       'absorbed_anchor': aid_b, 'cid': cid_b})
        return len(self.anchors)

    # ------------------------------------------------------------------ #
    def anchor_of(self, cid):
        """概念的锚点 id（无则 None）。"""
        return self.anchor_of_cid.get(cid)

    def active_anchors(self):
        """活跃锚点去重视图：{anchor_id: 代表 cid}。

        同一实体在当前活跃概念里只出现一次，代表 cid 取该锚点下活性最高者。
        供推理候选组装与输出层使用，替代直接遍历 concepts。"""
        cm = self._cm()
        act = cm.active_concepts()
        best = {}
        for cid in act:
            aid = self.anchor_of_cid.get(cid)
            if aid is None:
                continue
            oc = self.contract.concepts().get(cid, {})
            a = float(oc.get('active', 0.0))
            if aid not in best or a > best[aid][1]:
                best[aid] = (cid, a)
        return {aid: cid for aid, (cid, _a) in best.items()}

    def summary(self):
        return {'n_anchors': len(self.anchors),
                'n_mapped': len(self.anchor_of_cid),
                'n_merges': len(self.merge_log),
                'multi_pathway': sum(1 for a in self.anchors.values()
                                     if len(a['members']) > 1)}
