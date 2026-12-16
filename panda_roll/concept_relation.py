# -*- coding: utf-8 -*-
"""
concept_relation.py —— 概念、关系与组合（实例/类别/关系/假设/反例 + 部件组合 + 关系迁移）

职责：
    在冻结概念层（对象概念账本）之上形成：实例 → 类别（同属性多实例聚类）、
    关系（时空/因果/任务，与认知地图互读）、事件角色、可复用概念；
    已知部件组合新对象（同拍相邻已知签名 → 复合概念 + part_of 边）；
    已知关系迁移新场景（关系模板按通道模式匹配）；假设/反例标记来自
    推理结果（胜出者 = 假设成立，落败者 = 反例）。全部账本由真实事件
    共现、真实推理结论、真实概念状态派生，禁止只存特征向量。

本文件不是什么：
    - 不是分类头/相似度仓库：没有标签监督，类别由真实共现聚出；
    - 不是只打「迁移成功」日志：关系迁移必须写入概念账本并改变后续
      推理候选与输出（被下一拍读取）。

✅ 保留（G-01 身份唯一性、G-03 三档决策；概念账本机制）
➕ 新增（推导依据：B-02「相关性生长优于频次」→ 类别按共现聚合；
    H-01 竞争 → 假设/反例由推理胜败标记）
"""

import numpy as np

from open_perception import OpenPerception


class ConceptRelation:
    """实例/类别/关系/组合/迁移账本（真实状态派生）。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.category_min_instances = int(p.get('cr_cat_min', 2))     # 类别最少实例 | 2
        self.category_dist = float(p.get('cr_cat_dist', 0.25))       # 类别签名距离 | 0.25
        self.combo_window = int(p.get('cr_combo_window', 10))        # 组合证据窗口 | 步 | 10
        self.transfer_min_hits = int(p.get('cr_transfer_min', 2))    # 迁移最少命中 | 2
        self.categories = {}      # 类别名 → {members: [cid], sig, template}
        self.part_of = {}         # cid → [部件 cid]（复合对象，仅正式边）
        self.roles = {}           # cid → 事件角色标签
        self.hypotheses = {}      # cid → {'side': 假设/反例, 't'}
        self.relation_templates = []   # 关系模板（可迁移）
        self.combo_evidence = {}  # (cidA, cidB) → 共现强度
        # ---- 两阶段触发调度（#606 模块五） ----
        self.seg_n0 = int(p.get('cr_seg_n0', 4))        # 阶段Ⅰ基准片段数 | 4
        self.w_seg = int(p.get('cr_w_seg', 10))         # 过渡带片段数宽 | 10
        self.prov_ttl = int(p.get('cr_prov_ttl', 80))   # provisional 存续 | 拍
        self.part_of_prov = {}    # (cidA, cidB) → born_t（临时边，待复核转正）
        self.expired_count = 0    # 超时衰减计数（账本）
        self.phase_s = 0.0        # 当前阶段参数 s∈[0,1]（限速平滑）
        self.phase_log = []       # (t, seg_n, s, theta) 账本
        self.t = 0

    # ------------------------------------------------------------------ #
    def _phase(self):
        """两阶段参数：s 随已归档片段数线性插值（0=短素材敏感，1=原口径）。

        θ(s) = 0.5 + 0.5·s；逐拍限速 |Δs|≤0.05（平滑过渡，不跳变）。
        s 只由真实片段账本派生，无手工开关。"""
        seg_n = len(self.contract.core().replay_segments())
        s_raw = (seg_n - self.seg_n0) / float(self.w_seg)
        s_raw = max(0.0, min(1.0, s_raw))
        # 限速平滑：相邻拍 |Δs| ≤ 0.05（θ 步进 ≤0.025）
        s = max(self.phase_s - 0.05, min(self.phase_s + 0.05, s_raw))
        if abs(s - self.phase_s) > 1e-9 or seg_n != (self.phase_log[-1][1]
                                                     if self.phase_log else -1):
            self.phase_log.append((self.t, seg_n, round(s, 4),
                                   round(0.5 + 0.5 * s, 4)))
        self.phase_s = s
        return s

    # ------------------------------------------------------------------ #
    def _confirm_edge(self, key):
        """正式 part_of 边固化（双向），并清临时标记。"""
        if key[1] not in self.part_of.get(key[0], []):
            self.part_of.setdefault(key[0], []).append(key[1])
        if key[0] not in self.part_of.get(key[1], []):
            self.part_of.setdefault(key[1], []).append(key[0])
        self.part_of_prov.pop(key, None)

    # ------------------------------------------------------------------ #
    def update(self, t, open_tags):
        """每拍：类别聚合、组合证据、假设/反例、关系模板登记（显式分步）。"""
        self.t = int(t)
        cm = self.contract.concept_mgr()
        # (0) prune 类别成员里的陈旧引用：同源回并 _merge_siblings 删除概念 cid 后，
        #     categories.members 并未同步移除，导致 members 虚高——把归并后的正常概念数
        #     误读成"概念分裂"。这里只保留仍存活的概念 cid，统计口径对齐真实概念账本。
        live = set(self.contract.concepts().keys())
        for cat in self.categories.values():
            cat['members'] = [c for c in cat['members'] if c in live]
        # (1) 实例 → 类别：同属性多实例聚合（签名距离显式计算）
        for cid, oc in self.contract.concepts().items():
            attrs = oc.get('attrs', {})
            sig = (attrs.get('vision_shape'), attrs.get('vision_color'))
            if sig[0] is None and sig[1] is None:
                continue
            placed = False
            for name, cat in self.categories.items():
                d = self._attr_distance(sig, cat['sig'])
                if d <= self.category_dist:
                    if cid not in cat['members']:
                        cat['members'].append(cid)
                    placed = True
                    break
            if not placed:
                for name, cat in self.categories.items():
                    d = self._attr_distance(sig, cat['sig'])
                    if d <= self.category_dist * 2.0 and len(cat['members']) < self.category_min_instances:
                        if cid not in cat['members']:
                            cat['members'].append(cid)
                        placed = True
                        break
            if not placed:
                name = '%s_%s' % (sig[1] or 'c', sig[0] or 's')
                n = 0
                while name in self.categories:
                    n += 1
                    name = '%s_%s_%d' % (sig[1] or 'c', sig[0] or 's', n)
                self.categories[name] = {'members': [cid], 'sig': sig, 'template': None}
                open_perc = getattr(self.contract.model, 'open_perception', None)
                if open_perc is not None:
                    open_perc.register_known_signature(
                        '|'.join([str(x or '?') for x in sig]) + '|a?', name)
        # (2) 组合证据：开放标签 combination → 部件对共现强度累加（真实事件派生）
        for tg in (open_tags or []):
            if tg.get('kind') == 'combination' and 'parts' in tg:
                pa, pb = tg['parts']
                # 签名 → 概念映射（取最近已知概念）
                ca = self._concept_of_sig(pa)
                cb = self._concept_of_sig(pb)
                if ca is not None and cb is not None and ca != cb:
                    key = (min(ca, cb), max(ca, cb))
                    self.combo_evidence[key] = self.combo_evidence.get(key, 0.0) + 0.5
        # (3) 复合概念固化（两阶段）：低阈建临时边 → 复核转正 → 超时衰减。
        #     θ 随素材量插值：短素材敏感（0.5），长素材回归原阈（1.0）。
        #     禁止硬加边：临时边必须由后续真实共现复核才转正。
        s = self._phase()
        theta = 0.5 + 0.5 * s
        for key, ev in list(self.combo_evidence.items()):
            if key[1] in self.part_of.get(key[0], []):
                continue                                   # 已是正式边
            born = self.part_of_prov.get(key)
            if born is not None and self.t - born > self.prov_ttl:
                # 超时未复核：衰减证据、删临时边（防噪声边滞留）
                del self.part_of_prov[key]
                self.combo_evidence[key] = 0.0
                self.expired_count += 1
                continue
            if ev >= 1.0:
                self._confirm_edge(key)                    # 原口径直接转正
            elif ev >= theta + 0.5 and born is not None:
                self._confirm_edge(key)                    # 复核共现达阈 → 转正
            elif ev >= theta:
                if born is None:
                    self.part_of_prov[key] = self.t        # 首次过阈 → 临时边
        # (4) 假设/反例：推理结论标记（胜出=假设，落败=反例）
        concl = self.contract.last_conclusion()
        if concl is not None and concl.get('t') == self.t:
            winner = concl.get('winner')
            if winner is not None:
                self.hypotheses[winner] = {'side': 'hypothesis', 't': self.t}
            for cid in self.contract.concept_mgr().active_concepts():
                if cid != winner:
                    self.hypotheses.setdefault(cid, {'side': 'counterexample', 't': self.t})
        # (5) 关系模板登记：概念账本已有 left_of/right_of → 可迁移模板
        for cid, oc in self.contract.concepts().items():
            for rel, other in (oc.get('relations') or {}).items():
                tmpl = {'rel': rel, 'sig': (oc['attrs'].get('vision_shape'),
                                            oc['attrs'].get('vision_color'))}
                if tmpl not in self.relation_templates:
                    self.relation_templates.append(tmpl)

    # ------------------------------------------------------------------ #
    def _attr_distance(self, a, b):
        d = 0.0
        for i in range(2):
            if a[i] != b[i]:
                d += 1.0
        return d / 2.0

    def _concept_of_sig(self, sig_key):
        """签名键 → 概念（原始视觉签名标签权重匹配，显式比对）。

        冻结概念层 attrs 的形状/颜色经多次聚合后会坍缩到主导标签，故不读
        attrs；直接在 oc['sig']['vision'] 标签权重上按「颜色权重 + 0.5·形状
        权重」打分。形状经 M4 几何键度量（_shape_key_dist ≤0.15 兼容），
        颜色必须命中；纯只读绑定解析，不写标签、不做分类头。"""
        parts = sig_key.split('|')
        geo, color = parts[0], parts[1]
        best = None
        best_score = -1.0
        for cid, oc in self.contract.concepts().items():
            vis = oc.get('sig', {}).get('vision', {})
            cw = vis.get(color, 0.0)
            sw = 0.0
            for tag, w in vis.items():
                # 形状标签既可能是旧 5 类，也可能是开放桶 g..v..k..：
                # 一律走几何键距离（同类角点差 1 相容，异形直接 0.8+）
                if OpenPerception._parse_shape_key(tag) is None:
                    continue
                if OpenPerception._shape_key_dist(geo, tag) <= 0.15:
                    sw = max(sw, w)
            score = cw + 0.5 * sw
            if score > best_score:
                best_score, best = score, cid
        return best if best_score > 0.05 else None

    # ------------------------------------------------------------------ #
    def transfer_relation(self):
        """关系迁移：模板在新场景命中（≥ 最少命中）→ 写入概念账本 relations。"""
        hits = []
        cm = self.contract.concept_mgr()
        concepts = list(self.contract.concepts().values())
        for tmpl in self.relation_templates:
            shape, color = tmpl['sig']
            matches = [oc for oc in concepts
                       if oc['attrs'].get('vision_shape') == shape
                       and oc['attrs'].get('vision_color') == color]
            if len(matches) >= self.transfer_min_hits:
                for oc in matches:
                    rel = oc.get('relations', {})
                    if tmpl['rel'] not in rel:
                        rel[tmpl['rel']] = '?'          # 真实写入概念账本（下一拍读取）
                        oc['relations'] = rel
                        hits.append((tmpl['rel'], oc.get('name')))
        return hits

    def category_of(self, cid):
        for name, cat in self.categories.items():
            if cid in cat['members']:
                return name
        return None

    def summary(self):
        return {'categories': {k: len(v['members']) for k, v in self.categories.items()},
                'part_of': {k: v for k, v in self.part_of.items()},
                'n_prov': len(self.part_of_prov),
                'expired': self.expired_count,
                'phase_s': round(self.phase_s, 4),
                'combo_evidence': {('%s|%s' % k): round(v, 3)
                                   for k, v in self.combo_evidence.items()},
                'hypotheses': {k: v['side'] for k, v in self.hypotheses.items()},
                'templates': len(self.relation_templates)}
