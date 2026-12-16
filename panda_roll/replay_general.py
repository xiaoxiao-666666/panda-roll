# -*- coding: utf-8 -*-
"""
replay_general.py —— 通用重放（失败/冲突/新证据/长程片段，真实溯源）+ 弱侧主动巩固

职责：
    在冻结自主重放之上建优先队列：真实历史片段按「失败标记 / 冲突标记 /
    新证据 / 长程」打分排序（能量×关联度规律迁移），用于假设复核
    （重放片段回注推理柱）、技能重组（重放技能步骤）、目标恢复（重放
    目标线索）、巩固（基座低倍率）。
    #606 模块二（弱侧巩固）：以 reasoning_core 证据快照为能量分布源，
    长尾份额识别弱侧已建表征 → 定向隔离重激活（request_recall_replay
    合法通路）→ 既有低倍率巩固通道压实；内生信用 ic>0 才放行预算，
    不与冲突复核抢预算；不堆样本、不新造倍率、不改学习规则。
    禁止硬编码历史、禁止重放次数直接换权重。

本文件不是什么：
    - 不是回放剧本：片段全部来自基座真实归档（segments/event_buffer）；
    - 不是计数换权重：重放只改「复核证据/技能权重/目标线索/巩固」真实状态；
    - 弱侧调度只决定「谁被重放」，压实永远走既有 replay_consolidation 低倍率。

✅ 保留（E-01~E-04 全链：三条件触发、能量×关联度、L4 隔离、低倍率）
➕ 新增（E-02 加权排序 → 失败/冲突/新证据/内生信用优先级；#606 模块二
    长尾弱侧识别 + 定向巩固调度）
"""


class GeneralReplay:
    """通用重放调度：真实片段优先队列 + 复核/重组/恢复/巩固/弱侧巩固。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.w_fail = float(p.get('gr_w_fail', 1.0))        # 失败标记权重 | 1.0
        self.w_conflict = float(p.get('gr_w_conflict', 0.8))  # 冲突标记权重 | 0.8
        self.w_new = float(p.get('gr_w_new', 0.6))          # 新证据权重 | 0.6
        self.w_long = float(p.get('gr_w_long', 0.4))        # 长程权重 | 0.4
        self.w_internal = float(p.get('gr_w_internal', 0.5))  # 内生信用提级 | 0.5
        self.cooldown = int(p.get('gr_cooldown', 15))       # 通用重放冷却 | 步 | 15
        # ---- 弱侧巩固（#606 模块二） ----
        self.weak_scan_period = int(p.get('gr_weak_scan', 40))    # 扫描周期 | 拍
        self.weak_cooldown = int(p.get('gr_weak_cooldown', 30))   # 弱侧重放冷却 | 步
        self.weak_share = float(p.get('gr_weak_share', 0.25))     # 长尾份额线 | 0.25
        self.weak_budget = float(p.get('gr_weak_budget', 0.2))    # 内部预算门 | 0.2
        self.weak_min_energy = float(p.get('gr_weak_min_energy', 0.5))  # 最低证据 | 0.5
        # ---- 本地闸门式 WTA 竞争裕量（#612，外围调度增益，不写权重/不直连判别通路）----
        self.weak_evidence_floor = float(p.get('gr_weak_ev_floor', 0.15))  # 单候选累积证据下限 | 0.15
        self.weak_margin = float(p.get('gr_weak_margin', 0.12))   # WTA 第一−第二裕量阈 | 0.12
        self.weak_lateral = float(p.get('gr_weak_lateral', 0.15))  # 侧向抑制系数 | 0.15
        self.balance_neg_band = float(p.get('gr_balance_neg', -0.05))  # 全局平衡负带 | -0.05
        # ---- 件 C：有限弱探测 + 同源核对收口（防无休止探测占 WM / 误分裂） ----
        # 探测是自主生长起点，但必须有界：探次上限 / 后继共现收够即停，
        # 交同源核对回路判「同源分化回并」还是「全新独立」。纯调度账本，
        # 不写权重、不作标签直连判别通路；回并压实走既有资格迹/门控通道。
        self.probe_max = int(p.get('gr_probe_max', 5))        # 单候选探次上限 | 5
        self.co_need = int(p.get('gr_co_need', 3))           # 收口所需后继共现次数 | 3
        self.probe_state = {}   # cid → {probe, co, verdict, locked}
        self.probe_verdicts = []  # 收口账本 {t, cid, verdict, co, probe}
        # ---- 两阶段触发调度（#606 模块五） ----
        self.seg_n0 = int(p.get('gr_seg_n0', 4))            # 阶段Ⅰ基准片段数 | 4
        self.w_seg = int(p.get('gr_w_seg', 10))             # 过渡带片段数宽 | 10
        self.short_cooldown = int(p.get('gr_short_cooldown', 20))  # 短窗重放冷却 | 步
        self.short_discount = float(p.get('gr_short_discount', 0.7))  # 短窗折价
        self.phase_s = 0.0       # 阶段参数 s∈[0,1]（限速平滑，与 concept_relation 同口径）
        self.last_short_replay = -10 ** 9
        self.queue = []          # 待重放片段（真实片段引用 + 优先级）
        self.last_general_replay = -10 ** 9
        self.last_weak_replay = -10 ** 9
        self.last_weak_scan = -10 ** 9
        self.uses = []           # 用途记录（复核/重组/恢复/巩固/弱侧巩固）
        self.weak_side_log = []  # 弱侧识别账本 {t, cid, share, spread}
        self.energy_spread = 1.0  # 活跃概念能量份额极差（平衡观测）
        self.t = 0

    # ------------------------------------------------------------------ #
    def _phase(self):
        """两阶段参数（与 concept_relation 同口径）：s 随已归档片段数插值。

        E(s)=3.0+2.0·s（短窗能量门槛 → 原 5.0）；A(s)=10+32·s（片段最低
        年龄 → 原 42）。逐拍限速 |Δs|≤0.05，平滑过渡不跳变。"""
        seg_n = len(self.contract.core().replay_segments())
        s_raw = max(0.0, min(1.0, (seg_n - self.seg_n0) / float(self.w_seg)))
        s = max(self.phase_s - 0.05, min(self.phase_s + 0.05, s_raw))
        self.phase_s = s
        return s

    def _short_window_segs(self, s):
        """阶段Ⅰ局部短时重放源：从基座 event_buffer 取近窗高能局部段。

        门槛 E(s)/A(s) 随 s 插值（s=1 时与原长片段口径一致，源自动关闭——
        长素材长步数回归原阈值）。段标记 _short=True：优先级打 0.7 折价、
        用途限巩固（不参与复核/重组，防短窗噪声污染假设修订语义）。"""
        if s >= 1.0:
            return []
        e_gate = 3.0 + 2.0 * s
        a_gate = 10.0 + 32.0 * s
        out = []
        for e in self.contract.core().event_buffer():
            age = self.t - int(e.get('t0', self.t))
            if age < a_gate or float(e.get('energy', 0.0)) < e_gate:
                continue
            out.append({'event_id': 'sw%d' % e.get('event_id', 0),
                        't0': int(e.get('t0', self.t)),
                        'source_t': int(e.get('t0', self.t)),
                        'energy': float(e.get('energy', 1.0)),
                        'relevance': 0.0,
                        'pattern': dict(e.get('pattern', {})),
                        '_short': True})
        return out

    # ------------------------------------------------------------------ #
    def _priority(self, seg, fail_flags, conflict_flags, new_flags):
        """片段优先级：能量×关联度 + 失败/冲突/新证据/长程/内生信用加权。"""
        energy = float(seg.get('energy', 1.0))
        rel = float(seg.get('relevance', 0.0))
        base = 0.6 * energy / 12.0 + 0.4 * rel
        age = self.t - int(seg.get('source_t', self.t))
        score = base
        if seg.get('event_id') in fail_flags:
            score += self.w_fail
        if seg.get('event_id') in conflict_flags:
            score += self.w_conflict
        if seg.get('event_id') in new_flags:
            score += self.w_new
        if age > 80:
            score += self.w_long
        # 内生信用（#606 模块三 a 通道）：负性 ic 提级复核（同型同通道加权）
        ic = float(getattr(self.contract.model, 'internal_credit', 0.0) or 0.0)
        score += self.w_internal * max(0.0, -ic)
        if seg.get('_short'):
            score *= self.short_discount     # 短窗折价：长片段优先
        return score

    # ------------------------------------------------------------------ #
    def _weak_pool(self):
        """弱侧候选池（只读）：有 cluster、当前不活跃、快照累积证据过线的概念。

        本地闸门式 WTA 打分（#612）：累积证据 acc 经侧向抑制得到竞争分，
        返回 [(cid, acc, score)] 按 score 降序；账本记录份额与能量极差。
        证据源 = reasoning_core 慢遗忘权威快照，不写权重、不直连判别通路。
        """
        rc = getattr(self.contract.model, 'reasoning_core', None)
        snaps = getattr(rc, '_snapshots', {}) if rc is not None else {}
        concepts = self.contract.concepts()
        active = set(self.contract.concept_mgr().active_concepts())
        ev_k = float(getattr(self.contract.concept_mgr(), 'evidence_k', 12.0))
        acc = {}
        for cid, oc in concepts.items():
            if not oc.get('cluster_ids') or cid in active:
                continue
            if self.probe_state.get(cid, {}).get('locked', False):
                continue  # 已收口候选不再占弱侧预算 / WM
            e = sum(float(v) for v in snaps.get(cid, {}).values())
            if e > self.weak_min_energy:
                acc[cid] = e / (ev_k + e)          # 饱和映射到 [0,1)
        if len(acc) < 2:
            return []
        mean = sum(acc.values()) / len(acc)
        scored = [(c, acc[c],
                   acc[c] - self.weak_lateral * (mean - acc[c])) for c in acc]
        scored.sort(key=lambda x: -x[2])
        total = sum(acc.values()) + 1e-9
        shares = {c: acc[c] / total for c in acc}
        self.energy_spread = round(max(acc.values()) - min(acc.values()), 4)
        self.weak_side_log.append({'t': self.t, 'cid': scored[0][0],
                                   'share': round(shares[scored[0][0]], 4),
                                   'spread': self.energy_spread})
        return scored

    # ------------------------------------------------------------------ #
    # 件 C：后继共现计数 + 同源核对分流（只读调度，不写权重）
    # ------------------------------------------------------------------ #
    def _probe_cooccur(self, cid):
        """该候选后继通路近窗是否有真实发放（后继共现计数依据）。

        后继神经元 = 概念成员沿 out_conns 一层可达的 L2/L5 通路；活性来自
        基座 neuron_activity 真实脉冲窗。无拓扑/后继回落 0。"""
        oc = self.contract.concepts().get(cid)
        if oc is None:
            return 0.0
        cm = self.contract.concept_mgr()
        succ = cm._successor_set(oc['cluster_ids'])
        if not succ:
            return 0.0
        return float(self.contract.core().neuron_activity(list(succ), 6))

    def _homology_check(self, cid):
        """停止探测后交同源核对回路：后继通路重叠 + 资格迹持续度判分化/全新。

        与某已知概念通路匹配达阈 → 同源分化：交既有回并通道（concept 侧
        _merge_siblings 按周期扫回同一锚点，只改账本归属，成员脉冲不动）；
        未达阈 → 全新概念：锁定独立表征，停止再探测，不再占 WM。
        核对不读外部标签、不用统计嵌入距离、不写权重、不直连判别通路。
        返回 'same_differentiation' / 'novel'。"""
        cm = self.contract.concept_mgr()
        oc = self.contract.concepts().get(cid)
        if oc is None:
            return 'novel'
        thr = float(getattr(cm, 'known_succ_ov', 0.35))
        best_score = thr
        best = None
        for ocid, other in self.contract.concepts().items():
            if ocid == cid:
                continue
            score = cm._pathway_match(oc['cluster_ids'], other, ocid)
            if score > best_score:
                best_score, best = score, ocid
        return 'same_differentiation' if best is not None else 'novel'

    # ------------------------------------------------------------------ #
    def _weak_consolidation(self):
        """弱侧定向巩固：预算门 + 平衡门 + WTA 裕量 + 冷却 → 隔离重激活（合法通路）。

        #612 对齐本地闸门设计：废弃旧 `ic>0` 单一有号硬门；改为四类内部事件
        分通道合成全局平衡度（负通道=抑制、新奇=弱增益），再在弱侧候选池上做
        WTA 竞争，以「累积证据下限 + 第一−第二裕量」作为放行判据。ic 仍只作
        外围调度增益（重放优先级），不写权重、不当标签直连判别通路。
        """
        if self.t - self.last_weak_scan < self.weak_scan_period:
            return
        self.last_weak_scan = self.t
        # 预算门：内部预算充足且无冲突复核挂起（不与复核抢重放预算）
        ext = self.contract.model.__dict__.get('ext_int_budget', None)
        budget_internal = ext.get('internal', 0.0) if isinstance(ext, dict) else 0.5
        if budget_internal < self.weak_budget:
            return
        if self.contract.concept_mgr().conflict_concepts():
            return
        # 四类内部事件分通道读取（本地闸门 D1：分通道，不混单一有号标量）
        ic_obj = getattr(self.contract.model, 'internal_credit_obj', None)
        if ic_obj is not None and hasattr(ic_obj, '_components'):
            pred, conf, novel, gap = ic_obj._components(self.t)
        else:
            pred = conf = novel = gap = 0.0
        w_pred = float(getattr(ic_obj, 'w_pred', 0.35))
        w_conf = float(getattr(ic_obj, 'w_conf', 0.30))
        w_novel = float(getattr(ic_obj, 'w_novel', 0.20))
        w_gap = float(getattr(ic_obj, 'w_gap', 0.15))
        neg = w_pred * pred + w_conf * conf + w_gap * gap
        pos = w_novel * novel
        balance = pos - neg
        # 平衡门：强负不平衡期（冲突/预测不符/缺口主导）不放弱侧预算；
        # 替代旧 `if ic <= 0.0: return`，中性/弱平衡期可凭累积证据竞争放行。
        if balance < self.balance_neg_band:
            return
        pool = self._weak_pool()
        if len(pool) < 2:
            return
        top1, top2 = pool[0], pool[1]
        margin = top1[2] - top2[2]
        # WTA 裕量门：首候选累积证据过下限，且与次候选拉开竞争裕量才放行
        if top1[1] < self.weak_evidence_floor or margin < self.weak_margin:
            return
        cid = top1[0]
        st = self.probe_state.setdefault(cid, {'probe': 0, 'co': 0,
                                               'verdict': None, 'locked': False})
        # 后继共现累计：探测后该候选后继通路再次出现真实发放 → co+1
        if self._probe_cooccur(cid) > 0.0:
            st['co'] += 1
        # 收口判据：探次达上限，或后继共现收够 → 停止探测，交同源核对回路
        # （件 C）。核对分流后锁定，不再反复探测占 WM。
        if st['verdict'] is None and (st['probe'] >= self.probe_max
                                      or st['co'] >= self.co_need):
            st['verdict'] = self._homology_check(cid)
            st['locked'] = True
            self.probe_verdicts.append({'t': self.t, 'cid': cid,
                                        'verdict': st['verdict'], 'co': st['co'],
                                        'probe': st['probe']})
            self.uses.append({'t': self.t, 'use': 'probe_verdict', 'cid': cid,
                              'verdict': st['verdict'], 'co': st['co']})
            return
        if self.t - self.last_weak_replay < self.weak_cooldown:
            return
        # 未收口：有限探测一次（隔离重激活合法通路，压实走既有低倍率通道）
        st['probe'] += 1
        self.contract.replay_sys().request_recall_replay(cid)
        self.last_weak_replay = self.t
        self.uses.append({'t': self.t, 'use': 'weak_consolidate', 'cid': cid,
                          'margin': round(margin, 4)})

    # ------------------------------------------------------------------ #
    def update(self, t, credit, meta_states):
        """每拍：弱侧扫描 → 建队（真实片段打分）→ 触发（冷却）→ 用途执行。"""
        self.t = int(t)
        # (0) 弱侧主动巩固（独立于长片段队列，走隔离重激活合法通路）
        self._weak_consolidation()
        eng = self.contract.replay_sys()
        base_segs = self.contract.core().replay_segments()
        # 两阶段：阶段Ⅰ引入局部短窗重放源（s=1 自动关闭，回归原口径）
        s = self._phase()
        seg_pool = list(base_segs) + self._short_window_segs(s) if base_segs \
            else self._short_window_segs(s)
        if not seg_pool:
            return []
        fail_flags = {seg.get('event_id') for seg in base_segs
                      if credit == -1 and seg.get('t0', 0) >= self.t - 60}
        conflict_flags = {seg.get('event_id') for seg in base_segs
                          if self.contract.concept_mgr().conflict_concepts()}
        new_flags = {seg.get('event_id') for seg in base_segs
                     if meta_states.get('abstain', False)}
        # (1) 打分排序（真实片段，无硬编码历史）
        self.queue = sorted(seg_pool,
                            key=lambda sg: -self._priority(sg, fail_flags,
                                                           conflict_flags, new_flags))
        # (1.5) 短窗段自身冷却：冷却中让位给非短窗段
        if self.queue and self.queue[0].get('_short') \
                and self.t - self.last_short_replay < self.short_cooldown:
            self.queue = [sg for sg in self.queue if not sg.get('_short')]
        if not self.queue:
            return []
        # (2) 触发：冷却 + 队列非空
        if self.t - self.last_general_replay < self.cooldown:
            return []
        seg = self.queue[0]
        self.last_general_replay = self.t
        if seg.get('_short'):
            self.last_short_replay = self.t
        # (3) 用途执行：按当前需求选择（失败→复核，冲突→复核，abstain→恢复；
        #     短窗段一律限巩固用途，不参与复核/重组语义）
        if seg.get('_short'):
            pattern = set(seg.get('pattern', {}).keys())
            for cid, oc in self.contract.concepts().items():
                if pattern & oc['cluster_ids']:
                    eng.request_recall_replay(cid)
                    break
            self.uses.append({'t': self.t, 'use': 'consolidate',
                              'seg': seg.get('event_id')})
        elif credit == -1:
            self.contract.model.revision_events = [{
                't': self.t, 'modality': 'text', 'channel': 0, 'intensity': 1.0,
                'source_id': 'gr_recheck_%d' % seg.get('event_id', 0),
                'tags': ['revision']}]
            self.uses.append({'t': self.t, 'use': 'recheck', 'seg': seg.get('event_id')})
        elif self.contract.concept_mgr().conflict_concepts():
            self.contract.model.revision_events = [{
                't': self.t, 'modality': 'text', 'channel': 0, 'intensity': 1.0,
                'source_id': 'gr_recheck_%d' % seg.get('event_id', 0),
                'tags': ['revision']}]
            self.uses.append({'t': self.t, 'use': 'recheck', 'seg': seg.get('event_id')})
        elif meta_states.get('abstain', False):
            for cid in self.contract.concept_mgr().active_concepts():
                eng.request_recall_replay(cid)
            self.uses.append({'t': self.t, 'use': 'goal_recovery',
                              'seg': seg.get('event_id')})
        else:
            # 长程巩固：基座隔离重激活（取与片段模式重叠的已知概念，无则不动作）
            pattern = set(seg.get('pattern', {}).keys())
            for cid, oc in self.contract.concepts().items():
                if pattern & oc['cluster_ids']:
                    eng.request_recall_replay(cid)
                    break
            self.uses.append({'t': self.t, 'use': 'consolidate',
                              'seg': seg.get('event_id')})
        return self.uses[-1:]

    def summary(self):
        same = sum(1 for v in self.probe_verdicts
                   if v['verdict'] == 'same_differentiation')
        novel = sum(1 for v in self.probe_verdicts if v['verdict'] == 'novel')
        return {'queue_len': len(self.queue), 'uses': self.uses[-4:],
                'weak_replays': sum(1 for u in self.uses
                                    if u.get('use') == 'weak_consolidate'),
                'short_replays': sum(1 for u in self.uses
                                     if str(u.get('seg', '')).startswith('sw')),
                'energy_spread': self.energy_spread,
                'weak_log_len': len(self.weak_side_log),
                'probe_locked': len(self.probe_verdicts),
                'probe_same': same, 'probe_novel': novel}
