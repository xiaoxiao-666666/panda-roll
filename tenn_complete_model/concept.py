# -*- coding: utf-8 -*-
"""
concept.py —— 对象与概念形成（跨模态绑定，账本由真实脉冲共现驱动）

职责：
    在冻结基座之上把跨模态感知事件绑定为对象/概念：读取基座 L1 集群的
    真实发放史与感知事件近窗，按「脉冲共现」累积模态签名；概念身份沿用
    基座脉冲群体编码身份码（repr.bindings）；区分当前刺激 / 已知对象 /
    新概念 / 冲突证据；提取属性与关系；概念可被工作记忆随时调用（返回
    集群与实时活性，不是返回死向量）。

本文件不是什么：
    - 不是统计拟合中心：签名/属性账本只做索引与组织（与基座 repr.bindings
      同性质），概念的动力学主体仍在基座 L1 神经元与集群中；
    - 不是特征向量仓库：不保存原始特征向量，只保存「标签 → 共现强度」的
      派生账本，且共现强度由真实脉冲与事件时间对齐计算。

✅ 保留（台账 G-01：脉冲群体编码身份绑定优于连续向量相似度 +26%；
    B310_BINDING：绑定需唯一性校验 —— 概念身份直接复用基座身份码）
✅ 保留（台账 G-03：跨时间匹配三档决策 —— 概念状态沿用 保留/弱保留/更新）
➕ 新增（推导依据：E-02「事件能量×关联度」的有益规律 → 概念签名用
    脉冲-事件共现强度累积，不用频次直接改核心权重）
"""

from collections import deque
import os as _os

import numpy as np


def _dbg(*a):
    if _os.environ.get('TENN_DBG_ID'):
        print('[ID]', *a, flush=True)


def _djb2(s):
    """确定性字符串哈希（跨进程稳定）。"""
    h = 5381
    for ch in str(s):
        h = ((h * 33) + ord(ch)) & 0x7FFFFFFF
    return h


class ConceptFormation:
    """跨模态对象/概念形成：真实共现 → 签名 → 身份 → 状态 → 属性/关系。"""

    def __init__(self, base_core, params=None):
        self.core = base_core
        p = {} if params is None else params
        self.form_period = int(p.get('concept_period', 5))      # 概念形成周期 | 步 | 5
        # 形成相位偏移（工程化 #706）：概念形成是单拍最贵的周期任务（large 上 +30ms）。
        # 默认落在 t ≡ 2 (mod 5)，与核心稳态缩放(t≡0 mod 20)/修剪(t≡16)/匹配(t≡4 mod 5)
        # 全部错开，避免尾延迟叠加尖峰；周期本身不变。
        self.form_phase = int(p.get('concept_phase', 3))
        self.lag = int(p.get('concept_lag', 1))                 # 共现时间对齐容差 | 步 | 1
        self.sig_decay = float(p.get('sig_decay', 0.995))       # 签名衰减 | 每步 | 0.995
        self.sig_age_decay = float(p.get('sig_age_decay', 0.7))  # 共现时效衰减 | 每步 | 0.7
        self.conflict_thresh = float(p.get('conflict_thresh', 0.45))  # 签名冲突距离阈 | 0.45
        self.active_window = int(p.get('concept_active_window', 6))    # 当前刺激判定窗 | 步 | 6
        self.merge_overlap = float(p.get('concept_merge', 0.5))  # 集群合并重叠率 | 0.5
        self.new_sig_min = float(p.get('new_sig_min', 0.02))    # 新概念签名下限 | 0.02
        self.raw_new_min = float(p.get('raw_new_min', 0.1))    # 新锚点原始证据下限 | 强度 | 0.1
        self.attr_share_min = float(p.get('cr_attr_share', 0.4))  # 身份属性占比下限 | 占比 | 0.4
        self.relation_dist = int(p.get('relation_dist', 6))      # 空间关系判定距离 | 通道 | 6
        self.raw_decay = float(p.get('raw_decay', 0.9))         # 原始证据持久衰减 | 每周期 | 0.9
        # 文本标签归属裁决（默认关）：同一词只保留在原始证据最高的那个概念上。
        # 实测有害——把词从"证据不足但正确"的概念上剔掉，反而让错概念独占该词
        # （192 词：词命中 91% → 85%）。保留开关作为对照，不当默认路径。
        self.text_arbitrate = bool(p.get('cr_text_arbitrate', False))
        # 词-对象时序对齐闸（默认开）：词只跟着它当拍看到的那张脸走。
        # 判据是同拍共现事实（词的 anchor 里必须含本簇主导视觉身份标签），
        # 不含统计相似度；只动事件账本 raw/sig，不写权重。实测 192 词规模
        # "看词说形状" 91% → 97%，概念/复现/串扰全部不降。
        self.text_align = bool(p.get('cr_text_align', True))
        # 名字不是视觉身份：早期错名不能永久锁死。只有通过同拍视觉对齐的词，
        # 才能进入“异名纠正”通道；未对齐异名仍按旧保护规则拒绝。
        self.text_corrective = bool(p.get('cr_text_corrective', True))
        self.text_arbitrate_dropped = 0    # 累计剔除条数（可观测）
        self.evidence_k = float(p.get('evidence_k', 10.0))      # 证据饱和常数 | 10.0
        self.pitch_weight = float(p.get('pitch_weight', 5.0))   # 音高标签加权 | 5.0
        # 音色标签加权：音色是声源身份的第二维，但不能压过音高（音高仍是主锚）。
        self.timbre_weight = float(p.get('timbre_weight', 1.5))  # 音色标签加权 | 1.5
        # 实例槽保留时长：概念下记录的“第几个实例”多久没出现就回收。
        self.instance_keep = int(p.get('instance_keep', 20))     # 实例槽过期 | 拍 | 20
        # ---- 概念分化（非分裂）参数：同源回并收碎裂锚点 + 一致性收紧挡混绑 ----
        # 合规口径：回并/合并判据全部来自真实脉冲时序身份码与签名共现派生，
        # 不读外部标签、不用误差/梯度；只改概念账本归属，不写突触权重。
        self.merge_consistency_dist = float(p.get('cr_merge_consistency', 0.25))  # 模态主导互斥距离阈 | 0.25
        self.sibling_merge_period = int(p.get('cr_sibling_period', 2))   # 同源回并扫描周期(形成周期数) | 2
        self.sibling_cooldown = int(p.get('cr_sibling_cooldown', 6))     # 回并冷却周期数(防反复拆并) | 6
        # ---- 件 A：后继通路重叠 + 持续资格迹判新奇（脉冲事件派生，不用统计相似度） ----
        self.succ_layers = tuple(p.get('cr_succ_layers', (2, 5)))  # 后继归集层 | L2判别/L5
        self.w_succ = float(p.get('cr_w_succ', 0.65))      # 后继通路覆盖率权重 | 0.65
        self.w_trace = float(p.get('cr_w_trace', 0.35))    # 资格迹持续度权重 | 0.35
        self.known_succ_ov = float(p.get('cr_known_succ_ov', 0.35))  # 判已知通路的后继覆盖阈（基线） | 0.35
        # ---- 件 B：新奇阈值动态自调（随后继覆盖/迹分布 EMA，不写死常数） ----
        # 依据是真实脉冲后继覆盖与资格迹（合规事件派生），不用统计嵌入距离；
        # 只调外围调度门槛，不写权重、不直连判别通路、不反灌硬连接结构。
        self.novel_ema = float(p.get('cr_novel_ema', 0.2))   # 阈值自适应 EMA 速率 | 0.2
        self.thr_lo = float(p.get('cr_thr_lo', 0.25))       # 自适应阈下限 | 0.25
        self.thr_hi = float(p.get('cr_thr_hi', 0.45))       # 自适应阈上限 | 0.45
        self.adapt_thr = self.known_succ_ov                 # 当前生效阈值（EMA 跟随）
        self.fam_cov = 0.0                                  # 群体后继覆盖基线（观测留档）
        self.fam_trace = 0.0                                # 群体迹持续基线（观测留档）
        # ---- 时序/因果后继账本（事件先后共现驱动，脉冲时序派生，非统计向量距离） ----
        # 前件概念近窗内发放 → 后件随后发放，共现强度抬升 succ 边；边逐拍衰减、反复
        # 先后共现才固化。挂在概念层，是“后继事件共现自生长耦合”，不写深层突触硬连接。
        self.succ_trace_decay = float(p.get('succ_trace_decay', 0.90))  # 前件迹每拍衰减 | 0.90
        self.succ_edge_decay = float(p.get('succ_edge_decay', 0.999))   # 后继边每拍衰减 | 0.999
        self.succ_trace_min = float(p.get('succ_trace_min', 0.10))       # 迹超阈才配对 | 0.10
        self.succ_grow = float(p.get('succ_grow', 0.35))                 # 边单次抬升量 | 0.35
        self.succ_edge_min = float(p.get('succ_edge_min', 0.05))         # 低于此清边防膨胀 | 0.05
        self.succ = {}        # cid → {next_cid: 先后共现强度}
        self._succ_trace = {}  # cid → 前件迹强度（短期资格迹，仅用于时序配对）
        self.concepts = {}        # cid → 概念账本
        self._active_t = -1       # active_concepts 缓存所属拍（-1 = 无缓存）
        self._active_cache = None
        self.next_cid = 0
        self.step_events = []
        self.t = 0
        # 概念-集群连接迹账本引用（FullPlasticity）。真实装配后由 model 注入；
        # 注入缺失时回落 core.plasticity（离线替身口径）。只读账本引用对齐，不写权重。
        self._fp = None
        # ---- 计算缓存（纯效率，不改任何数值）：后继集合按连接版本缓存 ----
        # _successor_set 原先在每个突触内层循环里重复调用 _succ_layer_ids（全层扫描），
        # 且同一成员集被 _pathway_match/_concept_familiarity/silent_leak 反复重算，
        # 是 profile 中 57% 的热点。拓扑层成员运行期静态，连接版本=len(registry)
        # 变化即失效重建；缓存只避免重复计算，结果与原实现逐元素一致。
        self._succ_cache = {}
        self._succ_cache_ver = -1
        self._succ_node_cache = {}
        self.successor_node_index = bool(p.get('cr_successor_node_index', True))
        self.successor_node_computes = 0
        self._sl_ids = None
        self._tr_cache = {}          # 迹持续度同拍缓存（cid → 值）
        self._tr_cache_t = -1
        # cid→concept_links 键倒排：每拍/每次结构变更只建一次；各 cid 的迹值
        # 仍在它自己的首次调用时从 rec 现取，保持旧路径的同拍时序语义。
        self.trace_link_index = bool(p.get('cr_trace_link_index', True))
        self._tr_key_cache = {}
        self._tr_key_cache_t = -1
        self._tr_key_cache_rev = -1
        self.trace_index_builds = 0
        self.trace_key_reads = 0
        # 概念维护候选索引（纯工程）：冲突只检查同身份码，空间关系只检查近通道。
        # 原判定公式、候选相对顺序和状态写入均保持不变；关闭开关可逐拍回放旧路径。
        self.maintenance_index = bool(p.get('cr_maintenance_index', True))
        self.last_conflict_candidates = 0
        self.last_relation_candidates = 0

    def bind_plasticity(self, fp):
        """注入概念连接迹账本（FullPlasticity）；迹持续度从该账本读取。"""
        self._fp = fp

    # ------------------------------------------------------------------ #
    def _signature_of(self, cluster_members):
        """集群签名：近窗内成员发放与事件标签的共现（返回 归一化签名 + 原始强度 + 词的时间锚）。

        第三个返回值 `anchor`：词标签 → 它出现那一拍里的视觉身份标签集合。
        这是"词跟谁一起出现"的时序证据（资格迹对齐的账本），用来防止大规模语料下
        词被绑到邻对象的概念上——不是统计相似度，就是同拍共现的事实记录。
        """
        sig = {}
        raw = {}
        anchor = {}
        l1_win = list(self.core.repr.l1_window)
        evs = self.step_events if self.step_events else []
        ev_by_step = {}
        for e in evs:
            ev_by_step.setdefault(e['t'], []).append(e)
        n_steps = len(l1_win)
        for k in range(max(0, n_steps - self.form_period * 4), n_steps):
            fired = l1_win[k]
            if not (fired & cluster_members):
                continue
            for lag in range(-self.lag, self.lag + 1):
                step_t = self.t - (n_steps - 1 - k) + lag
                step_evs = ev_by_step.get(step_t, [])
                age = max(0, self.t - step_t)
                # 时效权重：跨段残留事件（上一组课程/上一次暴露）不得进入本次签名。
                # 回看窗 4 个形成周期会横跨相邻课程段，无时效加权时会把前一段的
                # 形状/颜色标签混进本段概念（实测：circle_2 段被写成 square_2 新锚）。
                w_age = self.sig_age_decay ** age
                for e in step_evs:
                    mod = e['modality']
                    d = sig.setdefault(mod, {})
                    rd = raw.setdefault(mod, {})
                    for tag in e['tags']:
                        w = self.pitch_weight if self._is_pitch_tag(tag) else 1.0
                        if tag.startswith('timbre_'):
                            w = self.timbre_weight
                        w *= e['intensity'] * w_age
                        d[tag] = d.get(tag, 0.0) + w
                        rd[tag] = rd.get(tag, 0.0) + w
                    if mod == 'text':
                        # 记录每个词出现那一拍同场的视觉身份标签（同拍共现事实）
                        vt = anchor.setdefault(tuple(e['tags']), set())
                        for e2 in step_evs:
                            if e2['modality'] == 'vision':
                                vt |= set(e2['tags'])
        # 归一化签名（属性主导提取用）；raw 保持原始强度（证据用）
        for mod in sig:
            total = sum(sig[mod].values()) + 1e-9
            for tag in list(sig[mod].keys()):
                sig[mod][tag] /= total
        plain = {}
        for tags, vs in anchor.items():
            for tg in tags:
                plain.setdefault(tg, set()).update(vs)
        return sig, raw, plain

    # ------------------------------------------------------------------ #
    def _sig_distance(self, a, b):
        """两个签名的归一化 L1 距离（共享标签上的差异）。"""
        keys = set()
        for mod in set(list(a.keys()) + list(b.keys())):
            keys |= set(a.get(mod, {}).keys()) | set(b.get(mod, {}).keys())
        if not keys:
            return 0.0
        diff = 0.0
        cnt = 0
        for mod in ('vision', 'audio', 'text'):
            for k in keys:
                va = a.get(mod, {}).get(k, 0.0)
                vb = b.get(mod, {}).get(k, 0.0)
                diff += abs(va - vb)
                cnt += 1
        return diff / max(1, cnt)

    # ------------------------------------------------------------------ #
    # 件 A：后继通路重叠 + 持续资格迹（脉冲事件派生，不做统计嵌入相似度）
    # ------------------------------------------------------------------ #
    def _successor_set(self, members):
        """成员集群沿 out_conns 一层可达的后继神经元集（L2 判别层 / L5）。

        后继通路是脉冲发放真实流经的连接账本；不读外部标签、不算特征向量距离。
        core/拓扑缺失（离线替身）时返回空集，判据回落为 0。"""
        topo = getattr(self.core, 'topo', None)
        if topo is None or not members:
            return set()
        # 连接版本缓存：同一拓扑版本内，同一成员集的后继集只算一次（结果一致）。
        # 版本取拓扑的连接变更纪元（生长/修剪才自增），比"按突触条数"更准，
        # 也比逐拍失效更省——周期任务之间有 10~20 拍的缓存命中窗口。
        version = getattr(topo, 'conn_epoch', None)
        if version is None:
            version = len(getattr(topo, 'registry', []) or [])
        if version != self._succ_cache_ver:
            self._succ_cache.clear()
            self._succ_node_cache.clear()
            self._succ_cache_ver = version
        key = frozenset(int(n) for n in members)
        hit = self._succ_cache.get(key)
        if hit is not None:
            # 调用方只做交集/长度读取，不修改结果；直接返回只读缓存，
            # 避免每次命中都复制一个集合。数值与集合内容完全一致。
            return hit
        native_successors = getattr(topo, 'successor_set', None)
        if callable(native_successors):
            succ = frozenset(native_successors(key, self.succ_layers))
            self._succ_cache[key] = succ
            return succ
        succ_layer_ids = self._succ_layer_ids(topo)   # 提出内层循环，只算一次
        succ = set()
        # 满载热点（#713 工程化）：这里原来是逐突触两次 getattr('to_layer'/'post')。
        # 2048 宽 48 对象课程里单次剖析 1300 万次 getattr、占单拍最大单项开销。
        # 语义等价改写：后继层归属可以直接用 post ∈ succ_layer_ids 判定（succ_layer_ids
        # 就是 succ_layers 各层成员并集），to_layer 只在 post 未命中时作兜底，
        # 因此绝大多数突触只走一次集合成员判断。
        add = succ.add
        if self.successor_node_index:
            # 不同整簇经常共享大量成员。单 nid 后继在同一拓扑版本内固定，
            # 先缓存单点，再按原成员顺序求并；整簇结果与原逐边扫描完全一致。
            node_cache = self._succ_node_cache
            out_conns = topo.out_conns
            for nid in members:
                nid = int(nid)
                one = node_cache.get(nid)
                if one is None:
                    part = set()
                    padd = part.add
                    for s in out_conns[nid]:
                        p = s.post
                        if p is None:
                            continue
                        p = int(p)
                        if p in succ_layer_ids:
                            padd(p)
                        elif getattr(s, 'to_layer', None) in self.succ_layers:
                            padd(p)
                    one = frozenset(part)
                    node_cache[nid] = one
                    self.successor_node_computes += 1
                succ.update(one)
        else:
            for nid in members:
                for s in topo.out_conns[int(nid)]:
                    p = s.post
                    if p is None:
                        continue
                    p = int(p)
                    if p in succ_layer_ids:
                        add(p)
                    elif getattr(s, 'to_layer', None) in self.succ_layers:
                        add(p)
        self._succ_cache[key] = frozenset(succ)
        return self._succ_cache[key]

    def _succ_layer_ids(self, topo):
        # 层成员运行期静态（连接增删不改变层归属），缓存一次即可。
        if self._sl_ids is None:
            ids = set()
            for lay in self.succ_layers:
                ids |= set(topo.layer_ids(lay))
            self._sl_ids = ids
        return self._sl_ids

    def _successor_coverage(self, new_members, known_members):
        """新集群后继被已知概念后继覆盖的比例（后继通路重叠度 0~1）。

        覆盖高 → 新输入落在已知通路上（熟悉）；覆盖低 → 后继通路未接上（候选新奇）。"""
        sn = self._successor_set(new_members)
        sk = self._successor_set(known_members)
        if not sn or not sk:
            return 0.0
        return len(sn & sk) / float(len(sn))

    def _trace_persistence(self, cid):
        """资格迹持续度 0~1：该概念名下概念-集群连接的迹均值归一。

        迹被反复抬升、衰减慢 → 持续度高（已巩固熟悉）；迹低/快速衰减 → 未建立。
        迹来自真实发放登记（note_active）与指数衰减（eligibility_step），不写权重。"""
        # 迹账本优先取注入的 FullPlasticity（真实模型概念连接迹挂在此）；
        # 未注入时回落 core.plasticity（离线替身口径）。
        fp = self._fp if self._fp is not None else getattr(self.core, 'plasticity', None)
        links = getattr(fp, 'concept_links', {}) if fp is not None else {}
        trace_max = float(getattr(fp, 'trace_max', 2.0)) if fp is not None else 2.0
        # 工程化（#709）：同一拍内同一 cid 只扫一遍链接表。原实现对每个
        # (新簇 × 每个概念) 都全表扫 concept_links，L1 加宽后链接数上千、
        # 单拍调用上千次，实测 2048 宽度下单拍 275ms 里 25% 耗在这条列表推导。
        # 结果按 (t, cid) 缓存，跨拍立即失效（迹每拍都在衰减，不能跨拍复用）。
        if getattr(self, '_tr_cache_t', None) != self.t:
            self._tr_cache = {}
            self._tr_cache_t = self.t
        cached = self._tr_cache.get(cid)
        if cached is not None:
            return cached
        if self.trace_link_index:
            rev = getattr(fp, 'concept_links_rev', len(links)) if fp is not None else 0
            if (self._tr_key_cache_t != self.t
                    or self._tr_key_cache_rev != rev):
                grouped = {}
                for k in links:
                    if isinstance(k, tuple) and len(k) == 2:
                        grouped.setdefault(k[0], []).append(k)
                self._tr_key_cache = grouped
                self._tr_key_cache_t = self.t
                self._tr_key_cache_rev = rev
                self.trace_index_builds += 1
            keys = self._tr_key_cache.get(cid, ())
            self.trace_key_reads += len(keys)
            # keys 保持原 links 的相对插入顺序；rec 在此 cid 首次调用时才读取，
            # 因而同拍内其他连接的迹更新不会被提前冻结。
            tr = [float(links[k].get('trace', 0.0)) for k in keys]
        else:
            tr = [float(rec.get('trace', 0.0)) for k, rec in links.items()
                  if isinstance(k, tuple) and len(k) == 2 and k[0] == cid]
        if not tr:
            self._tr_cache[cid] = 0.0
            return 0.0
        val = min(1.0, (sum(tr) / len(tr)) / max(1.0, trace_max))
        self._tr_cache[cid] = val
        return val

    def _pathway_match(self, new_members, oc, cid):
        """通路匹配分：后继覆盖率 × w_succ + 资格迹持续度 × w_trace（0~1）。

        作为新输入归属既有概念的主判据；签名距离退出主判据，仅留作互斥辅助。"""
        cov = self._successor_coverage(new_members, oc['cluster_ids'])
        persist = self._trace_persistence(cid)
        return self.w_succ * cov + self.w_trace * persist

    # ------------------------------------------------------------------ #
    # 件 B：群体熟悉度基线 + 新奇阈值动态自调（EMA，外围调度门槛）
    # ------------------------------------------------------------------ #
    def _concept_familiarity(self):
        """群体熟悉度基线：平均后继覆盖率 + 平均资格迹持续度。

        后继集沿 out_conns 一层可达；覆盖 = 概念后继被其余概念后继并集覆盖的
        比例。无拓扑/迹回落 0。返回 (cov_mean, trace_mean)。"""
        items = list(self.concepts.items())
        if not items:
            return 0.0, 0.0
        succ_map = {cid: self._successor_set(oc['cluster_ids'])
                    for cid, oc in items}
        # 计数法消 O(n²) 并集：神经元被“其余概念后继并集”覆盖 ⟺ 它出现在 ≥2 个
        # 概念的后继集中（当前概念已计 1 次）。覆盖数与逐概念并集结果一致。
        from collections import Counter
        cnt = Counter()
        for s in succ_map.values():
            cnt.update(s)
        covs, traces = [], []
        for cid, oc in items:
            succ = succ_map[cid]
            covered = sum(1 for x in succ if cnt[x] >= 2)
            covs.append(covered / float(len(succ)) if succ else 0.0)
            traces.append(self._trace_persistence(cid))
        return sum(covs) / len(covs), sum(traces) / len(traces)

    def _adapt_threshold(self):
        """随后继覆盖/迹分布 EMA 自适应新奇阈值（件 B）。

        熟悉度基线 b = w_succ·cov̄ + w_trace·tracē；目标阈 = thr_lo +
        (thr_hi−thr_lo)·b。通路普遍被覆盖、迹普遍厚 → b 高 → 门槛收紧（少误判
        新奇）；覆盖稀疏、迹薄 → b 低 → 门槛放宽（多探测，不把新通路压成已知）。
        EMA 限速 + 夹紧区间，平滑不跳变。只调外围调度门槛，不写权重、不反灌结构。"""
        cov_mean, trace_mean = self._concept_familiarity()
        self.fam_cov, self.fam_trace = cov_mean, trace_mean
        b = self.w_succ * cov_mean + self.w_trace * trace_mean
        target = self.thr_lo + (self.thr_hi - self.thr_lo) * b
        self.adapt_thr += self.novel_ema * (target - self.adapt_thr)
        self.adapt_thr = max(self.thr_lo, min(self.thr_hi, self.adapt_thr))
        return self.adapt_thr

    # ------------------------------------------------------------------ #
    # 概念分化辅助：主导标签提取 / 互斥判定 / 同源匹配 / 回并扫描
    # 全部由真实签名共现与身份码派生，不读外部标签、不做统计聚类头。
    # ------------------------------------------------------------------ #
    _SHAPE_TAGS = {'circle', 'square', 'blob', 'triangle', 'quad'}

    # ---- 开放域标签判定（形状桶 g{c}p{p}k{k} / 音高桶 p<bin>） ----
    # 旧课程只产生 tag∈_SHAPE_TAGS / tag∈('low','mid','high')，开放课程产生桶键。
    # 两类标签在这里统一判定，身份归并逻辑本身不变——变的是"身份标签的取值域"
    # 从 5 类/3 档放开成几何桶/频率桶，仍由共现与互斥裁决，不做聚类。
    _LEGACY_GEO = {'circle': 'g8v3k5', 'triangle': 'g3v3k1', 'square': 'g4v3k5',
                   'quad': 'g4v3k3', 'blob': 'g8v1k2'}

    @classmethod
    def _is_shape_tag(cls, tag):
        """是否形状身份标签：旧 5 类、或开放几何桶 g{c}v{v}k{k}。"""
        if not isinstance(tag, str):
            return False
        if tag in cls._SHAPE_TAGS:
            return True
        return tag.startswith('g') and ('v' in tag) and ('k' in tag)

    @classmethod
    def _geo_vec(cls, tag):
        """形状标签 → (角点档, 凸度档, 闭合度档)；不可解析返回 None。

        开放桶直接解析；旧 5 类经 _LEGACY_GEO 映射到等价桶，让新旧口径可比。
        """
        if not isinstance(tag, str):
            return None
        if tag in cls._LEGACY_GEO:
            tag = cls._LEGACY_GEO[tag]
        if not (tag.startswith('g') and 'v' in tag and 'k' in tag):
            return None
        try:
            c = int(tag[1:tag.index('v')])
            v = int(tag[tag.index('v') + 1:tag.index('k')])
            k = int(tag[tag.index('k') + 1:])
        except (ValueError, IndexError):
            return None
        return (c, v, k)

    @classmethod
    def _shape_same(cls, a, b):
        """形状身份是否同类。

        规则（实测校准）：
        - 字符串相等 → 同类；
        - 角点档允许差 1（同一形状在不同帧的凸包顶点数会抖 ±1），
          但凸度档与闭合度档必须完全同档；
        - 其余一律不同类。
        为什么不是加权距离阈值：star5(8,0,0) 与 cross(8,1,2) 的距离只有 0.18，
        用「≤0.2 就算同类」会把星和十字并成一个概念；而角点差 1 又必须容忍。
        两个要求互相冲突，所以拆成「角点容差 1 + 其余严格相等」这两条硬规则。
        """
        if a is None or b is None:
            return False
        if a == b:
            return True
        va, vb = cls._geo_vec(a), cls._geo_vec(b)
        if va is None or vb is None:
            return False
        return abs(va[0] - vb[0]) <= 1 and va[1] == vb[1] and va[2] == vb[2]

    @staticmethod
    def _is_pitch_tag(tag):
        """是否音高身份标签：旧三档、或开放桶 p<bin>（p 后必须全是数字）。"""
        if not isinstance(tag, str):
            return False
        if tag in ('low', 'mid', 'high'):
            return True
        if len(tag) > 1 and tag[0] == 'p' and (tag[1:].isdigit() or
                                               (tag[1] == '-' and tag[2:].isdigit())):
            return True
        return False

    _PITCH_TAGS = ('low', 'mid', 'high')
    # 音频签名里的伴随标签（不放行成主导档位）：rhythm 是节律、onset 是起音，
    # 二者在音频签名里可能强度高于档位标签，若直接 argmax 会把主导档位判成 rhythm，
    # 导致纯音频概念的身份提取失效、同档反复分裂。
    _AUDIO_NON_PITCH = {'rhythm', 'onset', 'unknown'}
    # 音色档位（前端谐波比派生）：pure=近正弦，rich=谐波丰富。与音高并列，
    # 共同构成纯听觉概念的音频身份（同档位不同音色是不同声源）。
    _TIMBRE_TAGS = ('timbre_pure', 'timbre_rich')
    _AUDIO_PITCH_TAGS = ('low', 'mid', 'high')

    def _dominant_timbre(self, sig):
        """音频主导音色（pure/rich）；无实质音色证据返回 None。"""
        aud = sig.get('audio', {}) or {}
        cands = [(k, v) for k, v in aud.items() if k.startswith('timbre_')]
        if not cands:
            return None
        return max(cands, key=lambda kv: kv[1])[0][len('timbre_'):]

    def _dominant_pitch(self, sig):
        """音频主导档位（low/mid/high 或开放桶 p<bin>）；无实质档位证据返回 None。

        只在前端音高桶标签里取 argmax，排除 rhythm/onset/unknown 这类伴随标签，
        保证同一音高多次出现时主导档位稳定（纯音频概念归并的身份锚）。
        """
        aud = sig.get('audio') or {}
        cands = [(k, v) for k, v in aud.items()
                 if self._is_pitch_tag(k) and k not in self._AUDIO_NON_PITCH]
        if not cands:
            return None
        return max(cands, key=lambda kv: kv[1])[0]

    def _dominant_labels(self, sig):
        """三模态主导标签：(形状, 颜色, 音高)；无实质内容返回 None。"""
        vis = sig.get('vision', {})
        shape = max(((t, v) for t, v in vis.items() if self._is_shape_tag(t)),
                    key=lambda kv: kv[1], default=(None, 0.0))[0]
        color = max(((t, v) for t, v in vis.items() if t.startswith('color_')),
                    key=lambda kv: kv[1], default=(None, 0.0))[0]
        pitch = self._dominant_pitch(sig)
        return shape, color, pitch

    def _identity_of(self, oc):
        """概念已确立的视觉身份（形状, 颜色）：已锚定 attrs 优先，签名主导兜底。

        签名主导会被学习期混入的残留异标签顶翻（成员高重叠 → 每簇都带多对象标签），
        以它做身份判据等于让污染结果反过来裁决归属；attrs 有擦除保护、只在证据
        过阈时更新，是更稳定身份源。attrs 未确立（学习早期）时回落签名主导。
        """
        oa = oc.get('attrs', {})
        lb = self._dominant_labels(oc['sig'])
        return (oa.get('vision_shape') if oa.get('vision_shape') is not None else lb[0],
                oa.get('vision_color') if oa.get('vision_color') is not None else lb[1])

    def _sig_exclusive(self, sig_a, oc_b, la=None, lb=None):
        """两概念在形状/颜色任一视觉主导标签不同 → 互斥。

        视觉身份是对象主锚点，两边峰值分离即不同对象，合并会造成混绑，故不
        吞并。音高为伴随线索：视觉一致而音高主导不同，属同一对象的音频证据
        分裂（前端音频分档串扰），不判互斥，回并后音频签名多档共存待压实。

        `la`/`lb` 可由调用方预算好传入（三模态主导标签）；不传则就地计算。
        """
        la = self._dominant_labels(sig_a) if la is None else la
        ish, ico = self._identity_of(oc_b)
        lb = (ish, ico, self._dominant_labels(oc_b['sig'])[2]) if lb is None \
            else (ish, ico, lb[2])
        # 形状：字符串相等即同类；开放桶按几何距离 ≤0.2 视同（同形抖动容忍）
        if la[0] is not None and lb[0] is not None and \
                not self._shape_same(la[0], lb[0]):
            return True
        if la[1] is not None and lb[1] is not None and la[1] != lb[1]:
            return True
        # 纯听觉概念：两边视觉身份都缺位时，音频身份（音高 + 音色）是唯一锚：
        # 音高不同即不同概念（low/mid/high 各自成锚）；音高相同而音色不同
        # （近正弦 vs 谐波丰富）也是不同声源，同样互斥。仅当双方都没有视觉身份时
        # 生效，不影响视觉概念的“音高为伴随线索”口径。
        if la[0] is None and la[1] is None and ish is None and ico is None:
            if la[2] is not None and lb[2] is not None and la[2] != lb[2]:
                return True
            ta = self._dominant_timbre(sig_a)
            tb = self._dominant_timbre(oc_b['sig'])
            if ta is not None and tb is not None and ta != tb:
                return True
        # 纯听觉簇 撞 已有视觉身份的概念：若该概念已确立音频身份且音高不同 → 互斥。
        # 原实现只在"两边都无视觉身份"时比音高，于是"只听到 900Hz"这种纯听觉簇
        # 会被并进任意一个视觉概念（实测 square 概念的音高被 900Hz 顶成 p12，
        # 形→音互查 3/4）。这里补上单向判据：无视觉证据的输入不得冒充别的音高档位
        # 写进视觉概念的音频身份。音高相同仍放行（同一对象换模态复现）。
        if la[0] is None and la[1] is None and (ish is not None or ico is not None):
            o_aud = (oc_b.get('attrs') or {}).get('audio')
            if la[2] is not None and o_aud is not None and la[2] != o_aud:
                return True
        return False

    def _identity_owner(self, shape, color, exclude):
        """视觉身份（形状+颜色两维齐备）已属哪个锚点；缺任一维则不判归属。

        身份唯一性是对象恒常在账本层的落点：同一视觉身份只能挂一个锚点，新锚点
        不得与该身份重复。注意必须**两维同时相等**才算同身份：只比形状会把
        “同形异色”这类正常分化一起挡掉（实测会让整层塌成每形状一个概念）。
        """
        if shape is None or color is None:
            return None
        for cid, oc in self.concepts.items():
            if cid == exclude:
                continue
            bshape, bcolor = self._identity_of(oc)
            if self._shape_same(shape, bshape) and bcolor == color:
                return cid
        return None

    # ------------------------------------------------------------------ #
    def _inherit_text_ltm(self, target, source):
        """概念归并时继承已巩固名字；不同名字保留巩固证据更强的一方。"""
        a = dict(target.get('text_consolidated') or {})
        b = dict(source.get('text_consolidated') or {})
        if not a and (target.get('attrs') or {}).get('text'):
            a = {'token': target['attrs']['text'], 'strength': self.raw_new_min}
        if not b and (source.get('attrs') or {}).get('text'):
            b = {'token': source['attrs']['text'], 'strength': self.raw_new_min}
        av = float(a.get('strength', 0.0))
        bv = float(b.get('strength', 0.0))
        chosen = b if b and (not a or bv > av) else a
        if chosen:
            target['text_consolidated'] = {
                'token': chosen['token'], 'strength': float(chosen.get('strength', 0.0))}
            target.setdefault('attrs', {})['text'] = chosen['token']

    def _blend_into(self, oc, sig, raw, aligned_text=None):
        """把新簇证据并入概念账本，但视觉身份标签受主锚点保护（不稀释）。

        视觉身份（形状/颜色）是对象主锚点：一旦概念已确立形状或颜色，就不再把
        其它形状/颜色标签混进它的签名与原始证据。原实现无条件混合，早期未定型
        时把异对象标签写了进去，后期主锚点证据衰减后，残留异标签会把主导标签
        顶翻（实测长静默后再暴露，circle_2 锚点被改判为 square_1，并另起重复锚点）。
        非身份类视觉标签（moving 等）与音频/文本照旧累积。
        """
        id_shape, id_color = self._identity_of(oc)
        # 非视觉身份（音高 / 词）同样受主锚点保护：概念簇成员高度重叠时，一段纯
        # 听觉/文本证据会同时进入多个概念的签名（实测 square 概念吃进 triangle 的
        # p12 与 'cedar'，形→音互查 3/4）。音高/词是"这个对象叫什么/什么声"
        # 的稳定绑定，一旦确立只允许同值累加，异值不混入；未确立时正常写入。
        id_audio = (oc.get('attrs') or {}).get('audio')
        id_text = (oc.get('attrs') or {}).get('text')
        for mod, tags in sig.items():
            d = oc['sig'].setdefault(mod, {})
            for tag, v in tags.items():
                is_identity = False
                if mod == 'vision':
                    if self._is_shape_tag(tag) and id_shape is not None \
                            and not self._shape_same(tag, id_shape):
                        continue
                    if tag.startswith('color_') and id_color is not None and tag != id_color:
                        continue
                    if ((self._is_shape_tag(tag) and not self._shape_same(tag, id_shape))
                            or (tag.startswith('color_') and tag != id_color)):
                        _dbg('LEAK', self.t, 'tag', tag, 'into cid',
                             [k for k, v2 in self.concepts.items() if v2 is oc],
                             'id', id_shape, id_color)
                    # 身份标签（形状/颜色）只累加、不遭“衰减合并”稀释：
                    # 原 d*0.7+v*0.3 在复现段证据弱时对正身份标签是净稀释，而被保护
                    # 跳过的异身份标签不遭稀释，占比被反超 → attrs 改判 → 旧锚被回并
                    # 吞掉（实测 500 拍复现 square_2 锚点 sig 内 circle 0.607>square
                    # 0.497，正是这条不对称路径，LEAK 自检全程零泄漏）。
                    is_identity = self._is_shape_tag(tag) or tag.startswith('color_')
                elif mod == 'audio' and self._is_pitch_tag(tag):
                    if id_audio is not None and tag != id_audio:
                        continue
                    is_identity = True
                elif mod == 'text':
                    if (id_text is not None and tag != id_text
                            and (aligned_text is None or tag not in aligned_text)):
                        continue
                if is_identity:
                    d[tag] = d.get(tag, 0.0) + v * 0.3
                else:
                    d[tag] = d.get(tag, 0.0) * 0.7 + v * 0.3
        for mod, tags in raw.items():
            rd = oc['raw'].setdefault(mod, {})
            for tag, v in tags.items():
                if mod == 'vision':
                    if self._is_shape_tag(tag) and id_shape is not None \
                            and not self._shape_same(tag, id_shape):
                        continue
                    if tag.startswith('color_') and id_color is not None and tag != id_color:
                        continue
                elif mod == 'audio' and self._is_pitch_tag(tag):
                    if id_audio is not None and tag != id_audio:
                        continue
                elif mod == 'text':
                    if (id_text is not None and tag != id_text
                            and (aligned_text is None or tag not in aligned_text)):
                        continue
                rd[tag] = rd.get(tag, 0.0) + v

    def _sibling_match(self, a, b):
        """同源判定：身份码相同，或三模态主导全一致，或视觉主锚点（形状+颜色）
        一致；双方签名有实质内容。

        成员集群高重叠是「同一群神经元被重复登记成两个概念」的佐证，不是拒绝
        理由——重复登记与互补碎片都应收回同一锚点。视觉一致而音高不同，视为
        同一对象的音频证据分裂，回并后音频签名多档共存；视觉互斥概念即使身份
        码撞码也不并，避免把混绑签名硬平均。"""
        la = self._dominant_labels(a['sig'])
        lb = self._dominant_labels(b['sig'])
        return self._sibling_match_pre(a, b, la, lb)

    def _sibling_match_pre(self, a, b, la, lb):
        """`_sibling_match` 的快速版：主导标签由调用方预先算好。

        工程化（#709）：anchor_graph 每拍做 O(概念²) 配对，原实现每对都重算
        两侧 `_dominant_labels`（实测 100 拍 28 万次、占整拍耗时 48%）。标签只
        依赖 sig 内容，一次 update 内同概念重复配对时结果恒定，故按概念预算一次。
        判据一字未改：同一个 `_sig_exclusive` / `_shape_same` / 身份否决。
        """
        same_code = a.get('code') is not None and a['code'] == b.get('code')
        same_labels = all(la[k] is not None and la[k] == lb[k] for k in range(3))
        same_visual = (la[0] is not None and lb[0] is not None and self._shape_same(la[0], lb[0])
                        and la[1] is not None and lb[1] is not None and la[1] == lb[1])
        if not (same_code or same_labels or same_visual):
            return False
        # 身份否决：双方都已确立视觉身份且不同 → 不同对象，不论身份码是否撞码都不回并。
        ia, ib = a.get('attrs', {}), b.get('attrs', {})
        if (ia.get('vision_shape') and ia.get('vision_color')
                and ib.get('vision_shape') and ib.get('vision_color')
                and (ia['vision_shape'] != ib['vision_shape']
                     or ia['vision_color'] != ib['vision_color'])):
            return False
        if self._sig_exclusive(a['sig'], b, la, lb):
            return False
        if sum(len(d) for d in a['sig'].values()) < 2 or \
                sum(len(d) for d in b['sig'].values()) < 2:
            return False
        return True

    def _succ_migrate(self, src, dst):
        """把概念 src 的时序关系并入 dst（合并/吸收时调用）。

        只搬运账本（succ 行、指向 src 的列、短期前件迹），不动任何深层权重。
        强度取两者较大值，避免重复合并把边越并越强。
        """
        if src == dst:
            return
        row_s = self.succ.pop(src, None)
        if row_s:
            row_d = self.succ.setdefault(dst, {})
            for b, w in row_s.items():
                if b == dst:
                    continue
                row_d[b] = max(row_d.get(b, 0.0), w)
        for a, row in self.succ.items():
            if src in row and a != dst:
                w = row.pop(src)
                row[dst] = max(row.get(dst, 0.0), w)
        if dst in self.succ:
            self.succ[dst].pop(dst, None)
        tr = self._succ_trace.pop(src, None)
        if tr is not None:
            self._succ_trace[dst] = max(self._succ_trace.get(dst, 0.0), tr)

    def _merge_siblings(self):
        """同源回并：把碎裂到多个概念的同一对象收回同一锚点。

        回并后 cluster_ids 取并集，签名/raw 按既有证据口径合并；被并概念删除，
        保留概念进入冷却期，防止反复拆并。成员脉冲群体本身不动（深层动力学零改动），
        仅概念账本归属重新分化。"""
        merged = []
        items = list(self.concepts.items())
        i = 0
        while i < len(items):
            cid_a, a = items[i]
            if a.get('_merged_cooldown', 0) > 0:
                i += 1
                continue
            j = i + 1
            while j < len(items):
                cid_b, b = items[j]
                if b.get('_merged_cooldown', 0) <= 0 and self._sibling_match(a, b):
                    a['cluster_ids'] |= b['cluster_ids']
                    # 回并同样受主锚点保护：保留锚点已确立的视觉身份不被被并方
                    # 的异身份残留标签稀释（否则回并也会把旧锚点改判）。
                    self._blend_into(a, b['sig'], b['raw'])
                    self._inherit_text_ltm(a, b)
                    # 回并是账本整理，不是真实输入激活：保留概念原有的真实激活时间，
                    # 不把 last_active 刷成当前 t（否则回并会伪造“当前被激活”，污染
                    # 复现选择性/活跃判据）。真实激活仅由 _assign_concept 的 merge/bind
                    # 推进。活跃度实时判据见 active_concepts（neuron_activity 真实发放）。
                    a['_merged_cooldown'] = self.sibling_cooldown
                    # 关系账本随合并迁移（#710）：被并概念的时序后继/前件边若直接按
                    # “id 不在账本就删”清理，会把这个对象在链里的一切关系抹掉——
                    # 实测 8 对象串行课里合并一轮后，从 A 沿 succ 走 1 步就断（账本
                    # 里 24 条边全挂在已被删的旧 id 上）。这里把被并方的关系并进保留方。
                    self._succ_migrate(cid_b, cid_a)
                    del self.concepts[cid_b]
                    items.pop(j)
                    merged.append((cid_a, cid_b))
                    _dbg('sibling', self.t, cid_a, '<-', cid_b)
                else:
                    j += 1
            i += 1
        return merged

    # ------------------------------------------------------------------ #
    def _vision_identity_pairs_near(self, cluster_members):
        """同拍多对象检测：近窗内“同一拍有 ≥2 个不同身份的 vision 事件与该簇共现”
        时，收集这些身份对。

        每个 vision 事件 = 一个连通域对象（tags 内含配对的 shape+color）。单对象课程
        每拍至多 1 个 vision 对象，永不满足“同拍≥2 身份”，返回空集 → 走原路径，
        严格零影响；只有同场多对象（同拍多连通域）才触发拆分。判据是脉冲事件同拍
        共现结构，不是统计聚类/向量距离。
        """
        l1_win = list(self.core.repr.l1_window)
        evs = self.step_events if self.step_events else []
        ev_by_step = {}
        for e in evs:
            ev_by_step.setdefault(e['t'], []).append(e)
        n_steps = len(l1_win)
        step_idents = {}
        # 只看最近一个形成周期（当前输入段）的同拍多身份结构：
        # 同场判据须基于“当前这段输入是否同拍多对象”，不能用 4 周期回看，
        # 否则上一段的同场残留会把当前单对象段也误判为多身份（跨段污染）。
        for k in range(max(0, n_steps - self.form_period), n_steps):
            fired = l1_win[k]
            if not (fired & cluster_members):
                continue
            for lag in range(-self.lag, self.lag + 1):
                step_t = self.t - (n_steps - 1 - k) + lag
                for e in ev_by_step.get(step_t, []):
                    if e['modality'] != 'vision':
                        continue
                    sh = None; co = None
                    for tag in e['tags']:
                        # 修 bug（#710）：原判据 `tag in self._SHAPE_TAGS` 只认旧 5 类
                        # （circle/square/triangle/quad/blob），open_geo 打开后标签是
                        # 几何桶 g8v3k5 这类 → sh 永远 None → 同拍多对象拆分从不触发，
                        # 一帧里两个对象被糊进一个概念（实测 96/512/2048 三档都只立出
                        # 1 个身份、同拍绑定恒 1/k）。改用 _is_shape_tag 兼容两种口径。
                        if self._is_shape_tag(tag):
                            sh = tag
                        elif str(tag).startswith('color_'):
                            co = tag
                    if sh is not None and co is not None:
                        step_idents.setdefault(step_t, set()).add((sh, co))
        pairs = set()
        for _st, idents in step_idents.items():
            if len(idents) >= 2:
                pairs |= idents
        return pairs

    def _sub_signature(self, sig, raw, sh, co):
        """从混合簇签名中抽取单个视觉身份的子签名：vision 只留该身份的 shape/color
        （重归一化），audio/text 共享（同场声音/文本与在场各对象均共现）。"""
        ss, rr = {}, {}
        for mod in ('audio', 'text'):
            if mod in sig:
                ss[mod] = dict(sig[mod])
            if mod in raw:
                rr[mod] = dict(raw[mod])
        vsig = {t: v for t, v in sig.get('vision', {}).items() if t in (sh, co)}
        vraw = {t: v for t, v in raw.get('vision', {}).items() if t in (sh, co)}
        tot = sum(vsig.values()) + 1e-9
        ss['vision'] = {t: v / tot for t, v in vsig.items()}
        rr['vision'] = vraw
        return ss, rr

    # ------------------------------------------------------------------ #
    def _audio_identity_pairs_near(self, cluster_members):
        """同拍多声源检测：近窗内“同一拍出现 ≥2 个不同音高档位（low/mid/high）”时
        收集这些档位。

        一个音高档位 = 一个基频位置 = 一个声源；音色是同一声源的属性，不用于
        区分声源（实测若把音色算进身份对，单声源换波形的那一拍会被误判成
        “两个声源”而拆分，产生 ('low','rich')、('timbre_rich','rich') 之类的
        碎片概念）。判据是脉冲事件同拍共现结构，不是频谱聚类或向量距离。
        """
        l1_win = list(self.core.repr.l1_window)
        evs = self.step_events if self.step_events else []
        ev_by_step = {}
        for e in evs:
            ev_by_step.setdefault(e['t'], []).append(e)
        n_steps = len(l1_win)
        step_pitches = {}
        for k in range(max(0, n_steps - self.form_period), n_steps):
            fired = l1_win[k]
            if not (fired & cluster_members):
                continue
            for lag in range(-self.lag, self.lag + 1):
                step_t = self.t - (n_steps - 1 - k) + lag
                for e in ev_by_step.get(step_t, []):
                    if e['modality'] != 'audio':
                        continue
                    for tag in e['tags']:
                        if self._is_pitch_tag(tag):
                            step_pitches.setdefault(step_t, set()).add(tag)
                            break
        pairs = set()
        for _st, ps in step_pitches.items():
            if len(ps) >= 2:
                pairs |= ps
        return pairs

    def _sub_signature_audio(self, sig, raw, pitch):
        """从混合簇签名中抽取单个声源的子签名：audio 只留该档位 pitch 及全部
        音色标签（音色是该声源的属性，随声源一起走），去掉其它档位后重归一化；
        vision/text 不带——多声源拆分只用于纯听觉簇。"""
        asig, araw = {}, {}
        for t, v in (sig.get('audio') or {}).items():
            if t == pitch or str(t).startswith('timbre_'):
                asig[t] = v
        for t, v in (raw.get('audio') or {}).items():
            if t == pitch or str(t).startswith('timbre_'):
                araw[t] = v
        ss, rr = {}, {}
        tot = sum(asig.values())
        if tot > 0:
            ss['audio'] = {t: v / tot for t, v in asig.items()}
        if araw:
            rr['audio'] = araw
        return ss, rr

    def _current_period_modality_raw(self, cluster_members, modality):
        """当前形成周期内、与该簇共现的某模态原始证据（时效加权，age 小）。

        用于区分“当前段真实被输入驱动的簇”与“仅靠历史残留存活的簇”：归一化签名
        会把微弱残留放大成主导身份（raw_new_min=0.1 偏松），导致复现单对象时另一
        对象的偏向簇被历史身份误归属。当前周期新证据≈0 的簇不得归属已有概念。
        """
        l1_win = list(self.core.repr.l1_window)
        evs = self.step_events if self.step_events else []
        ev_by_step = {}
        for e in evs:
            ev_by_step.setdefault(e['t'], []).append(e)
        n_steps = len(l1_win)
        total = 0.0
        for k in range(max(0, n_steps - self.form_period), n_steps):
            fired = l1_win[k]
            if not (fired & cluster_members):
                continue
            step_t = self.t - (n_steps - 1 - k)
            age = max(0, self.t - step_t)
            w_age = self.sig_age_decay ** age
            for e in ev_by_step.get(step_t, []):
                if e['modality'] != modality:
                    continue
                total += e['intensity'] * w_age
        return total

    def _current_period_vision_raw(self, cluster_members):
        return self._current_period_modality_raw(cluster_members, 'vision')

    def _current_period_identity_raw(self, cluster_members, sh, co):
        """当前周期内“该视觉身份的对象确实在持续呈现”的证据量（时效加权）。

        为什么不用 `_current_period_vision_raw`（要求事件与该拍 L1 发放有交集）：
        中心是稀疏脉冲编码，单拍 L1 只发 1~2 个，而概念簇常有几十上百成员，
        交集命中率极低——实测同一对象连续复现 14 拍，形成周期里绝大多数拍
        交集为 0，证据归零后归属整段落空（复现选择性随机失败）。这是测量口径
        与稀疏编码不匹配，不是“当前没有输入”。

        改判据：事件 tags 里同时带该形状与该颜色，即证明当前周期确有该身份对象
        在场上。防“他者簇被顺带放行”仍由身份互斥（`_sig_exclusive`：形状/颜色
        主导不同即互斥）与通路匹配阈值把关，本方法只负责“在不在场”，不负责
        “属于谁”。
        """
        l1_win = list(self.core.repr.l1_window)
        n_steps = len(l1_win)
        evs = self.step_events if self.step_events else []
        ev_by_step = {}
        for e in evs:
            ev_by_step.setdefault(e['t'], []).append(e)
        total = 0.0
        for k in range(max(0, n_steps - self.form_period), n_steps):
            step_t = self.t - (n_steps - 1 - k)
            age = max(0, self.t - step_t)
            w_age = self.sig_age_decay ** age
            for e in ev_by_step.get(step_t, []):
                if e['modality'] != 'vision':
                    continue
                tags = e.get('tags') or []
                if sh not in tags or co not in tags:
                    continue
                total += e['intensity'] * w_age
        return total

    def _current_period_audio_raw(self, cluster_members, pitch=None):
        """纯听觉概念的当前周期证据：近窗音频事件按时效加权（可按档位过滤）。

        不要求事件与簇成员有 L1 发放交集：纯音频每拍只驱动 2~3 个 L1 发放，
        form_period(5 拍)窗口内几乎不可能碰到特定簇成员，实测该口径恒为 0，
        导致纯听觉概念的新证据闸永不通过、同档反复新建。音频是单源流事件，
        以“该档位事件是否仍在持续供给”作为真实驱动证据更贴合语义；档位过滤
        保证不同档位之间不互相充当证据。归属侧还有 pitch 一致性判据兜底。
        """
        l1_win = list(self.core.repr.l1_window)
        n_steps = len(l1_win)
        evs = self.step_events if self.step_events else []
        ev_by_step = {}
        for e in evs:
            ev_by_step.setdefault(e['t'], []).append(e)
        total = 0.0
        for k in range(max(0, n_steps - self.form_period), n_steps):
            step_t = self.t - (n_steps - 1 - k)
            age = max(0, self.t - step_t)
            w_age = self.sig_age_decay ** age
            for e in ev_by_step.get(step_t, []):
                if e['modality'] != 'audio':
                    continue
                if pitch is not None and pitch not in (e.get('tags') or []):
                    continue
                total += e['intensity'] * w_age
        return total

    def _assign_concept(self, members, sig, raw, aligned_text=None):
        """单个(对象)签名的归属/新建：通路匹配→合并，否则同源前置归并→新建锚点。
        从 form_concepts 抽出，供单签名与同场多身份拆分后分别调用（判据不变）。"""
        la = self._dominant_labels(sig)
        # 当前周期新证据闸：仅靠历史残留存活的簇（当前段无真实新输入）不得
        # 归属已有概念——防止复现单对象时另一对象的偏向簇被历史身份误归属。
        # 视觉/听觉任一有真实当前证据即放行，但两模态分工严格：
        # · 带视觉签名的簇只用视觉证据过闸（原行为，防复现单对象时另一对象的
        #   共享簇被音频证据“顺带”放行、误归属到错误身份）；
        # · 纯非视觉簇（纯听觉/纯文本）没有视觉输入，原实现恒不通过闸、同档反复
        #   新建锚点，故用本模态自身证据过闸。
        if la[0] is not None and la[1] is not None:
            cur_vis = (self._current_period_identity_raw(members, la[0], la[1])
                       >= self.raw_new_min)
        else:
            cur_vis = self._current_period_vision_raw(members) >= self.raw_new_min
        if sig.get('vision'):
            cur_ok = cur_vis
        else:
            cur_ok = cur_vis or (self._current_period_audio_raw(members)
                                 >= self.raw_new_min)
        best = None
        best_score = -1.0
        # 工程化（#709）：新簇的后继集只算一次，被判概念的后继集也各算一次。
        # 原 `_pathway_match` 每个概念都重跑 `_successor_set(members)`（同一集合、
        # 同一拓扑版本，结果完全相同），L1 加宽后成员集变大使这一步成为单拍第一
        # 热点（2048 宽度实测单拍 1.9 万次 out_conns 遍历）。判据与数值不变。
        sn = self._successor_set(members)
        # 单次归属内概念不会被修改，主导标签/身份可安全复用；原来同一概念
        # 在 best、consistent、target 三处反复重算，随概念数平方放大。
        label_cache = {}
        for ocid, oc in self.concepts.items():
            ish, ico = self._identity_of(oc)
            lb = (ish, ico, self._dominant_pitch(oc['sig']))
            label_cache[ocid] = lb
            if self._sig_exclusive(sig, oc, la=la, lb=lb):
                continue
            sk = self._successor_set(oc['cluster_ids'])
            cov = (len(sn & sk) / float(len(sn))) if (sn and sk) else 0.0
            score = self.w_succ * cov + self.w_trace * self._trace_persistence(ocid)
            if score > best_score:
                best_score = score
                best = ocid
        oc_best = self.concepts[best] if best is not None else None
        consistent = (oc_best is not None
                      and not self._sig_exclusive(sig, oc_best, la=la,
                                                  lb=label_cache[best]))
        can_merge = bool(best is not None and consistent
                         and cur_ok and best_score >= self.adapt_thr)
        if best is not None and can_merge:
            oc = self.concepts[best]
            oc['cluster_ids'] |= members
            oc['last_active'] = self.t
            _ish, _ico = self._identity_of(oc)
            vc = self._vis_channel_of_members(members, _ish, _ico)
            if vc is not None:
                oc['vis_channel'] = vc
            self._blend_into(oc, sig, raw, aligned_text=aligned_text)
            self._touch_instances(oc, la[0], la[1])
            _dbg('merge', self.t, 'cid', best, 'la', self._dominant_labels(sig),
                 'attrs', oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
            return
        # 纯听觉概念的归并：视觉身份缺位时，音频主导档位就是身份锚。
        # 同一音高档位在先后时段出现，若已存在同档位的纯听觉锚点且当前段有真实
        # 音频证据，则归并（簇成员并集、签名混合），不重复新建。
        # 判据是前端音高桶标签（low/mid/high，事件共现派生），不是向量距离或聚类。
        # 音色是第二维：音高相同但音色不同（近正弦 vs 谐波丰富）不并，各自成锚。
        if la[0] is None and la[1] is None and la[2] is not None and cur_ok:
            lt = self._dominant_timbre(sig)
            for ocid, oc in self.concepts.items():
                osh, oco, opitch = label_cache[ocid]
                if osh is not None or oco is not None:
                    continue
                if opitch != la[2]:
                    continue
                ot = self._dominant_timbre(oc['sig'])
                if lt is not None and ot is not None and lt != ot:
                    continue
                oc['cluster_ids'] |= members
                oc['last_active'] = self.t
                self._blend_into(oc, sig, raw, aligned_text=aligned_text)
                _dbg('audio_bind', self.t, 'target', ocid, 'pitch', la[2], 'timbre', lt)
                return
        target = None
        for ocid, oc in self.concepts.items():
            lb0, lb1, _ = label_cache[ocid]
            if (la[0] is not None and self._shape_same(la[0], lb0)
                    and la[1] is not None and la[1] == lb1
                    and not self._sig_exclusive(sig, oc, la=la,
                                                lb=label_cache[ocid])):
                target = ocid
                break
        if target is not None and cur_ok:
            oc = self.concepts[target]
            oc['cluster_ids'] |= members
            oc['last_active'] = self.t
            _ish, _ico = self._identity_of(oc)
            vc = self._vis_channel_of_members(members, _ish, _ico)
            if vc is not None:
                oc['vis_channel'] = vc
            self._blend_into(oc, sig, raw, aligned_text=aligned_text)
            self._touch_instances(oc, la[0], la[1])
            _dbg('bind', self.t, 'target', target, 'la', la)
            return
        if sig.get('vision') and (la[0] is None or la[1] is None):
            return
        # 身份唯一性兜底：同视觉身份（形状+颜色两维齐等）已有锚点时，不得新建重复
        # 锚；若当前段有真实视觉证据，则把本簇并入该锚点。
        # 必要性：复现同一对象时，L1 簇可能已漂移到与训练期不同的成员集合，
        # 通路匹配不达标、target 分支也不命中，结果既不合并也不新建，归属落空
        # （实测 8 对象同场后单独复现某个对象出现归属空档）。身份由签名主导标签
        # 两维相等判定，是账本层的硬唯一性，不依赖通路匹配。
        owner = self._identity_owner(la[0], la[1], None)
        if owner is not None:
            if cur_vis:
                oc = self.concepts[owner]
                oc['cluster_ids'] |= members
                oc['last_active'] = self.t
                _ish, _ico = self._identity_of(oc)
                vc = self._vis_channel_of_members(members, _ish, _ico)
                if vc is not None:
                    oc['vis_channel'] = vc
                self._blend_into(oc, sig, raw, aligned_text=aligned_text)
                self._touch_instances(oc, la[0], la[1])
                _dbg('owner_bind', self.t, 'owner', owner, 'la', la)
            return
        nc = self.next_cid
        self.next_cid += 1
        code = None
        for bcid, b in self.core.bindings().items():
            if b['members'] & members:
                code = b['code']
                break
        self.concepts[nc] = {
            'cluster_ids': set(members), 'sig': sig, 'raw': raw,
            'code': code, 'born': self.t, 'last_active': self.t,
            'vis_channel': self._vis_channel_of_members(members, la[0], la[1]),
            'status': 'new', 'name': None, 'attrs': {}, 'relations': {},
            'instances': {}}
        self._touch_instances(self.concepts[nc], la[0], la[1])
        _dbg('new', self.t, 'cid', nc, 'la', la,
             'owner_was', self._identity_owner(la[0], la[1], None))

    # ------------------------------------------------------------------ #
    def _absorb_duplicate_identity(self):
        """身份唯一性硬约束：同一视觉身份（形状+颜色两维齐等）只许存在一个锚点。

        成因：新建锚点时若两个概念都还没确立 attrs，`_identity_of` 回落到签名主导
        判身份；签名主导可能被当期混入的异色残留顶翻，导致同身份先后各新建一个
        锚点。之后 attrs 确立、两边同身份，就成了重复登记。实测场景：单对象复现
        帧带注视微动时 L0 通道交错，通路匹配失败 → 新建，账本出现同色双锚点。

        判据是身份标签相等（attrs 两维齐等，硬唯一），不是向量距离/统计聚类；
        这是账本身份整理：成员脉冲群体与中心硬连接零改动。
        """
        groups = {}
        for cid, oc in self.concepts.items():
            oa = oc.get('attrs') or {}
            sh, co = oa.get('vision_shape'), oa.get('vision_color')
            if sh is None or co is None:
                continue
            groups.setdefault((sh, co), []).append(cid)
        merged = []
        for key, cids in groups.items():
            if len(cids) < 2:
                continue
            cids.sort(key=lambda c: (self.concepts[c].get('born', 0), c))
            keep = cids[0]
            a = self.concepts[keep]
            for cid_b in cids[1:]:
                b = self.concepts[cid_b]
                a['cluster_ids'] |= b['cluster_ids']
                self._blend_into(a, b['sig'], b['raw'])
                self._inherit_text_ltm(a, b)
                # 保留两者中更晚的真实激活时间（都来自真实输入归属，不是伪造），
                # 保证复现选择性判据仍成立。
                a['last_active'] = max(a.get('last_active', -1), b.get('last_active', -1))
                del self.concepts[cid_b]
                merged.append((keep, cid_b))
                _dbg('id_dedup', self.t, keep, '<-', cid_b, key)
        return merged

    # ------------------------------------------------------------------ #
    def form_concepts(self):
        """周期：集群 → 签名 → 已知/新概念 判定与更新（真实状态驱动）。"""
        self._adapt_threshold()   # 件 B：新奇阈值随后继覆盖/迹分布 EMA 自调
        for cid, cl in self.core.clusters().items():
            members = cl['members']
            if len(members) < 3:
                continue
            sig, raw, w_anchor = self._signature_of(members)
            if not sig:
                continue
            # 证据量闸：归一化签名会把极弱残留共现放大成“满格身份”，若拿它参与
            # 归属/改判，弱碎片就会顶翻主锚点标签。低于原始证据下限的簇本周期
            # 不参与概念归属（随集群自然老化），等真实输入把证据抬起来再判。
            # 按视觉证据充足与否分流：视觉证据充足→过闸（原行为）；视觉证据弱但非零
            # →维持原闸挡住弱视觉碎片（原行为）；完全无视觉证据的纯非视觉簇（纯听觉/
            # 纯文本）原实现被一律跳过、永远无法独立形成概念（实测纯听觉概念数=0），
            # 新增“凭自身模态证据过闸”通道，让非视觉模态可独立形成概念。
            vis_ev = sum((raw.get('vision') or {}).values())
            if vis_ev < self.raw_new_min:
                if vis_ev > 0:
                    continue
                other_ev = max((sum((raw.get(_m) or {}).values()) for _m in ('audio', 'text')),
                               default=0.0)
                if other_ev < self.raw_new_min:
                    continue
            # 防污染闸：无任何视觉证据的碎片（例如只剩音频/时序标签的静默残留簇）
            # 不得并入已有视觉身份的概念。视觉身份是对象主锚点，被无视觉证据的
            # 碎片反复并入会把主锚点标签拖走（长静默后再暴露实测出现同身份重复、
            # 旧锚点被改判）。这类碎片本周期不参与概念归属，随集群自然老化。
            if not (sig.get('vision') or {}):
                if any((self._dominant_labels(oc['sig'])[0] is not None
                        or self._dominant_labels(oc['sig'])[1] is not None)
                       for oc in self.concepts.values()):
                    continue
            # 词-对象时序对齐闸（资格迹对齐的账本实现）：词只跟着它当拍看到的那张脸走。
            # 为什么需要：词每 3 拍才出现一次，概念形成周期 5 拍，纯靠近窗共现，
            # 词会被绑到时间上相邻的另一个对象的概念上。身份数一大，相邻对象变多，
            # 错绑概率上升——实测 320 词规模"看词说形状"从 91% 掉到 55%，而概念
            # 形成与复现仍 94~96%，说明掉的正是词的归属，不是对象身份。
            # 判据只用同拍共现事实（w_anchor：词出现那一拍的视觉身份标签），
            # 不含任何统计相似度；只动事件账本 raw/sig，不写权重、不动主链。
            aligned_text = set()
            if self.text_align and (raw.get('text') or {}):
                dl = self._dominant_labels(sig)
                sh_d, co_d = dl[0], dl[1]
                for tag in list(raw['text'].keys()):
                    seen = w_anchor.get(tag)
                    if not seen:
                        continue
                    if ((sh_d is not None and sh_d not in seen)
                            or (co_d is not None and co_d not in seen)):
                        raw['text'].pop(tag, None)
                        (sig.get('text') or {}).pop(tag, None)
                    elif self.text_corrective:
                        aligned_text.add(tag)
            # 同拍多对象拆分：近窗内“同一拍 ≥2 个不同身份的 vision 事件与该簇共现”
            # 时，把混合簇签名按视觉身份拆成独立子签名，各自走归属/新建——同场不同
            # 对象各自成概念（共享簇可，身份须分开）。单对象课程每拍至多 1 个 vision
            # 对象，pairs 为空 → 走原路径，行为零变化。判据为脉冲事件同拍共现结构。
            pairs = self._vision_identity_pairs_near(members)
            if len(pairs) >= 2:
                for (sh, co) in sorted(pairs):
                    ss, rr = self._sub_signature(sig, raw, sh, co)
                    if ss.get('vision'):
                        self._assign_concept(members, ss, rr, aligned_text=aligned_text)
            else:
                # 同拍多声源拆分（纯听觉簇专用）：和弦/双声源同帧时一个簇的签名
                # 会把两个 pitch 混在一起，`_dominant_pitch` 只取主导，后一个声源
                # 永不成锚（实测 300+900Hz 双音只形成 low 一个概念）。这里按
                # 同拍共现的音频身份把混合簇拆成子签名各自归属/新建。
                apairs = (self._audio_identity_pairs_near(members)
                          if not (sig.get('vision') or {}) else set())
                if len(apairs) >= 2:
                    for p in sorted(apairs):
                        ss, rr = self._sub_signature_audio(sig, raw, p)
                        if ss.get('audio'):
                            self._assign_concept(members, ss, rr, aligned_text=aligned_text)
                else:
                    self._assign_concept(members, sig, raw, aligned_text=aligned_text)
        # 原始证据持久衰减（防旧证据永久锁死）+ 签名逐拍衰减
        for oc in self.concepts.values():
            for mod in oc['raw']:
                for tag in oc['raw'][mod]:
                    oc['raw'][mod][tag] *= self.raw_decay
            for mod in oc['sig']:
                for tag in oc['sig'][mod]:
                    oc['sig'][mod][tag] *= self.sig_decay
        self._classify_all()
        self._active_cache = None      # 活跃值刚重算：作废当拍缓存
        self._active_t = -1
        self._extract_attributes_all()
        self._absorb_duplicate_identity()
        self._extract_relations_all()
        return list(self.concepts.keys())

    # ------------------------------------------------------------------ #
    def _arbitrate_text_ownership(self):
        """文本标签归属裁决：同一个词只归一个概念（原始证据最高者）。

        为什么需要：`sig['text']` 是事件账本（词字符串直接当标签，不经过 L0 槽），
        身份数一大，同一个词会在多个概念的 raw 里留残值，`recall_by('text', 词)`
        就把词召回到错概念上——实测 320 词规模下"看词说形状"从 91% 掉到 55%，
        而概念/复现仍 94~96%，说明掉的正是词这一条通路。

        裁决口径（与用户"名字污染"论点一致：共享可以，关键要能分开）：
        - 只动事件账本 sig/raw 里的 text 标签，不碰任何突触权重、不动 LIF/STDP；
        - 同一词在多个概念都有证据时，保留 raw 最大者，其余概念剔除该词；
        - raw 相等（极少）时保留 cid 小者，保证裁决确定性、可复现。
        返回剔除条数（可观测，不是静默操作）。
        """
        owner = {}
        for cid, oc in self.concepts.items():
            txt = (oc.get('raw') or {}).get('text') or {}
            for tag, v in txt.items():
                cur = owner.get(tag)
                if cur is None or v > cur[1] or (v == cur[1] and cid < cur[0]):
                    owner[tag] = (cid, v)
        if not owner:
            return 0
        dropped = 0
        for cid, oc in self.concepts.items():
            raw = oc.get('raw') or {}
            txt = raw.get('text') or {}
            sig = oc.get('sig') or {}
            stxt = sig.get('text') or {}
            for tag in list(txt.keys()):
                own = owner.get(tag)
                if own is None or own[0] == cid:
                    continue
                txt.pop(tag, None)
                stxt.pop(tag, None)
                dropped += 1
        return dropped

    # ------------------------------------------------------------------ #
    def _classify_all(self):
        """概念状态判定：当前刺激 / 已知 / 新 / 冲突证据。"""
        # 活跃的身份区分门控：概念簇高重叠（共享成员）时，单一对象复现会经共享簇
        # 发放把所有共享概念一起带活跃（active_concepts 串扰）。但“共享后能否分开”
        # 的真实判据是活跃能否落到当前身份上。这里用当前窗视觉身份标签（形状/颜色，
        # 来自脉冲事件，标签在事件层）做软门控：身份与当前输入不匹配的共享概念活跃
        # 压低，匹配的保持。无视觉输入（静默/纯听觉）时不门控，退化为簇发放本身。
        # 不改深层动力学、不改归属/学习，仅校正活跃读出的身份选择性。
        vtags = set()
        atags = set()
        for e in self.step_events:
            if e.get('t') != self.t:
                continue
            if e.get('modality') == 'vision':
                for tg in e.get('tags', []):
                    if isinstance(tg, str):
                        vtags.add(tg)
            elif e.get('modality') == 'audio':
                for tg in e.get('tags', []):
                    if self._is_pitch_tag(tg):
                        atags.add(tg)
        # 分维度门控：当前拍出现了某维度（形状/颜色）才对该维度判定，避免某拍
        # 标签不全时误压正确概念。身份里已定义且当前拍该维度存在、却不在当前标签
        # 集合中 → 身份不匹配，活跃清零（共享簇串扰的选择性抑制）。
        has_color = any(tg.startswith('color_') for tg in vtags)
        has_shape = any(not tg.startswith('color_') for tg in vtags)
        has_id = bool(vtags)
        id_gate = getattr(self, 'active_id_gate', 0.0)
        # 同码倒排：旧路径先扫全表再用 code 过滤；新路径只去掉本来就会被
        # 内层 if 拒绝的项。组内保持概念插入顺序，冲突写入次序不变。
        code_groups = {}
        if self.maintenance_index:
            for cid0, oc0 in self.concepts.items():
                code0 = oc0.get('code')
                if code0 is not None:
                    code_groups.setdefault(code0, []).append(cid0)
        activity_cache = {}
        self.last_conflict_candidates = 0
        for cid, oc in self.concepts.items():
            ids_key = frozenset(oc['cluster_ids'])
            if ids_key not in activity_cache:
                activity_cache[ids_key] = self.core.neuron_activity(
                    list(oc['cluster_ids']), self.active_window)
            active = activity_cache[ids_key]
            if has_id and active > 0.0:
                sh, co = self._identity_of(oc)
                mismatch = False
                if has_shape and sh is not None and sh not in vtags:
                    mismatch = True
                if has_color and co is not None and co not in vtags:
                    mismatch = True
                if mismatch:
                    active = active * id_gate
            elif atags and active > 0.0:
                # 纯听觉场景（当前拍无视觉身份标签）：按音频身份门控。当前拍音档与
                # 概念已确立音频身份（attrs['audio']）不匹配的共享听觉概念活跃压低，
                # 匹配的保持——让“共享后按音高分开”。视觉场景走上面的视觉门控。
                ap = oc.get('attrs', {}).get('audio')
                if ap is not None and ap not in atags:
                    active = active * id_gate
            oc['active'] = float(active)
            if active > 0.05:
                oc['status'] = 'current_stimulus'
            elif oc['status'] in ('new',) and self.t - oc['born'] < self.active_window * 2:
                oc['status'] = 'new'
            elif oc['status'] == 'conflict':
                oc['status'] = 'conflict'
            else:
                oc['status'] = 'known'
            # 冲突证据：与同名/同码概念的签名距离超阈。无 code 的概念在旧路径
            # 也不会进入内层判据，新路径直接给空候选集。
            code = oc.get('code')
            if self.maintenance_index:
                other_iter = ((oid, self.concepts[oid]) for oid in
                              (code_groups.get(code, ()) if code is not None else ()))
            else:
                other_iter = self.concepts.items()
            for ocid, other in other_iter:
                if ocid == cid:
                    continue
                self.last_conflict_candidates += 1
                if code is not None and other.get('code') == code:
                    # 同码但视觉身份互斥 = 同场不同对象共享簇（共享表征正常），
                    # 不是“同一对象的签名漂移”，不判冲突；冲突仅对同一对象而言。
                    if self._sig_exclusive(oc['sig'], other):
                        continue
                    if self._sig_distance(oc['sig'], other['sig']) > self.conflict_thresh:
                        oc['status'] = 'conflict'

    # ------------------------------------------------------------------ #
    def _extract_attributes_all(self):
        """属性提取：签名相对占比定标签，**已确立的视觉身份一旦锚定即保持**（对象恒常）。

        两个缺陷同时在此封堵：
        1) 原实现用逐周期衰减的归一化签名 + 绝对阈值 `new_sig_min`：长静默后签名
           整体衰减到阈值以下，身份属性整体消失，复现时按“无身份碎片”重建新锚，
           造成同身份重复概念与旧锚点改判。改为**相对占比**判据，整体衰减不影响。
        2) 身份字段一旦写入不再被后续弱证据覆盖（形状/颜色属对象身份，非可变属性），
           只有原本缺失时才补写；音频/文本属可变属性，按占比正常更新。
        """
        for cid, oc in self.concepts.items():
            prev = dict(oc.get('attrs', {}))
            attrs = {}
            sig = oc.get('sig', {})
            for mod in ('audio', 'text'):
                if mod == 'audio':
                    # 音频主导属性只取音高档位：音色标签权重（timbre_weight）与音高
                    # 同量级，若按全表 argmax，音色会把 attrs['audio'] 写成
                    # 'timbre_rich' 这类无档位值的伪身份（实测 B 段碎片概念出现
                    # ('timbre_rich','rich')）。音高才是纯听觉概念的身份锚。
                    dp = self._dominant_pitch(sig)
                    if dp is not None:
                        attrs['audio'] = dp
                    continue
                d = sig.get(mod, {})
                if mod == 'text':
                    # 名字看原始同拍共现证据，不看模态内归一化占比。
                    # 早期错名的 sig 可能长期停在高位；新名反复对齐后 raw 已明显
                    # 更强，若仍按 sig argmax 就永远翻不了名。raw 同样来自事件账本，
                    # 不是外部标签，也不引入统计匹配。
                    d = (oc.get('raw', {}).get('text') or {}) or d
                if d:
                    dom = max(d.items(), key=lambda kv: kv[1])
                    # 文本长期名的巩固阈与对象原始证据阈一致；音频仍用签名阈。
                    thr = self.raw_new_min if mod == 'text' else self.new_sig_min
                    if dom[1] >= thr:
                        attrs[mod] = dom[0]
            # 名字是已巩固的长期属性，不是每拍都重新出现的当前刺激。
            # sig/raw 可随时间衰减，已立名不能因为后续课程没有重读这个词就被擦掉；
            # 若新名通过同拍对齐并积累到 raw_new_min，上面的 dominant 已会翻名。
            if 'text' not in attrs and 'text' in prev:
                attrs['text'] = prev['text']
            if 'text' in attrs:
                token = attrs['text']
                ev = float((oc.get('raw', {}).get('text') or {}).get(token, 0.0))
                old_ltm = oc.get('text_consolidated') or {}
                old_strength = (float(old_ltm.get('strength', 0.0))
                                if old_ltm.get('token') == token else 0.0)
                oc['text_consolidated'] = {
                    'token': token, 'strength': max(ev, old_strength)}
            # 音色档位（独立于音高，二者共同构成纯听觉身份）
            tb = self._dominant_timbre(sig)
            if tb is not None:
                attrs['timbre'] = tb
            # 视觉：形状标签与颜色标签分列（避免单主导标签互相淹没）
            vis = sig.get('vision', {})
            shape = max(((t, v) for t, v in vis.items() if self._is_shape_tag(t)),
                        key=lambda kv: kv[1], default=(None, 0.0))
            color = max(((t, v) for t, v in vis.items() if t.startswith('color_')),
                        key=lambda kv: kv[1], default=(None, 0.0))
            if shape[0] is not None and shape[1] >= self.new_sig_min:
                attrs['vision_shape'] = shape[0]
                attrs['vision'] = shape[0]
            if color[0] is not None and color[1] >= self.new_sig_min:
                attrs['vision_color'] = color[0]
            # ---- 身份恒常：已锚定的视觉身份不被衰减/弱证据擦除或被改写 ----
            for key in ('vision_shape', 'vision_color'):
                if key not in attrs and key in prev:
                    attrs[key] = prev[key]
            if 'vision' not in attrs and 'vision_shape' in attrs:
                attrs['vision'] = attrs['vision_shape']
            elif 'vision' not in attrs and 'vision' in prev:
                attrs['vision'] = prev['vision']
            oc['attrs'] = attrs
            if (prev.get('vision_shape'), prev.get('vision_color')) != \
                    (attrs.get('vision_shape'), attrs.get('vision_color')):
                _dbg('attrs', self.t, 'cid', cid,
                     (prev.get('vision_shape'), prev.get('vision_color')), '->',
                     (attrs.get('vision_shape'), attrs.get('vision_color')),
                     'sig_vis', dict(sorted((sig.get('vision') or {}).items(),
                                            key=lambda kv: -kv[1])[:5]))
            # 命名：文本原始共现强度主导 token（过滤功能词；持久强度打破平局）
            txt = oc.get('raw', {}).get('text', {})
            stop = {'this', 'the', 'is', 'which', 'object', 'matches', 'sound', 'a', 'an'}
            content = {t: v for t, v in txt.items() if t not in stop}
            if content:
                name_tag = max(content.items(), key=lambda kv: kv[1])[0]
                oc['name'] = name_tag

    # ------------------------------------------------------------------ #
    def spatial_query(self, kind, cid=None):
        """空间关系查询（开放域语义的空间理解读出）：基于概念真实质心 vis_channel，
        证据来自脉冲共现派生的真实空间位置（非统计聚类/向量距离）。挂在概念账本。
        kind: 'leftmost'/'rightmost'/'left_of'/'right_of'(配合 cid)。返回概念身份(形状,颜色)。"""
        vis = [(c, oc) for c, oc in self.concepts.items()
               if oc.get('vis_channel') is not None and self._identity_of(oc)[0] is not None]
        if not vis:
            return None
        if kind == 'leftmost':
            return self._identity_of(min(vis, key=lambda p: p[1]['vis_channel'])[1])
        if kind == 'rightmost':
            return self._identity_of(max(vis, key=lambda p: p[1]['vis_channel'])[1])
        if kind in ('left_of', 'right_of') and cid is not None:
            base = self.concepts.get(cid, {}).get('vis_channel')
            if base is None:
                return None
            others = [(c, oc) for c, oc in vis if c != cid]
            if kind == 'left_of':
                cand = [p for p in others if p[1]['vis_channel'] < base]
                return self._identity_of(max(cand, key=lambda p: p[1]['vis_channel'])[1]) if cand else None
            cand = [p for p in others if p[1]['vis_channel'] > base]
            return self._identity_of(min(cand, key=lambda p: p[1]['vis_channel'])[1]) if cand else None
        return None

    # ------------------------------------------------------------------ #
    def _touch_instances(self, oc, shape, color):
        """记录该概念本拍出现的实例编号（同形状同颜色并存时区分“第几个”）。

        实例编号来自前端帧间最近邻追踪（perception.VisionEncoder._track_of），
        只做帧间延续，不参与身份/归并判据——身份仍是 (shape,color)，
        否则同一对象换个位置就会被判成新概念（破坏对象恒常）。
        """
        if shape is None or color is None:
            return
        insts = oc.setdefault('instances', {})
        for e in (self.step_events or []):
            if e.get('modality') != 'vision':
                continue
            tags = e.get('tags') or []
            if shape not in tags or color not in tags:
                continue
            tid = e.get('inst')
            if tid is None:
                continue
            insts[int(tid)] = self.t
        for k in [k for k, v in insts.items() if self.t - v > self.instance_keep]:
            del insts[k]

    def instance_count(self, cid, window=None):
        """该概念当前有几个实例在场（窗口内出现过的实例槽数量）。"""
        oc = self.concepts.get(cid)
        if not oc:
            return 0
        w = self.instance_keep if window is None else int(window)
        return sum(1 for v in (oc.get('instances') or {}).values() if self.t - v <= w)

    # ------------------------------------------------------------------ #
    # 开放域指代消解：把指代词/属性词解析到具体概念（事件派生 + 账本判据）
    # ------------------------------------------------------------------ #
    _REF_PRONOUNS = {'it', 'that', 'this', 'them', 'those', 'one', '它', '那个', '这个', '这些'}
    _SPATIAL_WORDS = {'left': 'leftmost', 'right': 'rightmost'}

    def _ref_score(self, cid, oc, context):
        """候选概念得分：最近真实激活 + 后继边强度 + 当前活跃度（全部脉冲派生）。"""
        la = oc.get('last_active', -1)
        recency = 1.0 / (1.0 + max(0, self.t - la))
        succ = 0.0
        if context is not None:
            succ = float((self.succ.get(int(context)) or {}).get(cid, 0.0))
            succ = max(succ, 0.5 * float((self.succ.get(cid) or {}).get(int(context), 0.0)))
        act = float(oc.get('active', 0.0))
        return recency + 0.5 * succ + 0.3 * min(1.0, act)

    def resolve_reference(self, token=None, context=None):
        """开放域指代消解 → (cid, confidence, reason)。

        三层判据，全部来自账本与脉冲事件，不用统计匹配/向量距离：
        1) 显式名称：token == 概念已学名称（文本共现派生的 name）→ 直接命中；
        2) 属性限定：token 是已确立的颜色/形状/音高档位标签 → 在该属性上筛选；
           空间词 left/right 走 vis_channel 真实空间位置；
        3) 无属性（"它/那个"）：候选池按 _ref_score 排序（最近激活 + 后继边 + 活跃度），
           margin 不足则降置信并标注 ambiguous。
        """
        tok = (token or '').strip().lower()
        pool = list(self.concepts.items())
        if not pool:
            return None, 0.0, 'no_concept'
        if tok and tok in self._SPATIAL_WORDS:
            kind = self._SPATIAL_WORDS[tok]
            hit = [c for c, oc in pool
                   if oc.get('vis_channel') is not None and self._identity_of(oc)[0] is not None]
            if not hit:
                return None, 0.0, 'no_spatial_target'
            pick = (min if kind == 'leftmost' else max)(
                hit, key=lambda c: self.concepts[c]['vis_channel'])
            return pick, 0.85, 'spatial'
        if tok and tok not in self._REF_PRONOUNS:
            named = [c for c, oc in pool if (oc.get('name') or '').lower() == tok]
            if len(named) == 1:
                return named[0], 0.9, 'name'
            for key in ('vision_color', 'vision_shape', 'audio'):
                sel = [c for c, oc in pool if (oc.get('attrs') or {}).get(key) == tok]
                if len(sel) == 1:
                    return sel[0], 0.85, 'attribute:%s' % key
                if len(sel) > 1:
                    pool = [(c, self.concepts[c]) for c in sel]
                    break
        scored = sorted(((self._ref_score(c, oc, context), c) for c, oc in pool),
                        key=lambda p: -p[0])
        if not scored:
            return None, 0.0, 'no_candidate'
        best_s, best_c = scored[0]
        second = scored[1][0] if len(scored) > 1 else 0.0
        margin = best_s - second
        conf = 0.5 + 0.4 * min(1.0, margin / max(1e-6, abs(best_s) + 1e-6))
        reason = 'pronoun' if (not tok or tok in self._REF_PRONOUNS) else 'fallback'
        if margin < 0.05:
            reason += ':ambiguous'
            conf = min(conf, 0.5)
        return best_c, round(conf, 3), reason

    # ------------------------------------------------------------------ #
    def _update_successor_trace(self, cur_active):
        """时序/因果后继配对：前件近窗内发放、随后发放的后件，抬升 succ 边。

        合规口径：边由事件先后发放时序派生（前件近窗发放→后件随后发放），不是向量距离、
        聚类或误差回灌；只记概念层共现账本，不写深层突触权重。
        每拍：先把本拍活跃作为后件，与仍有迹的前件配对；再把本拍活跃写入前件迹。
        """
        active = [c for c in cur_active if c in self.concepts]
        real_event = any(e.get('t') == self.t for e in self.step_events)
        if real_event:
            # 1) 后件配对（#710 条件化 + 转换门）：只有「上一拍活跃、本拍已退场」的概念
            #    才当前件，本拍新活跃的概念才当后件。
            #    原实现是「本拍活跃 × 所有仍有前件迹的概念」全配对，而前件迹按 0.90
            #    只衰减，几个概念在窗口内一起活跃过 → 账本迅速变成近似完全图（实测
            #    8 对象串行课里 8 个概念互相之间 20+ 条边强度 0.9+），链式检索等于
            #    随机挑一个，长链必跑偏。仅靠「排除同时活跃」还不够：A 段 8 拍结束后
            #    A 的迹还剩 0.43，到 C 段起点仍超阈，实测会额外长出 A→C 这类跳连边。
            #    只认紧邻上一拍的退场者，才把「先后」钉在真实事件边界上。
            cur_set = set(active)
            prev_set = set(getattr(self, '_prev_active', ()) or ())
            for q in cur_set:
                for p in prev_set:
                    if p == q or p in cur_set or p not in self.concepts:
                        continue
                    tr = self._succ_trace.get(p, 0.0)
                    if tr < self.succ_trace_min:
                        continue
                    row = self.succ.setdefault(p, {})
                    row[q] = min(1.0, row.get(q, 0.0) + self.succ_grow * tr)
            self._prev_active = tuple(cur_set)
            # 2) 前件迹指数衰减 + 本拍活跃抬升（作为下一步前件）
            for p in list(self._succ_trace):
                self._succ_trace[p] *= self.succ_trace_decay
                if self._succ_trace[p] < 0.02:
                    del self._succ_trace[p]
            for q in active:
                self._succ_trace[q] = min(1.0, self._succ_trace.get(q, 0.0) + 1.0)
        else:
            # 静默/纯内部推理：迹只衰减，不记新前件、不配对抬新边，防余温残留互相污染
            for p in list(self._succ_trace):
                self._succ_trace[p] *= self.succ_trace_decay
                if self._succ_trace[p] < 0.02:
                    del self._succ_trace[p]
        # 3) 后继边只在真实事件拍慢衰减（环境期遗忘/清理）；静默/纯推理拍冻结结构边，
        #    否则长链走到后续步数时边强度被逐拍磨到 floor 以下，链中途断掉。
        if real_event:
            for a in list(self.succ):
                if a not in self.concepts:
                    del self.succ[a]
                    continue
                row = self.succ[a]
                for b in list(row):
                    if b not in self.concepts:
                        del row[b]
                        continue
                    row[b] *= self.succ_edge_decay
                    if row[b] < self.succ_edge_min:
                        del row[b]
                if not row:
                    del self.succ[a]

    def _extract_relations_all(self):
        """关系提取：视觉空间相邻（通道序）+ 听觉时间先后。"""
        vis = [c for c in self.concepts.values() if 'vision' in c.get('attrs', {})]
        positions = [self._vision_channel_of(c) for c in vis]
        self.last_relation_candidates = 0
        if self.maintenance_index:
            # 旧双重循环的许多写入会被后续覆盖。对每个概念 k，最终值只取决于：
            # left_of：优先“k 右侧且通道更大”的最后 j；没有则取“k 左侧且通道>=”
            # 的最后 i。right_of：优先“k 右侧且通道<=”的最后 j；没有则取
            # “k 左侧且通道更小”的最后 i。这里只算最后一次有效写入，返回状态的
            # 每个键与旧路径一致，但不执行中间被覆盖的 O(C^2) 次赋值。
            prefix = [{}]
            for i, p in enumerate(positions):
                d = prefix[-1].copy()
                if p is not None:
                    d[p] = i
                prefix.append(d)
            suffix = [{} for _ in range(len(vis) + 1)]
            d = {}
            for i in range(len(vis) - 1, -1, -1):
                p = positions[i]
                if p is not None:
                    d = d.copy()
                    # 从右往左第一次见到的下标最大；后续更小下标不得覆盖。
                    if p not in d:
                        d[p] = i
                suffix[i] = d
            for k, a in enumerate(vis):
                pa = positions[k]
                if pa is None:
                    continue
                after = suffix[k + 1]
                before = prefix[k]
                left = [(j, p) for p, j in after.items()
                        if pa < p <= pa + self.relation_dist]
                if left:
                    j, _p = max(left)
                    a['relations']['left_of'] = vis[j].get('name', '?')
                else:
                    left = [(i, p) for p, i in before.items()
                            if pa <= p <= pa + self.relation_dist]
                    if left:
                        i, _p = max(left)
                        a['relations']['left_of'] = vis[i].get('name', '?')
                right = [(j, p) for p, j in after.items()
                         if pa - self.relation_dist <= p <= pa]
                if right:
                    j, _p = max(right)
                    a['relations']['right_of'] = vis[j].get('name', '?')
                else:
                    right = [(i, p) for p, i in before.items()
                             if pa - self.relation_dist <= p < pa]
                    if right:
                        i, _p = max(right)
                        a['relations']['right_of'] = vis[i].get('name', '?')
        else:
            for i, a in enumerate(vis):
                for b in vis[i + 1:]:
                    # 用签名通道主导距离近似空间（视觉标签含位置信息则直接比通道）
                    pa = positions[i]
                    pb = self._vision_channel_of(b)
                    if pa is None or pb is None:
                        continue
                    self.last_relation_candidates += 1
                    if abs(pa - pb) <= self.relation_dist:
                        if pa < pb:
                            a['relations']['left_of'] = b.get('name', '?')
                            b['relations']['right_of'] = a.get('name', '?')
                        else:
                            b['relations']['left_of'] = a.get('name', '?')
                            a['relations']['right_of'] = b.get('name', '?')
        # 时序/因果后继：succ 账本强度最大的后继身份（事件先后共现派生，非统计距离）
        for a, oc in self.concepts.items():
            row = self.succ.get(a)
            if row:
                # 清理指向已淘汰/已合并概念的残留边（概念删除后 succ 边不会自动撤销）
                for dead in [b for b in row if b not in self.concepts]:
                    del row[dead]
            if not row:
                oc['relations'].pop('succ', None)
                continue
            b = max(row, key=lambda k: row[k])
            oc['relations']['succ'] = self._identity_of(self.concepts[b])

    def _vis_channel_of_members(self, cluster_members, shape=None, color=None):
        """簇的真实空间位置：近窗内与该簇共现的 vision 事件 channel（质心 x 离散化，
        perception 207 行 chan=round(cx/(W-1)*(VIS_N-1))）按时效/强度加权均值。
        多对象同场时簇共享、事件混杂，须按概念身份过滤：事件的形状/颜色与概念身份
        冲突才跳过（事件缺某维度不跳过），只累积本对象质心，否则多对象会被平均到中间。"""
        l1_win = list(self.core.repr.l1_window)
        ev_by_step = {}
        for e in self.step_events:
            ev_by_step.setdefault(e['t'], []).append(e)
        n_steps = len(l1_win)
        num = 0.0
        den = 0.0
        for k in range(max(0, n_steps - self.form_period * 4), n_steps):
            fired = l1_win[k]
            if not (fired & cluster_members):
                continue
            step_t = self.t - (n_steps - 1 - k)
            age = max(0, self.t - step_t)
            w_age = self.sig_age_decay ** age
            for e in ev_by_step.get(step_t, []):
                if e['modality'] != 'vision' or e.get('channel') is None:
                    continue
                etags = e.get('tags', [])
                esh = next((tg for tg in etags if isinstance(tg, str) and not tg.startswith('color_')), None)
                eco = next((tg for tg in etags if isinstance(tg, str) and tg.startswith('color_')), None)
                if shape is not None and esh is not None and esh != shape:
                    continue
                if color is not None and eco is not None and eco != color:
                    continue
                w = e['intensity'] * w_age
                num += e['channel'] * w
                den += w
        return (num / den) if den > 0 else None

    def _vision_channel_of(self, oc):
        """概念真实空间通道：概念形成期累积的 vision 事件质心 channel 加权均值。
        旧实现用签名标签哈希 %24 是伪空间序，与真实左右无关；改用真实质心通道。"""
        vc = oc.get('vis_channel')
        if vc is not None:
            return int(round(vc))
        return None

    # ------------------------------------------------------------------ #
    def evidence_for(self, cid, modality, tags):
        """概念对某模态标签集合的关联证据（推理验证用，原始共现强度饱和映射）。"""
        oc = self.concepts.get(cid)
        if oc is None:
            return 0.0
        d = oc.get('raw', {}).get(modality, {})
        s = sum(d.get(t, 0.0) for t in tags)
        return s / (self.evidence_k + s)

    def recall(self, cid):
        """概念调用：集群 + 属性 + 实时活性（工作记忆/推理/输出读取）。"""
        oc = self.concepts.get(cid)
        if oc is None:
            return None
        ids = list(oc['cluster_ids'])
        return {
            'cid': cid, 'cluster_ids': ids,
            'activity': self.core.neuron_activity(ids, 5),
            'attrs': dict(oc['attrs']), 'name': oc.get('name'),
            'status': oc['status'], 'relations': dict(oc['relations']),
            'code': oc.get('code'),
        }

    def active_concepts(self):
        """当前处于刺激/已知活跃态的概念列表（按拍缓存）。

        `active_concepts` 在单拍内被门控、工作记忆、后继配对等多处调用，每次
        遍历全部概念；缓存到同一拍内复用。`_classify_all` 重算活跃后置
        `_active_t = -1` 使缓存失效，读到的仍是当拍最新值。
        """
        if self._active_t == self.t and self._active_cache is not None:
            return list(self._active_cache)
        out = []
        for cid, oc in self.concepts.items():
            if oc.get('active', 0.0) > 0.02 or oc['status'] == 'current_stimulus':
                out.append(cid)
        self._active_t = self.t
        self._active_cache = out
        return list(out)

    def conflict_concepts(self):
        return [c for c in self.concepts if self.concepts[c]['status'] == 'conflict']

    # ------------------------------------------------------------------ #
    def update(self, t, events):
        """每步接入事件近窗（含历史时间戳）并周期执行概念形成（真实状态驱动）。"""
        self.t = int(t)
        self.step_events = list(events)
        if self.t > 0 and (self.t + self.form_phase) % self.form_period == 0:
            self.form_concepts()
            # 文本归属裁决：同一词只归一个概念（避免词召回到错概念上）。
            # 只动事件账本，不动权重；每形成周期做一次，代价 O(概念数)。
            if self.text_arbitrate:
                self.text_arbitrate_dropped += self._arbitrate_text_ownership()
            # 同源回并：每 sibling_merge_period 个形成周期扫描一次，把碎裂到多概念的
            # 同一对象收回同一锚点；回并后重算属性，成员脉冲群体不动。
            if ((self.t + self.form_phase) // self.form_period) % self.sibling_merge_period == 0:
                self._merge_siblings()
                self._extract_attributes_all()
        # 回并冷却逐周期衰减（防同一对概念反复拆并）
        for oc in self.concepts.values():
            if oc.get('_merged_cooldown', 0) > 0:
                oc['_merged_cooldown'] -= 1
        # 时序/因果后继配对（每拍，不依赖形成周期）：前件近窗发放→后件随后发放，
        # 由事件时序派生 succ 边；非形成周期沿用当前活跃态做配对。
        self._update_successor_trace(self.active_concepts())
        return len(self.concepts)
