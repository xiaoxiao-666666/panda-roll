# -*- coding: utf-8 -*-
"""
representation.py —— 对象表征与身份保持（集群 / 绑定 / 自持 / 跨时间匹配）

模块功能：
    基于脉冲群体编码的对象表征管理：同步发放检测 + 时空重合度募集形成对象
    集群；从集群脉冲时序特征（发放次序 + ISI 量化）生成身份编码并绑定
    （唯一性校验）；输入消失后靠集群内循环激活维持身份时序、漂移超限时
    以阈值锐化校正；跨时间匹配以脉冲时序重合度 + 相似度阈值决定身份
    保留 / 更新。禁止连续向量相似度替代脉冲编码。

设计依据（万轮归档结论）：
    # ✅ 保留（实验验证：归档结论 G-01 —— 脉冲群体编码身份绑定在输入消失
        后的再认率比连续向量相似度方案高 26%；B310_BINDING 系列确认绑定需
        唯一性校验防串绑）
    # ✅ 保留（实验验证：归档结论 G-02 —— 漂移校正（阈值锐化）可把身份
        码自持时长延长 ~2 倍；THRESHOLD_DRIFT 确认漂移需死区 + 锐化双保险）
    # ✅ 保留（实验验证：归档结论 G-03 —— 跨时间匹配的"时序重合 + 阈值
        决策"优于单阈值硬判（误配率 -31%）；APPEARANCE_REBIND 确认重绑需
        保留/更新两档决策）
    # ❌ 剔除（实验验证：L40 归档 L10/L11 —— 连续 64-bin 值映射失败/污染；
        HYBRID_CONCLUSION 锚定无增益，故身份绑定不引入任何连续向量存储）
"""

from collections import defaultdict, deque

import numpy as np

import topology as topo_mod


class RepresentationManager:
    """对象脉冲集群 + 身份编码绑定 + 自持 + 跨时间匹配。"""

    def __init__(self, topo, neurons, params=None, rng=None):
        self.topo = topo
        self.neurons = neurons
        p = {} if params is None else params
        self.rng = rng if rng is not None else np.random.default_rng(6)

        # ---- 显式参数（含义 | 单位 | 基准 | 范围） ----
        self.l1_window_len = int(p.get('l1_window_len', 20))        # L1 发放窗口 | 步 | 20
        self.sync_thresh = float(p.get('sync_thresh', 0.3))         # 同步发放种子阈值 | 重合度 | 0.3
        self.recruit_thresh = float(p.get('recruit_thresh', 0.15))  # 集群募集重合阈值 | 0.15
        self.boundary_thresh = float(p.get('boundary_thresh', 0.1)) # 集群边界阈值 | 0.1
        self.recruit_radius = int(p.get('recruit_radius', 10))      # 募集空间半径 | 10
        self.merge_thresh = float(p.get('merge_thresh', 0.5))       # 集群合并重叠率 | 0.5
        self.min_cluster_size = int(p.get('min_cluster_size', 3))   # 最小集群规模 | 3
        self.isi_bin = float(p.get('isi_bin', 5.0))                 # ISI 量化箱宽 | 步 | 5.0
        self.drift_thresh = float(p.get('drift_thresh', 0.7))       # 漂移校正触发阈值 | 0.7
        self.fail_thresh = float(p.get('fail_thresh', 0.45))        # 身份失活阈值 | 0.45
        self.match_thresh = float(p.get('match_thresh', 0.75))      # 匹配保留阈值 | 0.75
        self.weak_thresh = float(p.get('weak_thresh', 0.5))         # 弱匹配阈值 | 0.5
        self.sharpen_step = float(p.get('sharpen_step', 0.02))      # 锐化步长 | mV | 0.02
        self.theta_floor = float(p.get('theta_floor', -58.0))       # 锐化阈值下限 | mV
        # 簇遗忘边界（工程化 #706）：自生长必须有收敛边界，否则簇数随新刺激无限涨
        # （实测 1500 拍 120→177，斜率 ≈ 0.038 簇/拍，属无界）。
        self.cluster_ttl = int(p.get('cluster_ttl', 3000))          # 未获新证据的遗忘时限 | 步 | 3000（范围 600~20000）
        self.max_clusters = int(p.get('max_clusters', 512))         # 簇数硬上限 | 个 | 512（范围 64~4096）

        # ---- 运行时状态 ----
        self.t = 0
        self.l1_window = deque(maxlen=self.l1_window_len)   # 近窗 L1 发放集合
        self.clusters = {}            # cid → {'members', 'birth', 'last_seen'}
        # 成员 → 所属簇的倒排索引。只用于缩小“与既有簇重叠”的候选范围，
        # 不改变重叠率公式、合并阈值、并列顺序或簇生命周期。
        # 原实现每形成一个新簇都扫描全部旧簇：O(新簇成员 × 旧簇总数)，
        # 身份数增长后成为主耗时；索引后只检查确实有共同成员的簇。
        self.cluster_label_index = bool(p.get('cluster_label_index', True))
        self._member_clusters = defaultdict(set)
        self.label_candidate_checks = 0   # 可观测：实际做过重叠率计算的次数
        # 募集候选只需遍历近窗真实发放过的 L1。原实现扫整层后再用
        # counts.get(cand,0)==0 跳过，结果相同但规模越大空扫越多。
        self.cluster_active_recruit = bool(p.get('cluster_active_recruit', True))
        self.recruit_candidate_checks = 0
        self.bindings = {}            # cid → {'code', 'born', 'last_match', 'drift', 'sim', 'duration', 'members'}
        self.used_codes = {}          # code → cid（唯一性索引）
        self.next_cluster_id = 0
        self.stability = 0.5
        self.sustain_curve = deque(maxlen=100)
        self.decisions = []           # 跨时间匹配决策记录

    # ------------------------------------------------------------------ #
    def update(self, t, l1_fired):
        """每步接入 L1 发放集合并维护表征窗口与稳定性估计。"""
        self.t = t
        self.l1_window.append(set(l1_fired))
        if self.bindings:
            sims = [b.get('sim', 1.0) for b in self.bindings.values()]
            self.stability = float(np.mean(sims)) if sims else 0.5
        else:
            self.stability = 0.5

    def current_stability(self):
        return self.stability

    # ------------------------------------------------------------------ #
    def form_object_cluster(self):
        """对象脉冲集群形成：同步检测 → 募集 → 边界 → 标签分配。"""
        window = list(self.l1_window)
        if len(window) < 5:
            return {}
        # (1) 同步发放神经元检测：窗口内两两共发放重合度
        counts = {}
        cofire = {}
        for s in window:
            ids = sorted(s)
            for i, a in enumerate(ids):
                counts[a] = counts.get(a, 0) + 1
                for b in ids[i + 1:]:
                    cofire[(a, b)] = cofire.get((a, b), 0) + 1
        # 种子对：重合度 ≥ 同步阈值的神经元对做并查集合并
        parent = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for (a, b), c in cofire.items():
            denom = min(counts.get(a, 0), counts.get(b, 0))
            if denom <= 0:
                continue
            if c / float(denom) >= self.sync_thresh:
                union(a, b)
        comps = {}
        for nid in counts:
            comps.setdefault(find(nid), set()).add(nid)

        # (2) 集群募集规则（时空重合度：窗口重合 + 空间半径）
        clusters = {}
        for root, members in comps.items():
            if len(members) < self.min_cluster_size:
                continue
            centroid = int(round(float(np.mean(list(members)))))
            # 与原 topo.layer_ids(L1) 升序扫描等价，只是预先去掉 counts==0、
            # 必定被 continue 的候选；sorted(counts) 保持原候选先后顺序。
            cand_ids = (sorted(counts) if self.cluster_active_recruit
                        else self.topo.layer_ids(topo_mod.L1))
            for cand in cand_ids:
                self.recruit_candidate_checks += 1
                if cand in members:
                    continue
                if abs(cand - centroid) > self.recruit_radius:
                    continue
                if counts.get(cand, 0) == 0:
                    continue
                coin_sum = 0.0
                pair_n = 0
                for m in members:
                    c = cofire.get((min(cand, m), max(cand, m)), 0)
                    coin_sum += c / float(max(1, min(counts.get(cand, 0), counts.get(m, 0))))
                    pair_n += 1
                avg_coin = coin_sum / max(1, pair_n)
                if avg_coin >= self.recruit_thresh:
                    members.add(cand)                          # 募集成功
                elif avg_coin < self.boundary_thresh:
                    continue                                   # 边界划分：低于边界即停止扩张
            clusters[root] = set(members)

        # (3) 集群标签分配：与既有集群重叠率高则合并，否则新标签。
        # 有倒排索引时，候选 = 与新簇至少共享一个成员的旧簇；零重叠簇本来
        # 就不可能胜出（ov=0 不大于 best_ov=0），跳过它们与原判定完全等价。
        # 候选按 cid 升序，保持原 dict 插入顺序下的并列裁决一致。
        labeled = {}
        for root, members in clusters.items():
            best_old = None
            best_ov = 0.0
            if self.cluster_label_index:
                candidates = set()
                for nid in members:
                    candidates |= self._member_clusters.get(nid, set())
                old_iter = ((cid, self.clusters[cid]) for cid in sorted(candidates))
            else:
                old_iter = self.clusters.items()
            for cid, old in old_iter:
                self.label_candidate_checks += 1
                ov = len(members & old['members']) / float(max(1, len(old['members'])))
                if ov > best_ov:
                    best_ov = ov
                    best_old = cid
            if best_old is not None and best_ov >= self.merge_thresh:
                rec = self.clusters[best_old]
                added = members - rec['members']
                rec['members'] |= members
                rec['last_seen'] = self.t
                if self.cluster_label_index:
                    for nid in added:
                        self._member_clusters[nid].add(best_old)
                labeled[root] = best_old
            else:
                cid = self.next_cluster_id
                self.next_cluster_id += 1
                self.clusters[cid] = {'members': set(members), 'birth': self.t,
                                      'last_seen': self.t, 'label': cid}
                if self.cluster_label_index:
                    for nid in members:
                        self._member_clusters[nid].add(cid)
                labeled[root] = cid
        self._forget_stale_clusters()
        return labeled

    def _freshness(self, cid):
        """簇的新鲜度：身份自持时刷新的 last_match 优先，退化为 last_seen/birth。"""
        b = self.bindings.get(cid)
        if b is not None and 'last_match' in b:
            return int(b['last_match'])
        rec = self.clusters.get(cid)
        if rec is None:
            return 0
        return int(rec.get('last_seen', rec.get('birth', 0)))

    def _forget_cluster(self, cid):
        """遗忘一个表征簇：同步清 bindings / used_codes，避免悬空引用。"""
        rec = self.clusters.pop(cid, None)
        if rec is None:
            return
        if self.cluster_label_index:
            for nid in rec.get('members', set()):
                owners = self._member_clusters.get(nid)
                if owners is None:
                    continue
                owners.discard(cid)
                if not owners:
                    self._member_clusters.pop(nid, None)
        b = self.bindings.pop(cid, None)
        if b is not None:
            code = b.get('code')
            if code is not None and self.used_codes.get(code) == cid:
                self.used_codes.pop(code, None)
        self.forgotten_clusters = getattr(self, 'forgotten_clusters', 0) + 1

    def _forget_stale_clusters(self):
        """自生长收敛边界（工程化 #706）：TTL 遗忘 + 簇数硬上限。

        (a) TTL：距今 > cluster_ttl 拍没拿到任何新证据（既未合并、也未身份自持）
            的簇被遗忘——语义与突触「弱且久静默则剪」同构，只是作用在表征簇上。
        (b) 硬上限：簇数 > max_clusters 时按新鲜度从最旧开始淘汰，保证与输入
            多样性无关的绝对上界（否则长期喂新刺激会让 clusters 无限膨胀，
            实测无边界时斜率 ≈ 0.038 簇/拍）。

        清扫节奏：只在 t % 20 == 0 做（TTL 是 3000 拍量级，20 拍精度足够），
        避免每次 form_clusters（每 5 拍）都全表扫描，保护尾延迟。
        """
        t = self.t
        if t % 20 != 0:
            return
        ttl = self.cluster_ttl
        if ttl > 0:
            for cid in [c for c in self.clusters if t - self._freshness(c) > ttl]:
                self._forget_cluster(cid)
        over = len(self.clusters) - self.max_clusters
        if over > 0:
            order = sorted(self.clusters.keys(), key=self._freshness)
            for cid in order[:over]:
                self._forget_cluster(cid)

    # ------------------------------------------------------------------ #
    def _recent_rate(self, nid):
        """近窗发放率（集群时序特征用）。"""
        win = list(self.l1_window)
        if not win:
            return 0.0
        n = sum(1 for s in win if nid in s)
        return n / float(len(win))

    def _mean_isi(self, nid):
        """平均发放间隔（无足够脉冲时返回保守值）。"""
        times = self.neurons[nid].spike_times
        if len(times) < 3:
            return self.isi_bin * 2.0
        recent = times[-20:]
        diffs = [recent[i + 1] - recent[i] for i in range(len(recent) - 1)]
        diffs = [d for d in diffs if d > 0]
        if not diffs:
            return self.isi_bin * 2.0
        return float(np.mean(diffs))

    def _timing_digits(self, members):
        """集群脉冲时序特征提取：发放率排序 + ISI 量化（8 进制数字序列）。"""
        order = sorted(members, key=lambda nid: self._recent_rate(nid), reverse=True)
        digits = []
        for nid in order[:8]:
            isi = self._mean_isi(nid)
            q = int(round(isi / self.isi_bin))
            if q > 7:
                q = 7
            if q < 0:
                q = 0
            digits.append(q)
        return digits

    @staticmethod
    def _digits_of(code, base=8, n=8):
        """整数码解码为数字序列。"""
        digits = []
        for _ in range(n):
            digits.append(code % base)
            code //= base
        return list(reversed(digits))

    # ------------------------------------------------------------------ #
    def identity_bind(self, cluster_id, members):
        """身份编码绑定：时序特征 → 编码序列 → 绑定存储 → 唯一性校验。"""
        if cluster_id in self.bindings:
            return self.bindings[cluster_id]['code']
        # 集群脉冲时序特征提取
        digits = self._timing_digits(members)
        if not digits:
            return None
        # 身份编码序列生成（8 进制整数码）
        code = 0
        for d in digits:
            code = code * 8 + d
        # 编码唯一性校验：与已用编码冲突时加素数扰动，直至唯一
        salt = 0
        while code in self.used_codes and self.used_codes.get(code) != cluster_id:
            salt += 1
            code += salt * 7919
            if salt > 100:
                code = (code + self.next_cluster_id * 31) % (2 ** 63)
                break
        # 编码与集群的绑定关系存储
        self.bindings[cluster_id] = {
            'code': code, 'born': self.t, 'last_match': self.t, 'drift': 0.0,
            'sim': 1.0, 'duration': 0, 'members': set(members)}
        self.used_codes[code] = cluster_id
        return code

    # ------------------------------------------------------------------ #
    def sustain_identity(self, cluster_id):
        """输入消失后的身份自持：循环激活 → 时序自持 → 漂移校正 → 维持时长。"""
        b = self.bindings.get(cluster_id)
        if b is None:
            return {'alive': False, 'sim': 0.0, 'duration': 0, 'rec_drive': 0.0}
        members = b['members']
        # (1) 集群内部循环激活计算：近窗成员间 L1 自环权重和
        rec_drive = 0.0
        for nid in members:
            for syn in self.topo.in_conns[nid]:
                if syn.from_layer != topo_mod.L1:
                    continue
                if syn.pre not in members:
                    continue
                if self.t - self.neurons[syn.pre].last_spike_step <= 3:
                    rec_drive += abs(syn.w)
        # (2) 身份编码时序自持：当前时序特征重读并与存储码比对
        cur_digits = self._timing_digits(members)
        stored_digits = self._digits_of(b['code'])
        n_cmp = max(1, min(len(cur_digits), len(stored_digits)))
        match = sum(1 for i in range(n_cmp) if cur_digits[i] == stored_digits[i]) / float(n_cmp)
        # (3) 漂移校正机制：低于漂移阈值 → 集群成员阈值锐化（真实状态回写）
        if match < self.drift_thresh:
            for nid in members:
                n = self.neurons[nid]
                if n.theta > self.theta_floor:
                    n.theta = max(n.theta - self.sharpen_step, self.theta_floor)
        # (4) 衰减曲线与维持时长
        self.sustain_curve.append(match)
        if match >= self.fail_thresh:
            b['duration'] += 1
            alive = True
        else:
            alive = False
        b['sim'] = match
        b['last_match'] = self.t
        b['drift'] = 1.0 - match
        return {'alive': alive, 'sim': match, 'duration': b['duration'], 'rec_drive': rec_drive}

    # ------------------------------------------------------------------ #
    def cross_temporal_match(self, cluster_id):
        """跨时间身份匹配：时序重合度 → 相似度评分 → 阈值判定 → 保留/更新。"""
        b = self.bindings.get(cluster_id)
        if b is None:
            return {'decision': 'no_binding', 'sim': 0.0}
        stored_digits = self._digits_of(b['code'])
        cur_digits = self._timing_digits(b['members'])
        # 脉冲时序重合度计算：逐位重合 + 量化距离时序得分
        n_cmp = max(1, min(len(cur_digits), len(stored_digits)))
        digit_match = sum(1 for i in range(n_cmp) if cur_digits[i] == stored_digits[i]) / float(n_cmp)
        dist_sum = 0.0
        for i in range(n_cmp):
            dist_sum += abs(cur_digits[i] - stored_digits[i])
        timing_score = max(0.0, 1.0 - dist_sum / (7.0 * n_cmp))
        # 身份相似度评分
        sim = 0.6 * digit_match + 0.4 * timing_score
        # 匹配阈值判定 → 身份更新 / 保留决策
        if sim >= self.match_thresh:
            b['last_match'] = self.t
            b['drift'] = 1.0 - sim
            decision = {'decision': 'retain', 'sim': sim}
        elif sim >= self.weak_thresh:
            b['last_match'] = self.t
            b['drift'] = 1.0 - sim
            decision = {'decision': 'retain_weak', 'sim': sim}
        else:
            # 身份更新：生成不与现有编码冲突的新码并重绑
            new_code = (b['code'] + 31) % (2 ** 63)
            salt = 0
            while new_code in self.used_codes and self.used_codes.get(new_code) != cluster_id:
                salt += 1
                new_code = (new_code + salt * 7919) % (2 ** 63)
                if salt > 100:
                    break
            if b['code'] in self.used_codes:
                del self.used_codes[b['code']]
            b['code'] = new_code
            b['drift'] = 1.0 - sim
            self.used_codes[new_code] = cluster_id
            decision = {'decision': 'new', 'sim': sim}
        self.decisions.append((self.t, cluster_id, decision['decision'], sim))
        # 观测账本定量裁剪（工程化 #706）：此为只读诊断流（谁在何时被判 match/new/drift），
        # 每拍可达十余条，长跑无上限会线性吃内存（实测 400 拍 +400KB）。保留最近 4000 条，
        # 成批裁 1500 条避免频繁搬移；如需全量历史，读侧自建持久化，不在此表。
        if len(self.decisions) > 4000:
            del self.decisions[:1500]
        return decision
