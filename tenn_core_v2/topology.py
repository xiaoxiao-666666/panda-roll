# -*- coding: utf-8 -*-
"""
topology.py —— 分层分区与接线拓扑（生长中枢 / 修剪 / 连接查询）

模块功能：
    定义 6 层分区（感知编码层 L0 / 核心表征层 L1 / 递归保持层 L2 / 门控层 L3 /
    重放巩固层 L4 / 输出层 L5）的神经元规模、类型配比、层间连接概率与延迟、
    初始权重分布；实现接线中枢的自主生长（活动相关性 → 生长概率 → 总量上限）
    与弱突触修剪（弱权重 + 长期静默双条件 → 最小连接兜底），以及按类型分类的
    连接查询。所有突触写入 / 删除均回写连接表，下一时刻网络真实读取。

设计依据（万轮归档结论）：
    # ✅ 保留（实验验证：归档结论 B-02 —— 按活动相关性生长的突触优于按
        频次累加生长；WIRING_ABLATION 建议"常用权重涨、不用衰减"的突触巩固）
    # ✅ 保留（实验验证：归档结论 B-03 —— 零利用突触可被安全撤除且不误剪
        在用突触（head0 误剪后精度 1.0→0.52），故修剪必须带静默计数与最小
        连接兜底）
    # ❌ 剔除（实验验证：WIRING_ABLATION —— 全连/活跃采样/功能选择三种接线
        无功能差异，接线精度不是瓶颈；因此不做"按语义功能选接线"的复杂选路，
        保留概率生长 + 静默修剪的最小闭环）
    # ✅ 保留（实验验证：归档结论 B-01 —— 层间异构延迟（1~3 拍）支持再入
        延迟对齐，消除瞬时反馈振荡）
"""

import math
from collections import deque

import numpy as np

# ---- 层编号常量 ----
L0 = 0   # 感知编码层
L1 = 1   # 核心表征层
L2 = 2   # 递归保持层
L3 = 3   # 门控层
L4 = 4   # 重放巩固层
L5 = 5   # 输出层

LAYER_NAMES = ['感知编码层', '核心表征层', '递归保持层', '门控层', '重放巩固层', '输出层']


class Synapse:
    """突触记录：权重 / 延迟 / 类型 / 静默账本 / 在途脉冲队列。

    层对权重账本（pair_w_sum/pair_n）随权重写入、生长、修剪**增量维护**：
    写入方在改完 `w` 后调用 `topo.note_w_change(syn, old_w)`。不用 property 拦截，
    因为传播热路径每拍要读上万次 `syn.w`，属性访问开销会吃掉账本收益。
    """

    __slots__ = ('pre', 'post', 'w', 'delay', 'stype', 'from_layer', 'to_layer',
                 'key', 'born', 'last_active', 'silent_count', 'queue', 'topo')

    def __init__(self):
        self.pre = -1
        self.post = -1
        self.w = 0.0
        self.delay = 1
        self.stype = 'E'        # 'E' 兴奋 / 'I' 抑制（由突触前神经元类型决定）
        self.from_layer = -1
        self.to_layer = -1
        self.key = (-1, -1)
        self.born = 0           # 诞生时间步
        self.last_active = 0    # 最近一次释放时刻
        self.silent_count = 0   # 连续静默计数
        self.queue = deque()    # 在途脉冲剩余延迟队列
        self.topo = None        # 所属拓扑（层对权重账本的宿主）


class NetworkTopology:
    """6 层分区拓扑 + 接线中枢（生长 / 修剪）+ 连接查询。"""

    def __init__(self, params=None, rng=None):
        p = {} if params is None else params
        self.rng = rng if rng is not None else np.random.default_rng(1)

        # ---- 6 层分区：神经元规模 / 类型配比 / ID 范围 ----
        self.layer_names = list(LAYER_NAMES)
        self.layer_size = [int(x) for x in p.get('layer_sizes', [48, 64, 32, 24, 32, 12])]
        self.e_ratio = [float(x) for x in p.get('e_ratios', [1.0, 0.8, 0.8, 1.0, 0.8, 1.0])]
        self.layer_start = []
        acc = 0
        for s in self.layer_size:
            self.layer_start.append(acc)
            acc += s
        self.total_neurons = acc
        self.neuron_layer_of = []
        self.neuron_types = []
        for lay in range(6):
            n_exc = int(round(self.layer_size[lay] * self.e_ratio[lay]))
            for i in range(self.layer_size[lay]):
                self.neuron_layer_of.append(lay)
                self.neuron_types.append('E' if i < n_exc else 'I')

        # ---- 层间连接概率矩阵 / 延迟拍数 / 初始权重分布 ----
        self.conn_prob = dict(p.get('conn_prob', {
            (0, 1): 0.22, (1, 1): 0.10, (1, 2): 0.18, (2, 1): 0.12, (2, 2): 0.10,
            (1, 3): 0.16, (3, 5): 0.25, (1, 5): 0.10, (1, 4): 0.14, (4, 4): 0.10,
            (4, 2): 0.08}))
        self.conn_delay = dict(p.get('conn_delay', {
            (0, 1): 1, (1, 1): 1, (1, 2): 2, (2, 1): 2, (2, 2): 1,
            (1, 3): 1, (3, 5): 1, (1, 5): 2, (1, 4): 1, (4, 4): 1, (4, 2): 2}))
        self.w_range = dict(p.get('w_range', {
            (0, 1): (0.4, 0.8), (1, 1): (0.08, 0.2), (1, 2): (0.2, 0.45),
            (2, 1): (0.1, 0.3), (2, 2): (0.08, 0.2), (1, 3): (0.2, 0.5),
            (3, 5): (0.3, 0.7), (1, 5): (0.15, 0.4), (1, 4): (0.2, 0.5),
            (4, 4): (0.1, 0.25), (4, 2): (0.1, 0.3)}))

        # ---- 接线中枢参数（生长阈值 / 修剪阈值 / 子耦合距离） ----
        self.grow_thresh = float(p.get('grow_thresh', 0.4))      # 生长相关性阈值 | 重合度 | 0.4
        self.grow_temp = float(p.get('grow_temp', 0.08))        # 生长概率温度 | 0.08
        self.grow_w_lo = float(p.get('grow_w_lo', 0.05))        # 新生突触权重下限 | mV
        self.grow_w_hi = float(p.get('grow_w_hi', 0.15))        # 新生突触权重上限 | mV
        self.sub_couple_dist = int(p.get('sub_couple_dist', 24))  # 子耦合空间距离半径 | 24
        self.max_total_conn = int(p.get('max_total_conn', 4000))  # 连接总数上限 | 4000
        self.min_in_conn = int(p.get('min_in_conn', 2))           # 每神经元最小输入数（兜底）
        self.min_out_conn = int(p.get('min_out_conn', 1))         # 每神经元最小输出数（兜底）
        self.prune_thresh = float(p.get('prune_thresh', 0.05))    # 弱突触权重阈值 | mV | 0.05
        self.prune_silent_limit = int(p.get('prune_silent_limit', 200))  # 长期静默判定 | 步
        self.prune_weak_grace = int(p.get('prune_weak_grace', 60))      # 弱突触静默宽限 | 步
        self.grow_mask = set(p.get('grow_mask', [(1, 1), (2, 2), (2, 1), (4, 4)]))  # 允许生长的层对
        self.recruit_gain = float(p.get('recruit_gain', 1.0))  # 判别维反向募集增益 | 0=关
        self.i_weight_scale = float(p.get('i_weight_scale', 0.5))  # 抑制突触权重缩放 | 0.5

        # ---- 连接表 ----
        self.registry = []                # 全部突触（顺序账本）
        self.in_conns = [[] for _ in range(self.total_neurons)]
        self.out_conns = [[] for _ in range(self.total_neurons)]
        self.adjacency = set()            # (pre, post) 存在性索引
        self.synapse_map = {}             # key -> Synapse
        self.clock = 0                    # 拓扑时钟（静默账本 / 诞生戳）
        # 层对权重账本（增量维护）：(from_layer,to_layer) -> |w| 之和 / 条数。
        # 通路能量需要每层的平均权重；原实现每拍全扫突触，工程化后改为随
        # 权重写入 / 生长 / 修剪增量更新，读时 O(层对数)。
        self.pair_w_sum = {}
        self.pair_n = {}
        # 连接变更纪元：每次生长/修剪自增。上层（概念层后继集缓存等）用它做
        # 失效版本号——比"按突触条数"更准（条数不变但边换了也能正确失效），
        # 也比按拍失效更省（生长/修剪是周期任务，缓存可存活整个周期）。
        self.conn_epoch = 0
        self.silence_batch = int(p.get('silence_batch', 8))   # 静默账本批更新粒度 | 拍 | 8 | [1, 32]
        self._silence_acc = 0

        # ---- 初始随机接线 ----
        self._init_wiring()

    # ------------------------------------------------------------------ #
    def _init_wiring(self):
        """按连接概率矩阵建立初始连接：权重按类型 / 层对分布，延迟按层对配置。

        总量上限检查（#605 记录缝隙的纠错）：接线达到 max_total_conn 即停。"""
        for (fl, tl), prob in self.conn_prob.items():
            if fl == tl:
                pre_pool = self.layer_ids(fl)
                post_pool = self.layer_ids(tl)
            else:
                pre_pool = self.layer_ids(fl)
                post_pool = self.layer_ids(tl)
            w_lo, w_hi = self.w_range.get((fl, tl), (0.2, 0.5))
            base_delay = self.conn_delay.get((fl, tl), 1)
            for pre in pre_pool:
                for post in post_pool:
                    if len(self.registry) >= self.max_total_conn:
                        return
                    if pre == post:
                        continue
                    if (pre, post) in self.adjacency:
                        continue
                    if self.rng.random() >= prob:
                        continue
                    w = self.rng.uniform(w_lo, w_hi)
                    if self.neuron_types[pre] == 'I':
                        w = -w * self.i_weight_scale         # 抑制型突触权重为负（独立缩放）
                    delay = base_delay + int(self.rng.integers(0, 2))
                    self.add_synapse(pre, post, w, delay)

    # ------------------------------------------------------------------ #
    def add_synapse(self, pre, post, w, delay):
        """新增突触并同步更新全部连接表（存在性 / 输入 / 输出 / 账本）。"""
        key = (int(pre), int(post))
        if key in self.adjacency:
            return None
        s = Synapse()
        s.pre = int(pre)
        s.post = int(post)
        s.topo = self
        s.delay = max(1, int(delay))
        s.stype = self.neuron_types[pre]
        s.from_layer = self.neuron_layer_of[pre]
        s.to_layer = self.neuron_layer_of[post]
        s.key = key
        s.born = self.clock
        s.last_active = self.clock
        s.silent_count = 0
        s.w = float(w)
        # 层对账本：先登记条数，再累加初始权重
        pk = (s.from_layer, s.to_layer)
        self.pair_n[pk] = self.pair_n.get(pk, 0) + 1
        self.pair_w_sum[pk] = self.pair_w_sum.get(pk, 0.0) + abs(s.w)
        self.adjacency.add(key)
        self.registry.append(s)
        self.in_conns[s.post].append(s)
        self.out_conns[s.pre].append(s)
        self.synapse_map[key] = s
        self.conn_epoch += 1
        return s

    def _remove_synapse(self, s):
        """删除突触并同步更新全部连接表。"""
        self.registry.remove(s)
        self.adjacency.discard(s.key)
        self.synapse_map.pop(s.key, None)
        if s in self.in_conns[s.post]:
            self.in_conns[s.post].remove(s)
        if s in self.out_conns[s.pre]:
            self.out_conns[s.pre].remove(s)
        pk = (s.from_layer, s.to_layer)
        if pk in self.pair_n:
            self.pair_n[pk] -= 1
            self.pair_w_sum[pk] = self.pair_w_sum.get(pk, 0.0) - abs(s.w)
        s.topo = None

    def note_w_change(self, s, old_w):
        """权重真实变更登记：账本按 |w| 差值增量更新（调用方改完 s.w 后调用）。"""
        k = (s.from_layer, s.to_layer)
        if k in self.pair_n:
            self.pair_w_sum[k] = self.pair_w_sum.get(k, 0.0) + abs(s.w) - abs(old_w)

    def pair_mean_w(self):
        """层对平均绝对权重（读增量账本，O(层对数)）。"""
        out = {}
        for pk, n in self.pair_n.items():
            if n > 0:
                out[pk] = self.pair_w_sum.get(pk, 0.0) / float(n)
        return out

    def iter_synapses(self):
        """返回当前全部突触的浅拷贝迭代（允许迭代期间安全快照）。"""
        return list(self.registry)

    def tick_silence(self):
        """每步推进静默账本（批处理，工程化）。

        精确静默龄以 `clock - last_active` 为准（`mark_active` 每次释放都会刷新），
        `silent_count` 降级为**批更新**的粗账本（每 `silence_batch` 拍一次性加 N），
        只供诊断与外部读取；剪枝判据读精确龄，因此剪枝行为不变。
        原实现每拍遍历 1.2 万条突触自增，单拍约 5ms。
        """
        self.clock += 1
        self._silence_acc += 1
        if self._silence_acc >= self.silence_batch:
            n = self._silence_acc
            self._silence_acc = 0
            for s in self.registry:
                if s.silent_count < 2 ** 31:
                    s.silent_count += n

    def silence_age(self, s):
        """突触精确静默龄（拍）：时钟差与粗账本取大（兼容外部直接写 silent_count）。"""
        age = self.clock - s.last_active
        return age if age > s.silent_count else s.silent_count

    def mark_active(self, syn):
        """突触成功释放时清零静默计数、更新最近活跃时刻。"""
        syn.silent_count = 0
        syn.last_active = self.clock

    # ------------------------------------------------------------------ #
    def grow_connections(self, activity, binding_members=None):
        """接线中枢自主生长：候选筛选 → 生长概率 → 新突触初始化 → 总量上限。

        activity: dict { 神经元ID -> 近窗口发放时刻集合 }（活动相关性证据）。
        binding_members: 当期活跃绑定簇成员集（L1）。(2,1) 反向募集（判别维→
        绑定层）要求 post 必须属于活跃绑定簇——募集只围绕在用绑定展开，
        不向静默绑定撒线；binding_members=None 时不做该约束（兼容旧调用）。
        """
        grown = 0
        if len(self.registry) >= self.max_total_conn:
            return grown

        # (1) 候选突触筛选规则：允许生长的层对 + 空间距离 + 发放重合度
        candidates = []
        for (fl, tl) in self.grow_mask:
            if (fl, tl) == (2, 1) and self.recruit_gain <= 0.0:
                continue                     # 反向募集关断（病变对照开关）
            pre_ids = self.layer_ids(fl)
            post_ids = self.layer_ids(tl)
            for pre in pre_ids:
                act_pre = activity.get(pre)
                if not act_pre:
                    continue
                n_pre = len(act_pre)
                for post in post_ids:
                    if pre == post:
                        continue
                    if (pre, post) in self.adjacency:
                        continue
                    if (fl, tl) == (2, 1) and binding_members is not None \
                            and post not in binding_members:
                        continue             # 反向募集只落在活跃绑定簇成员上
                    if abs(pre - post) > self.sub_couple_dist:   # 子耦合空间距离约束
                        continue
                    act_post = activity.get(post)
                    if not act_post:
                        continue
                    # 发放重合度（突触前/后活动相关性）
                    inter = len(act_pre & act_post)
                    denom = min(n_pre, len(act_post))
                    if denom <= 0:
                        continue
                    corr = inter / float(denom)
                    if corr < self.grow_thresh:
                        continue
                    # (2) 生长概率计算（基于活动相关性的 S 形函数）
                    p_grow = 1.0 / (1.0 + math.exp(-(corr - self.grow_thresh) / self.grow_temp))
                    if self.rng.random() < p_grow:
                        candidates.append((pre, post, corr))

        # 相关性降序，总量上限约束（满额即停）
        candidates.sort(key=lambda x: -x[2])
        for pre, post, _corr in candidates:
            if len(self.registry) >= self.max_total_conn:
                break
            # (3) 新突触初始化：权重（类型符号 + 抑制独立缩放）、延迟（按距离分档）、类型
            w = self.rng.uniform(self.grow_w_lo, self.grow_w_hi)
            if self.neuron_types[pre] == 'I':
                w = -w * self.i_weight_scale
            delay = 1 + min(2, abs(pre - post) // 8)
            self.add_synapse(pre, post, w, delay)
            grown += 1
        return grown

    # ------------------------------------------------------------------ #
    def _remove_synapses_batch(self, syns):
        """批量删除突触：账本/索引逐条清理，连接表一次性保序重建。

        原实现每条 `_remove_synapse` 都做 `list.remove`（O(列表长度)），一次修剪
        剪掉数百条时是二次复杂度（实测 144ms/次）。批量重建保持剩余元素的原始
        顺序，故后续遍历顺序、累加顺序与逐条删除完全一致。
        """
        if not syns:
            return
        dead = set(id(s) for s in syns)
        for s in syns:
            key = s.key
            self.adjacency.discard(key)
            if self.synapse_map.get(key) is s:
                self.synapse_map.pop(key, None)
            pk = (s.from_layer, s.to_layer)
            if pk in self.pair_n:
                self.pair_n[pk] -= 1
                self.pair_w_sum[pk] = self.pair_w_sum.get(pk, 0.0) - abs(s.w)
            s.topo = None
            s.queue.clear()
        self.registry = [s for s in self.registry if id(s) not in dead]
        # 只重建受影响的神经元连接表（in/out 按神经元索引，未涉及的列表无需过滤）
        for p in set(s.post for s in syns):
            lst = self.in_conns[p]
            lst[:] = [s for s in lst if id(s) not in dead]
        for p in set(s.pre for s in syns):
            lst = self.out_conns[p]
            lst[:] = [s for s in lst if id(s) not in dead]
        self.conn_epoch += 1

    # ------------------------------------------------------------------ #
    def prune_connections(self):
        """弱突触修剪：必须同时满足权重弱、静默超龄；强边不因暂未使用被误删。

        判定顺序与原逐条删除版完全一致：已计划删除的条数计入"剩余连接数"，
        因此最小连接兜底判据看到的可用条数与逐条删除时相同。
        """
        victims = []
        dead_in = {}
        dead_out = {}
        for s in self.iter_synapses():
            age = self.silence_age(s)
            weak = abs(s.w) < self.prune_thresh
            # 删除条件：弱且静默超过宽限期；长期静默只加速弱边清理，
            # 不得单独删除强边。保留尚未遇到其特征的休眠强边，供后续学习募集。
            if not (weak and (age >= self.prune_weak_grace or age >= self.prune_silent_limit)):
                continue
            # 最小连接数兜底保护：剪后仍须满足每神经元最低输入/输出
            post = s.post
            pre = s.pre
            if len(self.in_conns[post]) - dead_in.get(post, 0) <= self.min_in_conn:
                continue
            if len(self.out_conns[pre]) - dead_out.get(pre, 0) <= self.min_out_conn:
                continue
            dead_in[post] = dead_in.get(post, 0) + 1
            dead_out[pre] = dead_out.get(pre, 0) + 1
            victims.append(s)
        self._remove_synapses_batch(victims)
        return len(victims)

    # ------------------------------------------------------------------ #
    def get_connections(self, neuron_id):
        """查询目标神经元的全部输入 / 输出连接，按兴奋 / 抑制分类返回。"""
        nid = int(neuron_id)
        in_exc = [(s.pre, s.w, s.delay, s.stype) for s in self.in_conns[nid] if s.stype == 'E']
        in_inh = [(s.pre, s.w, s.delay, s.stype) for s in self.in_conns[nid] if s.stype == 'I']
        out_exc = [(s.post, s.w, s.delay, s.stype) for s in self.out_conns[nid] if s.stype == 'E']
        out_inh = [(s.post, s.w, s.delay, s.stype) for s in self.out_conns[nid] if s.stype == 'I']
        return {'in_exc': in_exc, 'in_inh': in_inh, 'out_exc': out_exc, 'out_inh': out_inh}

    # ------------------------------------------------------------------ #
    def layer_ids(self, layer):
        """返回指定层的神经元 ID 列表。"""
        return list(range(self.layer_start[layer], self.layer_start[layer] + self.layer_size[layer]))

    def neuron_layer(self, neuron_id):
        return self.neuron_layer_of[int(neuron_id)]

    def total_connections(self):
        return len(self.registry)
