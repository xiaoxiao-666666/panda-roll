# -*- coding: utf-8 -*-
"""native_backend.py — #734 完整高层到原生三态 LIF 核心的真实适配层。

高层读取的脉冲窗、集群、身份码、后继连接、神经活动和重放片段均由
NativeEventCore 的真实状态派生；突触视图写回同一份 SoA 权重，不运行旧小核陪跑。
执行后端可以是 CPU/GPU PyTorch 张量；深层动力学、事件生长、STDP 和重放巩固
仍是三态 LIF 主链，无 nn/optim/梯度/向量距离归并。默认旧后端不变，须由
core_overrides={'native_backend': True, 'native_neurons': N} 显式启用。

边界：原生核心与旧对象核心的分相时序、随机释放序列和拓扑采样不同；本适配器
承诺同一原生状态真实贯通，不承诺与旧后端逐位等价。重放注入在原生整层同步
推进接口下顺延到下一拍消费，片段和权重变化仍来自真实脉冲事件。
"""

from collections import deque
import math

import numpy as np
import torch

from base_memory import (BASE_PARAMS, GatingSystem, RepresentationManager,
                         ReplayEngine)
from native_event_core import NativeEventCore


class NativeNeuronView:
    __slots__ = ('core', 'id')

    def __init__(self, core, nid):
        self.core = core
        self.id = int(nid)

    @property
    def ntype(self):
        return 'E' if int(self.core.native.ntype[self.id]) else 'I'

    @property
    def spike(self):
        return bool(self.core.native.current_spikes()[self.id])

    @property
    def last_spike_step(self):
        return int(self.core.native.last_spike[self.id])

    @property
    def spike_times(self):
        return self.core.native.spike_times(self.id)

    @property
    def theta(self):
        return float(self.core.native.theta[self.id])

    @property
    def state(self):
        return int(self.core.native.state[self.id])

    @property
    def trace(self):
        return float(self.core.native.trace_n[self.id])

    @theta.setter
    def theta(self, value):
        self.core.native.theta[self.id] = float(value)

    @property
    def v_exc(self):
        return float(self.core.native.v_exc[self.id])

    @property
    def v_quiet(self):
        return float(self.core.native.v_quiet[self.id])

    @property
    def g_inh(self):
        return float(self.core.native.g_inh[self.id])


class NativeNeuronSequence:
    def __init__(self, core):
        self.core = core
        self._cache = {}

    def __len__(self):
        return self.core.native.n

    def __getitem__(self, nid):
        nid = int(nid)
        if nid < 0:
            nid += len(self)
        if not 0 <= nid < len(self):
            raise IndexError(nid)
        # 只缓存有限热点，避免 30 万 Python 对象常驻。
        if len(self._cache) > 8192:
            self._cache.clear()
        if nid not in self._cache:
            self._cache[nid] = NativeNeuronView(self.core, nid)
        return self._cache[nid]

    def __iter__(self):
        for nid in range(len(self)):
            yield self[nid]

    def quiet_with_trace(self, ids, threshold):
        native = self.core.native
        ids = [int(x) for x in ids]
        if not ids:
            return set()
        idx = torch.as_tensor(ids, dtype=torch.long, device=native.device)
        selected = (native.state[idx] == 0) & (native.trace_n[idx] >= float(threshold))
        if not bool(selected.any()):
            return set()
        return set(idx[selected].cpu().tolist())


class NativeSynapseView:
    __slots__ = ('topo', 'pre', 'slot', '_post', 'key')

    def __init__(self, topo, pre, slot, post=None):
        self.topo = topo
        self.pre = int(pre)
        self.slot = int(slot)
        self._post = int(topo.core.native.post[self.pre, self.slot]) if post is None else int(post)
        self.key = (self.pre, self._post)

    @property
    def post(self):
        return self._post

    @property
    def from_layer(self):
        return self.topo.neuron_layer_of[self.pre]

    @property
    def to_layer(self):
        return self.topo.neuron_layer_of[self._post]

    @property
    def stype(self):
        return self.topo.neuron_type_of[self.pre]

    @property
    def w(self):
        return float(self.topo.core.native.w[self.pre, self.slot])

    @w.setter
    def w(self, value):
        self.topo.core.native.w[self.pre, self.slot] = float(value)

    @property
    def delay(self):
        return int(self.topo.core.native.delay[self.pre, self.slot])

    @property
    def last_active(self):
        native = self.topo.core.native
        return int(native.last_active[self.pre, self.slot]) if native.structural_enabled else self.topo.clock

    @last_active.setter
    def last_active(self, value):
        native = self.topo.core.native
        if native.structural_enabled:
            native.last_active[self.pre, self.slot] = int(value)

    @property
    def silent_count(self):
        return max(0, self.topo.clock - self.last_active)

    @silent_count.setter
    def silent_count(self, value):
        self.last_active = self.topo.clock - int(value)

    @property
    def queue(self):
        # 原生在途事件存于 pending_exc/inh 张量，不存在 Python 队列副本。
        return []


class NativeConnIndex:
    def __init__(self, topo, incoming):
        self.topo = topo
        self.incoming = bool(incoming)

    def __getitem__(self, nid):
        native = self.topo.core.native
        nid = int(nid)
        if self.incoming:
            return self.topo._incoming(nid)
        native = self.topo.core.native
        slots = native.alive[nid].nonzero(as_tuple=False).flatten()
        posts = native.post[nid, slots].cpu().tolist()
        pairs = torch.stack((torch.full_like(slots, nid), slots), dim=1).cpu()
        return [NativeSynapseView(self.topo, int(pre), int(slot), int(post))
                for (pre, slot), post in zip(pairs.tolist(), posts)]


class NativeTopologyView:
    def __init__(self, core):
        self.core = core
        self.total_neurons = core.native.n
        self.layer_start = list(core.native.starts[:-1])
        self.layer_size = list(core.native.sizes)
        self.neuron_layer_of = [lay for lay, (a, b) in enumerate(
            zip(core.native.starts[:-1], core.native.starts[1:]))
            for _ in range(a, b)]
        self.neuron_type_of = ['E' if int(x) else 'I'
                               for x in core.native.ntype.cpu().tolist()]
        self._layer_ids = [list(range(core.native.starts[lay], core.native.starts[lay + 1]))
                           for lay in range(6)]
        self.out_conns = NativeConnIndex(self, incoming=False)
        self.in_conns = NativeConnIndex(self, incoming=True)
        self.max_total_conn = core.native.n * core.native.f
        self._in_epoch = -1
        self._in_order = None
        self._in_offsets = None
        self._in_view_cache = {}

    @property
    def clock(self):
        return self.core.native.t

    @property
    def conn_epoch(self):
        return self.core.native.conn_epoch

    @property
    def registry(self):
        # 兼容诊断口；正常逐拍高层不持有这份大列表。
        return list(self.iter_synapses())

    def neuron_layer(self, nid):
        return self.neuron_layer_of[int(nid)]

    def layer_ids(self, layer):
        return self._layer_ids[int(layer)]

    def iter_synapses(self):
        native = self.core.native
        for pre in range(native.n):
            slots = native.alive[pre].nonzero(as_tuple=False).flatten()
            posts = native.post[pre, slots].cpu().tolist()
            for slot, post in zip(slots.cpu().tolist(), posts):
                yield NativeSynapseView(self, pre, int(slot), int(post))

    def total_connections(self):
        return int(self.core.native.alive.sum())

    def _rebuild_incoming(self):
        """活边按 post 建 CSR；只在生长/修剪改变连接版本时重建。"""
        native = self.core.native
        flat_alive = native.alive.reshape(-1)
        active = flat_alive.nonzero(as_tuple=False).flatten()
        posts = native.post.reshape(-1)[active]
        order = torch.argsort(posts)
        self._in_order = active[order]
        sorted_posts = posts[order]
        counts = torch.bincount(sorted_posts, minlength=native.n).cpu().numpy()
        offsets = np.empty(native.n + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        self._in_offsets = offsets
        self._in_view_cache = {}
        self._in_epoch = int(native.conn_epoch)

    def _incoming(self, nid):
        native = self.core.native
        if self._in_order is None or self._in_epoch != int(native.conn_epoch):
            self._rebuild_incoming()
        cached = self._in_view_cache.get(nid)
        if cached is not None:
            return cached
        a, b = self._in_offsets[nid:nid + 2]
        flat = self._in_order[a:b].cpu()
        pres = torch.div(flat, native.f, rounding_mode='floor')
        slots = flat % native.f
        views = [NativeSynapseView(self, int(pre), int(slot), nid)
                 for pre, slot in zip(pres.tolist(), slots.tolist())]
        self._in_view_cache[nid] = views
        return views

    def recurrent_drive(self, members, t):
        """与原 sustain_identity 同判据的 CSR 批量求和，避免逐边构造 Python 视图。"""
        native = self.core.native
        ids = np.fromiter((int(x) for x in members), dtype=np.int64)
        if ids.size == 0:
            return 0.0
        if self._in_order is None or self._in_epoch != int(native.conn_epoch):
            self._rebuild_incoming()
        offsets = self._in_offsets
        starts = offsets[ids]
        counts = offsets[ids + 1] - starts
        total = int(counts.sum())
        if total == 0:
            return 0.0
        ends = np.cumsum(counts)
        local = np.arange(total, dtype=np.int64) - np.repeat(ends - counts, counts)
        positions = np.repeat(starts, counts) + local
        flat = self._in_order[torch.as_tensor(positions, dtype=torch.long,
                                              device=native.device)]
        pres = torch.div(flat, native.f, rounding_mode='floor')
        member_mask = torch.zeros(native.n, dtype=torch.bool, device=native.device)
        member_mask[torch.as_tensor(ids, dtype=torch.long, device=native.device)] = True
        active = (member_mask[pres] & (native.layer[pres] == 1)
                  & ((int(t) - native.last_spike[pres]) <= 3))
        weights = native.w.reshape(-1)[flat]
        return float(weights[active].abs().sum())

    def successor_set(self, members, succ_layers):
        """成员真实一层出边的批量后继集；与 Concept 原逐边层判据一致。"""
        native = self.core.native
        ids = np.fromiter((int(x) for x in members), dtype=np.int64)
        if ids.size == 0:
            return frozenset()
        slots = np.arange(native.f, dtype=np.int64)
        positions = (ids[:, None] * native.f + slots[None, :]).reshape(-1)
        flat = torch.as_tensor(positions, dtype=torch.long, device=native.device)
        alive = native.alive.reshape(-1)[flat]
        posts = native.post.reshape(-1)[flat]
        post_layers = native.layer[posts]
        target = torch.zeros_like(post_layers, dtype=torch.bool)
        for layer in succ_layers:
            target |= post_layers == int(layer)
        selected = posts[alive & target]
        if selected.numel() == 0:
            return frozenset()
        return frozenset(int(x) for x in selected.unique().cpu().tolist())

    def note_w_change(self, syn, old_w):
        # 权重视图已经写回 GPU；连接版本只随生长/修剪改变，不随权重改变。
        return None

    def mark_active(self, syn):
        syn.last_active = self.clock

    def tick_silence(self):
        # 原生以 last_active 绝对拍号计算静默，不维护逐边 Python 计数器。
        return None


class NativeFlowView:
    def __init__(self):
        self.input_schedule = {}
        self.active_intensity = {}
        self.layer_fire_sets = {lay: set() for lay in range(6)}
        self.layer_fire_counts = {lay: 0 for lay in range(6)}
        self.layer_rate_history = {lay: deque(maxlen=100) for lay in range(6)}
        self.records = deque(maxlen=2500)


class NativeFeedforwardInitial:
    """按旧 (pre, post) 键读取原生出生权重，不复制整张突触表。"""

    def __init__(self, core):
        self.core = core

    def get(self, key, default=None):
        try:
            pre, post = int(key[0]), int(key[1])
        except Exception:
            return default
        native = self.core.native
        if not 0 <= pre < native.n:
            return default
        slots = ((native.post[pre] == post) & native.alive[pre]).nonzero(
            as_tuple=False).flatten()
        if not slots.numel():
            return default
        if native.w_birth is None:
            return default
        return float(native.w_birth[pre, slots[0]])


class NativePlasticityView:
    def __init__(self, core):
        self.core = core
        self.feedforward_initial = NativeFeedforwardInitial(core)


class NativeRepresentationManager(RepresentationManager):
    """身份语义不变；仅将真实 L1 自环求和改为原生 CSR 批量读取。"""

    def sustain_identity(self, cluster_id):
        b = self.bindings.get(cluster_id)
        if b is None:
            return {'alive': False, 'sim': 0.0, 'duration': 0, 'rec_drive': 0.0}
        members = b['members']
        rec_drive = self.topo.recurrent_drive(members, self.t)
        cur_digits = self._timing_digits(members)
        stored_digits = self._digits_of(b['code'])
        n_cmp = max(1, min(len(cur_digits), len(stored_digits)))
        match = sum(1 for i in range(n_cmp)
                    if cur_digits[i] == stored_digits[i]) / float(n_cmp)
        if match < self.drift_thresh:
            native = self.topo.core.native
            ids = torch.as_tensor(list(members), dtype=torch.long, device=native.device)
            theta = native.theta[ids]
            native.theta[ids] = torch.where(
                theta > self.theta_floor,
                (theta - self.sharpen_step).clamp(min=self.theta_floor), theta)
        self.sustain_curve.append(match)
        if match >= self.fail_thresh:
            b['duration'] += 1
            alive = True
        else:
            alive = False
        b['sim'] = match
        b['last_match'] = self.t
        b['drift'] = 1.0 - match
        return {'alive': alive, 'sim': match, 'duration': b['duration'],
                'rec_drive': rec_drive}


class NativeReplayEngine(ReplayEngine):
    """保留事件触发/提取/重激活，重放迹与巩固直接在原生突触上计算。"""

    def __init__(self, core, params, rng):
        super().__init__(core.topo, core.neurons, params, rng)
        self.core = core
        native = core.native
        a, b = native.starts[4:6]
        self._l4a = a
        self._trace = torch.zeros((b - a, native.f), dtype=native.dtype,
                                  device=native.device)
        post_layer = native.layer[native.post[a:b].long()]
        self._eligible = ((post_layer == 2) | (post_layer == 4)) & native.alive[a:b]
        self.replay_trace_writes = 0
        self.replay_l4_fired = 0
        self.replay_consolidated = 0

    def note_replay_step(self, t, fired_ids):
        self.replay_fired.append(set(fired_ids))
        self.replay_l4_fired += len(fired_ids)
        k = 1.0 - math.exp(-1.0 / max(self.replay_trace_tau, 1e-6))
        self._trace.mul_(1.0 - k)
        native = self.core.native
        a, b = self._l4a, native.starts[5]
        fired = native.current_spikes()[a:b].to(self._trace.dtype)
        eligible = self._eligible & native.alive[a:b]
        self._trace.add_(fired[:, None] * eligible.to(self._trace.dtype)
                         * self.replay_trace_inc)
        self._trace.clamp_(max=2.0)
        self.replay_trace_writes += int(eligible.sum())

    def consolidate_synapses(self):
        if not self.replay_fired:
            return 0
        native = self.core.native
        a, b = self._l4a, native.starts[5]
        active_l4 = torch.zeros(native.n, dtype=torch.bool, device=native.device)
        if self.replay_fired:
            ids = sorted(set().union(*self.replay_fired))
            if ids:
                active_l4[torch.tensor(ids, dtype=torch.long, device=native.device)] = True
        pre_active = active_l4[a:b, None]
        post_active = active_l4[native.post[a:b].long()]
        mask = (self._eligible & native.alive[a:b] & pre_active & post_active
                & (self._trace > 0))
        energy_factor = 1.0
        rel_factor = 0.0
        if self.segments:
            last = self.segments[-1]
            energy_factor = min(1.5, last['energy'] / (self.energy_norm + 1e-9))
            rel_factor = 0.3 * last['relevance']
        dw = self.cons_lr * self._trace * (energy_factor + rel_factor)
        w = native.w[a:b]
        sign = torch.where(native.ntype[a:b, None].bool(), 1.0, -1.0).to(w.dtype)
        new_w = torch.where(sign > 0, (w + dw).clamp(0.001, 1.0),
                            (w + dw).clamp(-1.0, -0.02))
        native.w[a:b] = torch.where(mask, new_w, w)
        count = int(mask.sum())
        self.replay_consolidated += count
        self._trace.zero_()
        self.replay_traces = {}
        return count


class NativeBaseCore:
    """BaseMemoryCore 接口的原生实现；高层全部读写这一份真实状态。"""

    def __init__(self, overrides=None, seed=None):
        cfg = dict(BASE_PARAMS)
        if overrides:
            cfg.update(overrides)
        if seed is not None:
            cfg['seed'] = int(seed)
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg['seed'])
        self.native = NativeEventCore(
            n=int(cfg.get('native_neurons', 2048)),
            fanout=int(cfg.get('native_fanout', 64)),
            device=cfg.get('native_device', 'cuda'),
            seed=int(cfg.get('native_seed', cfg['seed'])),
            fused_plasticity=bool(cfg.get('native_fused', True)),
            structural=bool(cfg.get('native_structural', True)),
            initial_occupancy=float(cfg.get('native_initial_occupancy', 0.90)),
            fused_structure=bool(cfg.get('native_fused_structure', True)),
            track_spike_times=True)
        self.topo = NativeTopologyView(self)
        self.neurons = NativeNeuronSequence(self)
        self.plasticity = NativePlasticityView(self)
        self.gating = GatingSystem(cfg, self.rng)
        self.repr = NativeRepresentationManager(self.topo, self.neurons, cfg, self.rng)
        self.replay = NativeReplayEngine(self, cfg, self.rng)
        self.flow = NativeFlowView()
        self.scheduler = type('NativeSchedulerView', (), {'pathways': []})()
        self.t = 0
        self.last_input_step = -10 ** 9
        self.silence_onset = int(cfg.get('silence_onset', 12))
        self.silent = False
        self.event_open = False
        self.event_rec = None
        self._replay_inject = {}
        self.drive_rate = float(cfg.get('native_drive_rate', 0.0))
        self.replay_input_gain = float(cfg.get('native_replay_gain', 12.0))
        self.native_input_gain = float(cfg.get('native_input_gain', 18.0))
        # 稀疏事件在固定 fanout 下会随 L1 扩容被稀释。按当前表层布局，把一个
        # 逻辑槽编码为连续物理 L0 群体；只扩前端事件表达，不写任何中心硬连接。
        banks = int(cfg.get('wide_color', 0) or 0)
        if cfg.get('wide_color') is True:
            banks = 2
        banks = max(1, min(4, banks))
        logical_l0 = (84 if bool(cfg.get('wide_txt', False)) else 88) + 16 * (banks - 1)
        logical_l0 = int(cfg.get('native_l0_logical', logical_l0))
        self.logical_l0 = logical_l0
        self.input_population = max(1, int(cfg.get(
            'native_input_population', self.native.starts[1] // max(1, logical_l0))))
        max_input_population = self.native.starts[1] // max(1, logical_l0)
        if self.input_population > max_input_population:
            raise ValueError('native_input_population exceeds physical L0 capacity: '
                             f'{self.input_population} > {max_input_population}')
        self.last_l0_map = {}
        self.last_native_result = None

    def step_inject(self, t, l0_map, intensity_total=0.0):
        self.flow.input_schedule[int(t)] = {int(k): int(v) for k, v in l0_map.items()}
        self.flow.active_intensity[int(t)] = float(intensity_total)

    def forward(self):
        t = self.t
        native = self.native
        inp_map = self.flow.input_schedule.pop(t, {})
        self.last_l0_map = dict(inp_map)
        inp_energy = self.flow.active_intensity.pop(t, 0.0)
        input_present = bool(inp_map)
        if input_present:
            self.last_input_step = t
        self.silent = (t - self.last_input_step) > self.silence_onset

        ext = torch.zeros(native.n, dtype=native.dtype, device=native.device)
        expanded = []
        for nid, cnt in inp_map.items():
            logical = int(nid)
            count = int(cnt)
            if not (0 <= logical < self.logical_l0 and count > 0):
                continue
            base = logical * self.input_population
            for j in range(self.input_population):
                expanded.append((base + j, count))
        if expanded:
            ids = torch.tensor([x[0] for x in expanded], dtype=torch.long,
                               device=native.device)
            vals = torch.tensor([x[1] * self.native_input_gain for x in expanded],
                                dtype=native.dtype, device=native.device)
            ext[ids] = vals
        amp = torch.zeros(native.n, dtype=native.dtype, device=native.device)
        if self._replay_inject:
            ids = [int(nid) for nid in self._replay_inject
                   if native.starts[4] <= int(nid) < native.starts[5]]
            if ids:
                vals = [float(self._replay_inject[nid]) * self.replay_input_gain for nid in ids]
                amp[torch.tensor(ids, dtype=torch.long, device=native.device)] = \
                    torch.tensor(vals, dtype=native.dtype, device=native.device)
        result = native.step(drive_rate=self.drive_rate, abort_rate=1.1,
                             external_exc=ext, external_amp=amp)
        if not result.get('ok', False):
            raise RuntimeError('native core step failed: %r' % (result,))
        self.last_native_result = result
        spikes = native.current_spikes()
        fired_by_layer = {}
        for lay in range(6):
            a, b = native.starts[lay:lay + 2]
            fired_by_layer[lay] = set(spikes[a:b].nonzero(as_tuple=False)
                                      .flatten().add(a).cpu().tolist())
            self.flow.layer_fire_sets[lay] = fired_by_layer[lay]
            self.flow.layer_fire_counts[lay] = len(fired_by_layer[lay])
            self.flow.layer_rate_history[lay].append(
                len(fired_by_layer[lay]) / float(max(1, b - a)))

        fired1 = fired_by_layer[1]
        if input_present:
            if not self.event_open:
                self.event_open = True
                self.event_rec = {'t0': t, 'pattern': {}, 'energy': 0.0}
            self.event_rec['energy'] += inp_energy
            for nid in fired1:
                self.event_rec['pattern'].setdefault(nid, []).append(t)
        elif self.event_open:
            self.event_open = False
            self.replay.note_events(self.event_rec)
            self.event_rec = None

        l1_hist = self.flow.layer_rate_history[1]
        l1_rate = float(np.mean(list(l1_hist)[-10:])) if l1_hist else 0.0
        # 原生核心六层同步推进；本拍形成的重放调度在下拍作为 L4 连续幅值消费。
        self._replay_inject = self.replay.tick(
            t, input_present, inp_energy, fired1, l1_rate)
        if self.replay.replay_active:
            self.replay.note_replay_step(t, fired_by_layer[4])

        self.repr.update(t, fired1)
        self.replay.note_l1(t, fired1)
        if t > 0 and t % 5 == 2:
            self.repr.form_object_cluster()
            for cid, cl in self.repr.clusters.items():
                if cid not in self.repr.bindings:
                    self.repr.identity_bind(cid, cl['members'])
        if t > 0 and t % 5 == 4:
            for cid in list(self.repr.bindings.keys()):
                self.repr.cross_temporal_match(cid)
        if self.silent and t > 0 and t % 5 == 0:
            for cid in list(self.repr.bindings.keys()):
                self.repr.sustain_identity(cid)
        e_rate, i_rate = self.ei_rates()
        self.gating.update_metrics({
            'l1_rate': l1_rate, 'e_rate': e_rate, 'i_rate': i_rate,
            'stability': self.repr.current_stability(),
            'replay_active': self.replay.replay_active})
        self.flow.records.append({
            't': t, 'counts': tuple(self.flow.layer_fire_counts[x] for x in range(6)),
            'l1_rate': l1_rate, 'replay_active': self.replay.replay_active,
            'n_clusters': len(self.repr.clusters),
            'n_synapses': self.topo.total_connections()})
        self.t += 1

    def layer_ids(self, layer):
        return self.topo.layer_ids(layer)

    def l1_fired_last(self):
        return set(self.flow.layer_fire_sets[1])

    def l2_fired_last(self):
        return set(self.flow.layer_fire_sets[2])

    def l5_fired_last(self):
        return set(self.flow.layer_fire_sets[5])

    def neuron_activity(self, ids, window=5):
        ids = [int(x) for x in ids]
        if not ids:
            return 0.0
        native = self.native
        idx = torch.tensor(ids, dtype=torch.long, device=native.device)
        recent = (self.t - native.last_spike[idx]) <= int(window)
        return float(recent.to(torch.float32).mean())

    def ei_rates(self):
        spikes = self.native.current_spikes()
        e = self.native.ntype.bool()
        n_e = int(e.sum())
        n_i = self.native.n - n_e
        return (float((spikes & e).sum()) / max(1, n_e),
                float((spikes & ~e).sum()) / max(1, n_i))

    def clusters(self):
        return self.repr.clusters

    def bindings(self):
        return self.repr.bindings

    def replay_segments(self):
        return self.replay.segments

    def event_buffer(self):
        return list(self.replay.event_buffer)

    def core_gate_gains(self):
        return {'inh_gain': self.gating.inh_gain,
                'replay_gain': self.gating.current_replay_gain,
                'credit': self.gating.credit}

    def pathway_snapshot(self):
        return []

    def synapse_count(self):
        return self.topo.total_connections()

    def weight_snapshot(self):
        native = self.native
        return [float(x) for x in native.w[native.alive].cpu()]

    def binding_reach(self, target_layer=2):
        if not self.repr.clusters:
            return 0.0
        target_ids = set(self.topo.layer_ids(target_layer))
        covers = []
        for rec in self.repr.clusters.values():
            frontier = set(rec['members'])
            seen = set(frontier)
            reach = set()
            while frontier:
                nid = frontier.pop()
                for syn in self.topo.out_conns[nid]:
                    if syn.post in seen:
                        continue
                    seen.add(syn.post)
                    if syn.post in target_ids:
                        reach.add(syn.post)
                    else:
                        frontier.add(syn.post)
            covers.append(len(reach) / float(max(1, len(target_ids))))
        return float(sum(covers) / len(covers)) if covers else 0.0
