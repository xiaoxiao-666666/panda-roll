# -*- coding: utf-8 -*-
"""native_event_core.py — #730/#731/#732/#733/#734 原生 SoA/GPU 三态 LIF 事件核心。

只替换执行后端，不引入 nn/optim/梯度/统计拟合。保留：三态 LIF、异参阈值、
六层连接方向、E/I、1~2 拍延迟、通路与囊泡两次随机释放、突触资格迹、STDP、
神经元阈值稳态。结构开关另提供真实共现生长、弱且久静默修剪和事件选择性
突触稳态；外部显式脉冲/幅值输入供完整高层课程与重放使用。默认仍是非结构
固定拓扑基线，功能须显式开启，不宣称与旧 Python 对象核心逐位等价。
"""
import math
import torch

STATE_QUIET = 0
STATE_EXCITED = 1
STATE_INHIBITED = 2


class NativeEventCore:
    BASE_SIZES = (88, 512, 96, 24, 32, 12)
    E_RATIOS = (1.0, 0.8, 0.8, 1.0, 0.8, 1.0)
    TAU_MULT = (1.0, 1.0, 2.0, 2.0, 2.0, 2.0)
    THR_SHIFT = (0.0, 0.0, -4.0, -4.0, -4.0, -6.0)
    # (pre layer, post layer): 连接相对概率、延迟、初始权重范围。
    LINKS = {
        (0, 1): (0.22, 1, (0.9, 1.0)),
        (1, 1): (0.10, 1, (0.5, 0.9)),
        (1, 2): (0.18, 2, (0.7, 1.0)),
        (1, 3): (0.16, 1, (0.6, 0.9)),
        (1, 4): (0.14, 1, (0.2, 0.5)),
        (1, 5): (0.10, 2, (0.6, 0.9)),
        (2, 1): (0.12, 2, (0.3, 0.6)),
        (2, 2): (0.10, 1, (0.2, 0.4)),
        (3, 5): (0.25, 1, (0.9, 1.0)),
        (4, 2): (0.08, 2, (0.2, 0.4)),
        (4, 4): (0.10, 1, (0.1, 0.25)),
    }
    BY_PRE = {
        0: ((0, 1),),
        1: ((1, 1), (1, 2), (1, 3), (1, 4), (1, 5)),
        2: ((2, 1), (2, 2)),
        3: ((3, 5),),
        4: ((4, 2), (4, 4)),
        5: (),
    }

    def __init__(self, n=300000, fanout=64, device='cuda', dtype=torch.float64,
                 seed=730, block=8192, plasticity=True, max_delay=2,
                 random_mode='device', syn_dtype=None, fused_plasticity=False,
                 structural=False, initial_occupancy=0.75, fused_structure=False,
                 track_spike_times=False):
        self.n, self.f = int(n), int(fanout)
        self.device = torch.device(device)
        self.dtype = dtype
        self.syn_dtype = dtype if syn_dtype is None else syn_dtype
        self.block = int(block)
        self.plasticity_enabled = bool(plasticity)
        self.fused_plasticity = bool(fused_plasticity)
        self.structural_enabled = bool(structural)
        self.fused_structure = bool(fused_structure)
        self.initial_occupancy = float(initial_occupancy)
        if not 0.0 < self.initial_occupancy <= 1.0:
            raise ValueError('initial_occupancy must be in (0,1]')
        self.grow_mask = {(1, 1), (2, 1), (4, 4)}
        self.max_delay = int(max_delay)
        self.random_mode = str(random_mode)
        if self.random_mode not in ('device', 'shared_cpu'):
            raise ValueError('random_mode must be device or shared_cpu')
        self.t = 0
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))
        # 验真模式：两端按完全相同的调用顺序取得同一 CPU 随机张量，再上传 GPU。
        # 默认 device 模式不做主机往返，保留原吞吐；shared_cpu 只用于全链等价对照。
        self.cpu_gen = torch.Generator(device='cpu')
        self.cpu_gen.manual_seed(int(seed))
        self.sizes = self._sizes(self.n)
        self.starts = [0]
        for s in self.sizes:
            self.starts.append(self.starts[-1] + s)
        self.layer = torch.empty(self.n, dtype=torch.int8, device=self.device)
        self.ntype = torch.empty(self.n, dtype=torch.int8, device=self.device)  # 1=E, 0=I
        for lay in range(6):
            a, b = self.starts[lay:lay + 2]
            self.layer[a:b] = lay
            ne = int(round((b - a) * self.E_RATIOS[lay]))
            self.ntype[a:a + ne] = 1
            self.ntype[a + ne:b] = 0
        self._init_neurons()
        self._init_topology()
        self._init_structure()
        self.pending_exc = torch.zeros((self.max_delay, self.n), dtype=self.dtype, device=self.device)
        self.pending_inh = torch.zeros_like(self.pending_exc)
        self.history = torch.zeros((100, self.n), dtype=torch.uint8, device=self.device)
        # 高层身份码需要真实脉冲间隔，而不是由当前脉冲集合伪造。可选环形账本
        # 每神经元保留最近 20 个真实发放时刻；默认关闭，不影响 #730~#733 基线。
        self.track_spike_times = bool(track_spike_times)
        self.spike_time_ring = None
        self.spike_ring_pos = None
        if self.track_spike_times:
            self.spike_time_ring = torch.full((self.n, 20), -10 ** 9,
                                              dtype=torch.long, device=self.device)
            self.spike_ring_pos = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.persistent_bytes = self._persistent_bytes()
        self.total_fired = 0
        self.total_released = 0

    @staticmethod
    def _sizes(n):
        import numpy as np
        raw = np.asarray(NativeEventCore.BASE_SIZES, dtype=np.float64)
        raw = raw / raw.sum() * n
        out = np.floor(raw).astype(np.int64)
        rem = int(n - out.sum())
        order = np.argsort(-(raw - out))
        for i in order[:rem]:
            out[i] += 1
        return [int(x) for x in out]

    def _rand(self, shape, dtype=None):
        dt = dtype or self.dtype
        if self.random_mode == 'shared_cpu':
            return torch.rand(shape, dtype=dt, device='cpu', generator=self.cpu_gen).to(self.device)
        return torch.rand(shape, dtype=dt, device=self.device, generator=self.gen)

    def _randint(self, low, high, shape, dtype=torch.int64):
        if self.random_mode == 'shared_cpu':
            return torch.randint(low, high, shape, dtype=dtype, device='cpu',
                                 generator=self.cpu_gen).to(self.device)
        return torch.randint(low, high, shape, dtype=dtype, device=self.device, generator=self.gen)

    def _init_neurons(self):
        n, dev, dt = self.n, self.device, self.dtype
        self.v_leak = -70.0
        self.v_reset = -65.0
        self.e_inh = -75.0
        self.refrac_dur = 1
        self.delta_quiet_exc = 6.0
        self.jump_quiet_exc = 3.0
        self.offset_ratio = 1.2
        self.offset_margin = 1.0
        self.offset_gain = 0.8
        self.g_quiet_thr = 0.5
        self.hyst_margin = 2.0
        self.g_coexist_max = 2.5
        self.exc_hold_v = 2.0
        self.exc_hold_steps = 8
        self.trace_inc_n = 0.2
        self.trace_post_mod_n = 1.1
        self.trace_post_add_n = 0.05
        self.v_min, self.v_max = -90.0, 30.0
        self.g_max, self.trace_max_n = 6.0, 2.0
        self.theta_min, self.theta_max = -60.0, -40.0
        self.k_leak = torch.empty(n, dtype=dt, device=dev)
        self.k_inh = torch.empty_like(self.k_leak)
        self.k_quiet = torch.empty_like(self.k_leak)
        self.v_thr0 = torch.empty_like(self.k_leak)
        for lay in range(6):
            a, b = self.starts[lay:lay + 2]
            tau = 35.0 * self.TAU_MULT[lay] * (0.8 + 0.4 * self._rand((b - a,)))
            self.k_leak[a:b] = 1.0 - torch.exp(-1.0 / tau)
            self.k_inh[a:b] = 1.0 - math.exp(-1.0 / 6.0)
            self.k_quiet[a:b] = 1.0 - math.exp(-1.0 / 200.0)
            self.v_thr0[a:b] = -52.0 + self.THR_SHIFT[lay] + (-3.0 + 6.0 * self._rand((b - a,)))
        self.k_trace = 1.0 - math.exp(-1.0 / 20.0)
        self.v_exc = torch.full_like(self.k_leak, self.v_leak)
        self.v_quiet = torch.full_like(self.k_leak, self.v_leak)
        self.g_inh = torch.zeros_like(self.k_leak)
        self.trace_n = torch.zeros_like(self.k_leak)
        self.theta = self.v_thr0.clone()
        self.refrac = torch.zeros(n, dtype=torch.long, device=dev)
        self.state = torch.full((n,), STATE_QUIET, dtype=torch.long, device=dev)
        self.v_at_spike = torch.full_like(self.k_leak, self.v_reset)
        self.last_spike = torch.full((n,), -10 ** 9, dtype=torch.long, device=dev)

    def _init_topology(self):
        n, f, dev, dt = self.n, self.f, self.device, self.dtype
        self.post = torch.empty((n, f), dtype=torch.int64, device=dev)
        self.delay = torch.ones((n, f), dtype=torch.uint8, device=dev)
        self.w = torch.zeros((n, f), dtype=self.syn_dtype, device=dev)
        self.alive = torch.zeros((n, f), dtype=torch.bool, device=dev)
        self.trace_s = torch.zeros((n, f), dtype=self.syn_dtype, device=dev)
        pre_ids = torch.arange(n, dtype=torch.long, device=dev)
        for lay in range(6):
            a, b = self.starts[lay:lay + 2]
            links = self.BY_PRE[lay]
            if not links:
                self.post[a:b] = torch.arange(a, b, dtype=torch.int32, device=dev)[:, None]
                continue
            self.alive[a:b] = True
            if self.structural_enabled and self.initial_occupancy < 1.0 \
                    and any(fl == lay for fl, _tl in self.grow_mask):
                self.alive[a:b] = self._rand((b - a, f), dtype=torch.float32) < self.initial_occupancy
                self.alive[a:b, 0] = True       # 每个突触前神经元至少保留一条真实出边
            probs = [self.LINKS[k][0] for k in links]
            total = sum(probs)
            u = self._rand((b - a, f), dtype=torch.float32)
            target = torch.empty((b - a, f), dtype=torch.int8, device=dev)
            acc = 0.0
            for j, key in enumerate(links):
                nxt = acc + probs[j] / total
                if j == len(links) - 1:
                    mask = u >= acc
                else:
                    mask = (u >= acc) & (u < nxt)
                target[mask] = key[1]
                acc = nxt
            tlow = torch.empty((b - a, f), dtype=torch.int32, device=dev)
            thigh = torch.empty_like(tlow)
            for key in links:
                to = key[1]
                mask = target == to
                cnt = int(mask.sum())
                if cnt:
                    lo, hi = self.starts[to:to + 2]
                    self.post[a:b][mask] = self._randint(lo, hi, (cnt,), dtype=torch.int64)
                    tlow[mask] = lo
                    thigh[mask] = hi
                    self.delay[a:b][mask] = self.LINKS[key][1]
                    wr = self.LINKS[key][2]
                    self.w[a:b][mask] = (wr[0] + (wr[1] - wr[0]) * self._rand((cnt,))).to(self.syn_dtype)
            # 自环只允许显式侧向通路之外的占位不存在；本压力拓扑统一去掉自环。
            pre = pre_ids[a:b, None]
            self_hit = self.post[a:b] == pre
            wrapped = tlow + (self.post[a:b] - tlow + 1) % (thigh - tlow)
            self.post[a:b] = torch.where(self_hit, wrapped, self.post[a:b])
            del u, target, tlow, thigh
        sign = torch.where(self.ntype.bool(), 1.0, -1.0).to(self.syn_dtype)[:, None]
        self.w *= sign
        self.w *= self.alive.to(self.syn_dtype)
        # 初始权重下限即合法 E/I 区间，L5 alive=False 的零边永不参加运算。
        self.k_e = 1.0 - math.exp(-1.0 / 30.0)
        self.trace_inc_s = 0.2
        self.post_mod_s = 1.1
        self.post_add_s = 0.05
        self.trace_max_s = 2.0
        self.trace_drop = 1e-6
        self.stdp_window = 12
        self.lr_stdp = 0.5
        self.a_plus = 0.01
        self.a_minus = 0.012
        self.tau_plus = 20.0
        self.tau_minus = 20.0

    def _init_structure(self):
        self.conn_epoch = 0
        self.total_grown = self.total_pruned = self.total_scaled = 0
        self.grow_period, self.prune_period, self.scaling_period = 10, 20, 20
        self.activity_window = 20
        self.grow_thresh, self.grow_temp = 0.5, 0.08
        self.grow_w_lo, self.grow_w_hi = 0.05, 0.15
        self.sub_couple_dist = 24
        self.prune_thresh, self.prune_weak_grace = 0.05, 60
        self.min_in_conn, self.min_out_conn = 2, 1
        self.target_total, self.beta_scaling = 3.0, 0.02
        self.scale_min, self.scale_max, self.scale_deadband = 0.5, 1.5, 0.01
        if not self.structural_enabled:
            self.last_active = None
            self.w_birth = None
            self.input_budget = None
            return
        self.last_active = torch.zeros((self.n, self.f), dtype=torch.int32, device=self.device)
        self.w_birth = self.w.clone()
        birth_total = self._incoming_sum(self.w_birth.abs())
        self.input_budget = birth_total.clamp(min=self.target_total)

    def _incoming_sum(self, values):
        out = torch.zeros(self.n, dtype=values.dtype, device=self.device)
        out.scatter_add_(0, self.post.reshape(-1), values.reshape(-1))
        return out

    def _recent_rate(self, window=None):
        window = self.activity_window if window is None else int(window)
        lo = max(0, self.t - window + 1)
        idx = torch.arange(lo, self.t + 1, device=self.device) % 100
        return self.history[idx].sum(dim=0).to(torch.float32) / float(len(idx))

    def _grow(self, spike):
        """真实当前前件发放 + 近窗局部后件共活跃；每前件每周期至多一条。"""
        if not self.structural_enabled:
            return 0
        if self.fused_structure:
            from native_fused import fused_growth
            return fused_growth(self, spike)
        rate = self._recent_rate()
        active_post = rate > 0
        lo = max(0, self.t - self.activity_window + 1)
        hidx = torch.arange(lo, self.t + 1, device=self.device) % 100
        hist = self.history[hidx]
        offsets = torch.arange(-self.sub_couple_dist, self.sub_couple_dist + 1,
                               device=self.device)
        grown = torch.zeros((), dtype=torch.long, device=self.device)
        for fl, tl in sorted(self.grow_mask):
            pre_all = torch.nonzero(spike & (self.layer == fl), as_tuple=False).flatten()
            for a in range(0, pre_all.numel(), 64):
                pre = pre_all[a:a + 64]
                cand = pre[:, None] + offsets[None, :]
                safe = cand.clamp(self.starts[tl], self.starts[tl + 1] - 1)
                valid = ((cand >= self.starts[tl]) & (cand < self.starts[tl + 1])
                         & (cand != pre[:, None]) & active_post[safe])
                hp = hist[:, pre]
                hq = hist[:, safe]
                inter = (hp[:, :, None] & hq).sum(dim=0)
                denom = torch.minimum(hp.sum(dim=0)[:, None], hq.sum(dim=0)).clamp(min=1)
                corr = inter.to(torch.float32) / denom.to(torch.float32)
                existing = ((self.post[pre].unsqueeze(1) == safe.unsqueeze(2))
                            & self.alive[pre].unsqueeze(1)).any(dim=2)
                valid &= (corr >= self.grow_thresh) & ~existing
                free_mask = ~self.alive[pre]
                free_slot = free_mask.to(torch.int8).argmax(dim=1)
                valid &= free_mask.any(dim=1)[:, None]
                score = torch.where(valid, corr, torch.full_like(corr, -1.0))
                best, which = score.max(dim=1)
                p_grow = torch.sigmoid((best - self.grow_thresh) / self.grow_temp)
                choose = valid.any(dim=1) & (self._rand(best.shape, dtype=torch.float32) < p_grow)
                sp = pre[choose]
                sw = which[choose]
                sq = safe[torch.arange(pre.numel(), device=self.device), which][choose]
                slots = free_slot[choose]
                mag = self.grow_w_lo + (self.grow_w_hi - self.grow_w_lo) * self._rand(sp.shape)
                sign = torch.where(self.ntype[sp].bool(), 1.0, -0.05).to(self.syn_dtype)
                delay = (1 + (sp - sq).abs() // 8).clamp(min=1, max=self.max_delay)
                self.post[sp, slots] = sq
                self.delay[sp, slots] = delay.to(torch.uint8)
                self.w[sp, slots] = (mag.to(self.syn_dtype) * sign)
                self.trace_s[sp, slots] = 0.0
                self.last_active[sp, slots] = self.t
                self.alive[sp, slots] = True
                grown += choose.sum()
        n = int(grown)
        self.total_grown += n
        self.conn_epoch += int(n > 0)
        return n

    def _prune(self):
        """弱且久静默才剪；批量预扣计数，保证最小输入/输出不被集体剪穿。"""
        if not self.structural_enabled:
            return 0
        pre = torch.arange(self.n, device=self.device)[:, None]
        age = self.t - self.last_active.long()
        victims = self.alive & (self.w.abs() < self.prune_thresh) & (age >= self.prune_weak_grace)
        out_n = self.alive.sum(dim=1)
        in_n = torch.zeros(self.n, dtype=torch.long, device=self.device)
        in_n.scatter_add_(0, self.post.reshape(-1), self.alive.reshape(-1).long())
        vout = victims.sum(dim=1)
        vin = torch.zeros_like(in_n)
        vin.scatter_add_(0, self.post.reshape(-1), victims.reshape(-1).long())
        keep = ((out_n - vout) >= self.min_out_conn)[:, None]
        keep = keep & ((in_n - vin)[self.post] >= self.min_in_conn)
        victims &= keep
        n = int(victims.sum())
        self.alive[victims] = False
        self.w[victims] = 0.0
        self.trace_s[victims] = 0.0
        self.total_pruned += n
        self.conn_epoch += int(n > 0)
        return n

    def _homeostatic_scaling(self):
        """感知欠应答恢复 + 其他边出生预算纠偏；不强抬无真实前件的 L0 入边。"""
        if not self.structural_enabled:
            return 0
        post_rate = self._recent_rate()
        pre_recent = (self.t - self.last_spike) <= self.activity_window
        under = (self.layer == 1) & (post_rate < 0.05)
        active = (self.alive & (self.layer == 0)[:, None] & pre_recent[:, None]
                  & under[self.post])
        total_all = self._incoming_sum(self.w.abs())
        birth_all = self._incoming_sum(self.w_birth.abs())
        total_a = self._incoming_sum(torch.where(active, self.w.abs(), 0.0))
        birth_a = self._incoming_sum(torch.where(active, self.w_birth.abs(), 0.0))
        total_o, birth_o = total_all - total_a, birth_all - birth_a
        target_o = birth_o.clamp(min=self.target_total)

        def group_scale(total, target):
            dev = target - total
            scale = 1.0 + self.beta_scaling * dev / (target + 1e-9)
            scale = torch.where(dev.abs() <= self.scale_deadband * target, 1.0, scale)
            scale = scale.clamp(self.scale_min, self.scale_max)
            return torch.where((total > 1e-9) & (target > 1e-9), scale, 1.0)

        sa = group_scale(total_a, birth_a)
        so = group_scale(total_o, target_o)
        scale = torch.where(active, sa[self.post], so[self.post])
        new = self.w * scale.to(self.syn_dtype)
        new = torch.where(self.ntype.bool()[:, None], new.clamp(0.001, 1.0),
                          new.clamp(-1.0, -0.02))
        changed = self.alive & (new != self.w)
        self.w = torch.where(self.alive, new, self.w)
        n = int(changed.sum())
        self.total_scaled += n
        return n

    def _persistent_bytes(self):
        names = ['layer', 'ntype', 'k_leak', 'k_inh', 'k_quiet', 'v_thr0', 'v_exc',
                 'v_quiet', 'g_inh', 'trace_n', 'theta', 'refrac', 'state', 'v_at_spike',
                 'last_spike', 'post', 'delay', 'w', 'alive', 'trace_s', 'pending_exc',
                 'pending_inh', 'history']
        if self.structural_enabled:
            names += ['last_active', 'w_birth', 'input_budget']
        if self.track_spike_times:
            names += ['spike_time_ring', 'spike_ring_pos']
        return sum(int(getattr(self, k).numel() * getattr(self, k).element_size()) for k in names)

    def _clamp_neurons(self):
        self.v_exc = torch.nan_to_num(self.v_exc, nan=self.v_leak, posinf=self.v_leak, neginf=self.v_leak)
        self.v_quiet = torch.nan_to_num(self.v_quiet, nan=self.v_leak, posinf=self.v_leak, neginf=self.v_leak)
        self.g_inh = torch.nan_to_num(self.g_inh, nan=0.0, posinf=0.0, neginf=0.0)
        self.trace_n = torch.nan_to_num(self.trace_n, nan=0.0, posinf=0.0, neginf=0.0)
        self.theta = torch.nan_to_num(self.theta, nan=-52.0, posinf=-52.0, neginf=-52.0)
        self.v_exc.clamp_(self.v_min, self.v_max)
        self.v_quiet.clamp_(self.v_min, self.v_max)
        self.g_inh.clamp_(0.0, self.g_max)
        self.trace_n.clamp_(0.0, self.trace_max_n)
        self.theta.clamp_(self.theta_min, self.theta_max)
        self.refrac.clamp_(min=0)

    def lif_step(self, exc, inh):
        exc = torch.nan_to_num(exc.to(self.dtype), nan=0.0)
        inh = torch.nan_to_num(inh.to(self.dtype), nan=0.0)
        ref = self.refrac > 0
        act = ~ref
        self.refrac = torch.where(ref, self.refrac - 1, self.refrac)
        v_ref = self.v_exc + (self.v_leak - self.v_exc) * self.k_leak
        v = self.v_exc + (self.v_leak - self.v_exc) * self.k_leak + exc
        g = (self.g_inh + inh) * (1.0 - self.k_inh)
        v = v - g * (v - self.e_inh)
        vq = self.v_quiet + (self.v_leak - self.v_quiet) * self.k_quiet
        st0 = self.state
        st = st0
        cond = act & (st0 == STATE_QUIET) & (v - vq >= self.delta_quiet_exc)
        v = torch.where(cond, torch.maximum(v, vq + self.jump_quiet_exc), v)
        st = torch.where(cond, STATE_EXCITED, st)
        exc_drive = torch.clamp(v - vq, min=0.0)
        inh_drive = g * torch.clamp(v - self.e_inh, min=0.0)
        cond = act & (st0 == STATE_EXCITED) & (inh_drive > self.offset_ratio * exc_drive + self.offset_margin)
        v = torch.where(cond, v - self.offset_gain * inh_drive, v)
        st = torch.where(cond, STATE_INHIBITED, st)
        cond = act & (st0 == STATE_INHIBITED) & (g <= self.g_quiet_thr) & (v <= vq + self.hyst_margin)
        st = torch.where(cond, STATE_QUIET, st)
        g = torch.where(cond, torch.minimum(g, torch.full_like(g, self.g_quiet_thr)), g)
        cond = act & (st == STATE_EXCITED) & (g > self.g_coexist_max)
        st = torch.where(cond, STATE_INHIBITED, st)
        cond = act & (st == STATE_INHIBITED) & (g < self.g_quiet_thr) & (v - vq > self.delta_quiet_exc)
        st = torch.where(cond, STATE_EXCITED, st)
        cond = (act & (st == STATE_EXCITED) & (g < self.g_quiet_thr) & (v - vq < self.exc_hold_v)
                & ((self.t - self.last_spike) > self.exc_hold_steps))
        st = torch.where(cond, STATE_QUIET, st)
        v = torch.where(ref, v_ref, v)
        g = torch.where(ref, self.g_inh, g)
        vq = torch.where(ref, self.v_quiet, vq)
        st = torch.where(ref, st0, st)
        fired = act & (st == STATE_EXCITED) & (v >= self.theta)
        self.v_at_spike = torch.where(fired, v, self.v_at_spike)
        self.v_exc = torch.where(fired, self.v_reset, v)
        self.refrac = torch.where(fired, self.refrac_dur, self.refrac)
        self.last_spike = torch.where(fired, self.t, self.last_spike)
        self.v_quiet, self.g_inh, self.state = vq, g, st
        pre = exc > 0.0
        self.trace_n = torch.where(pre, self.trace_n + self.trace_inc_n, self.trace_n)
        self.trace_n = torch.where(fired, self.trace_n * self.trace_post_mod_n + self.trace_post_add_n, self.trace_n)
        self.trace_n *= (1.0 - self.k_trace)
        self._clamp_neurons()
        return fired

    def _plasticity(self, spike):
        if not self.plasticity_enabled:
            return 0
        if self.fused_plasticity:
            if self.device.type != 'cuda':
                raise RuntimeError('fused_plasticity requires CUDA')
            from native_fused import fused_plasticity
            return fused_plasticity(self, spike)
        # 不在每个块里做 mask.any()/sum() 主机同步；计数留在 GPU，块末只读一次。
        # 对无效边虽计算安全 dw，但 where(mask) 保证权重、迹与旧实现逐元素一致。
        changed = torch.zeros((), dtype=torch.long, device=self.device)
        for a in range(0, self.n, self.block):
            b = min(self.n, a + self.block)
            post = self.post[a:b]
            alive = self.alive[a:b]
            pre_f = spike[a:b, None]
            post_f = spike[post]
            tr = self.trace_s[a:b]
            tr = torch.where(pre_f, tr + self.trace_inc_s, tr)
            tr = torch.where(post_f, tr * self.post_mod_s + self.post_add_s, tr)
            tr = (tr * (1.0 - self.k_e)).clamp_(0.0, self.trace_max_s)
            tr = torch.where((tr <= self.trace_drop) & ~pre_f & ~post_f, 0.0, tr)
            self.trace_s[a:b] = torch.where(alive, tr, 0.0)
            pre_t = self.last_spike[a:b, None]
            post_t = self.last_spike[post]
            dt = post_t - pre_t
            post_gate = self.trace_n[post] > 0.01
            mask = alive & (pre_t > -10 ** 8) & (post_t > -10 ** 8) & (dt.abs() <= self.stdp_window) & post_gate
            # 指数与权重写回只落在真实时间窗候选上；不调用 any()，空候选也合法。
            d = dt[mask].to(self.syn_dtype)
            dw = torch.where(d > 0, self.lr_stdp * self.a_plus * torch.exp(-d / self.tau_plus),
                             torch.where(d < 0, -self.lr_stdp * self.a_minus * torch.exp(d / self.tau_minus), 0.0))
            old = self.w[a:b][mask]
            exc_type = self.ntype[a:b, None].expand_as(self.w[a:b])[mask].bool()
            new = (old + dw)
            new = torch.where(exc_type, new.clamp(0.001, 1.0), new.clamp(-1.0, -0.02))
            self.w[a:b][mask] = new
            changed += mask.sum()
        return int(changed)

    def _homeostatic_threshold(self):
        if self.t <= 0 or (self.t + 9) % 10 != 0:
            return
        samples = min(100, self.t + 1)
        if samples < 10:
            return
        rate = self.history.sum(dim=0).to(self.dtype) / float(samples)
        err = rate - 0.05
        dtheta = 0.01 * err
        dtheta = torch.where(rate > 0.25, dtheta * 2.0, dtheta)
        self.theta = torch.where(err.abs() > 0.01, self.theta + dtheta, self.theta)
        self.theta.clamp_(self.theta_min, self.theta_max)

    def _emit(self, spike):
        active = torch.nonzero(spike, as_tuple=False).flatten()
        if active.numel() == 0:
            return 0
        post = self.post[active]
        delay = self.delay[active].long() - 1
        w = self.w[active]
        alive = self.alive[active]
        vpre = self.v_at_spike[active, None]
        p_rel = (1.2 * (1.0 + torch.tanh((vpre + 52.0) / 6.0))).clamp(0.05, 0.95)
        released = alive & (self._rand(w.shape, dtype=torch.float32) < 0.75) & (self._rand(w.shape, dtype=torch.float32) < p_rel)
        src = w * released.to(self.dtype)
        target = (self.t + delay + 1) % self.max_delay * self.n + post.long()
        em = released & (src > 0)
        im = released & (src < 0)
        # 空索引 scatter_add 合法；不因 any() 再引入两次主机同步。
        self.pending_exc.view(-1).scatter_add_(0, target[em], src[em])
        self.pending_inh.view(-1).scatter_add_(0, target[im], -src[im])
        if self.structural_enabled:
            self.last_active[active] = torch.where(
                released, torch.full_like(self.last_active[active], self.t), self.last_active[active])
        return int(released.sum())

    def step(self, drive_rate=0.0005, drive_amp=18.0, abort_rate=0.25,
             external_exc=None, external_inh=None, external_amp=None):
        idx = self.t % self.max_delay
        exc = self.pending_exc[idx].clone()
        inh = self.pending_inh[idx].clone()
        self.pending_exc[idx].zero_()
        self.pending_inh[idx].zero_()
        if drive_rate > 0:
            exc += (self._rand((self.n,), dtype=torch.float32) < drive_rate).to(self.dtype) * drive_amp
        if external_exc is not None:
            exc += external_exc.to(device=self.device, dtype=self.dtype)
        if external_inh is not None:
            inh += external_inh.to(device=self.device, dtype=self.dtype)
        if external_amp is not None:
            # 重放等内生通路给出的是连续事件幅值，和 external_exc 的显式脉冲分开。
            exc += external_amp.to(device=self.device, dtype=self.dtype)
        spike = self.lif_step(exc, inh)
        self.history[self.t % 100] = spike
        if self.track_spike_times:
            ids = spike.nonzero(as_tuple=False).flatten()
            if ids.numel():
                pos = self.spike_ring_pos[ids]
                self.spike_time_ring[ids, pos] = self.t
                self.spike_ring_pos[ids] = (pos + 1) % self.spike_time_ring.shape[1]
        fired = int(spike.sum())
        self.total_fired += fired
        rate = fired / float(self.n)
        if not bool(torch.isfinite(self.v_exc).all() and torch.isfinite(self.v_quiet).all() and torch.isfinite(self.g_inh).all()):
            return {'ok': False, 'reason': 'nonfinite', 'fired': fired, 'rate': rate}
        if rate > abort_rate:
            return {'ok': False, 'reason': 'activity_abort', 'fired': fired, 'rate': rate}
        changed = self._plasticity(spike)
        released = self._emit(spike)
        self.total_released += released
        grown = pruned = scaled = 0
        if self.structural_enabled:
            if (self.t + 1) % self.grow_period == 0:
                grown = self._grow(spike)
            if (self.t + 1) % self.scaling_period == 0:
                scaled = self._homeostatic_scaling()
            if (self.t + 1) % self.prune_period == 0:
                pruned = self._prune()
        self._homeostatic_threshold()
        self.t += 1
        return {'ok': True, 'fired': fired, 'rate': rate, 'released': released,
                'stdp_changed': changed, 'grown': grown, 'pruned': pruned, 'scaled': scaled}

    def current_spikes(self):
        """最近完成一拍的真实脉冲向量；调用方按层切片，不另建脉冲副本。"""
        if self.t <= 0:
            return torch.zeros(self.n, dtype=torch.bool, device=self.device)
        return self.history[(self.t - 1) % 100].bool()

    def spike_times(self, nid):
        """单个神经元最近真实发放时刻，按时间升序；未开启账本时明确报错。"""
        if not self.track_spike_times:
            raise RuntimeError('track_spike_times=False')
        row = self.spike_time_ring[int(nid)]
        valid = row[row > -10 ** 8]
        return [int(x) for x in valid.sort().values.cpu()]

    def state_counts(self):
        return [int((self.state == k).sum()) for k in (STATE_QUIET, STATE_EXCITED, STATE_INHIBITED)]
