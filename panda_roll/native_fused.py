# -*- coding: utf-8 -*-
"""#733 原生突触迹+STDP Numba CUDA 融合执行器；无 autograd/反向传播。"""
import math
import os
import torch
from numba import cuda


def _configure_numba_cuda():
    """兼容本机 E:\\CUDA 的 bin\\x64 / nvvm\\bin\\x64 非标准布局。"""
    home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
    if not home:
        return
    nvvm = os.path.join(home, 'nvvm', 'bin', 'x64', 'nvvm64_40_0.dll')
    libdevice = os.path.join(home, 'nvvm', 'libdevice', 'libdevice.10.bc')
    cudir = os.path.join(home, 'bin', 'x64')
    if not (os.path.isfile(nvvm) and os.path.isfile(libdevice) and os.path.isdir(cudir)):
        return
    from numba.cuda import cuda_paths
    pair = cuda_paths._env_path_tuple
    cuda_paths.get_cuda_paths._cached_result = {
        'nvvm': pair('manual', nvvm), 'libdevice': pair('manual', libdevice),
        'cudalib_dir': pair('manual', cudir), 'static_cudalib_dir': pair('manual', None),
    }


_configure_numba_cuda()


@cuda.jit(cache=True)
def _plasticity_kernel(post, alive, spike, last_spike, trace_n, ntype, trace_s, w,
                       changed, stdp_window, lr_stdp, a_plus, a_minus, tau_plus, tau_minus,
                       trace_inc, post_mod, post_add, k_e, trace_max, trace_drop):
    e = cuda.grid(1)
    edges = w.size
    if e >= edges:
        return
    fanout = w.shape[1]
    pre = e // fanout
    if not alive[e // fanout, e % fanout]:
        trace_s[e // fanout, e % fanout] = 0.0
        return
    slot = e % fanout
    p = post[pre, slot]
    pf = spike[pre]
    qf = spike[p]
    tr = trace_s[pre, slot]
    if pf:
        tr += trace_inc
    if qf:
        tr = tr * post_mod + post_add
    tr *= 1.0 - k_e
    if tr < 0.0:
        tr = 0.0
    if tr > trace_max:
        tr = trace_max
    if tr <= trace_drop and not pf and not qf:
        tr = 0.0
    trace_s[pre, slot] = tr
    pt = last_spike[pre]
    qt = last_spike[p]
    dt = qt - pt
    if not (pt > -100000000 and qt > -100000000 and abs(dt) <= stdp_window
            and trace_n[p] > 0.01):
        return
    d = dt
    if d > 0:
        dw = lr_stdp * a_plus * math.exp(-d / tau_plus)
    elif d < 0:
        dw = -lr_stdp * a_minus * math.exp(d / tau_minus)
    else:
        dw = 0.0
    nw = w[pre, slot] + dw
    if ntype[pre]:
        if nw < 0.001:
            nw = 0.001
        if nw > 1.0:
            nw = 1.0
    else:
        if nw < -1.0:
            nw = -1.0
        if nw > -0.02:
            nw = -0.02
    w[pre, slot] = nw
    cuda.atomic.add(changed, 0, 1)


@cuda.jit(cache=True)
def _growth_kernel(post, alive, spike, layer, starts, history, hidx, recent_count,
                   ntype, trace_s, last_active, w, delay, rand_grow, rand_w, grown,
                   now, radius, grow_thresh, grow_temp, grow_w_lo, grow_w_hi, max_delay):
    pre = cuda.grid(1)
    n = spike.shape[0]
    if pre >= n or not spike[pre]:
        return
    fl = layer[pre]
    if fl == 1 or fl == 4:
        tl = fl
    elif fl == 2:
        tl = 1
    else:
        return
    fanout = w.shape[1]
    free_slot = -1
    for j in range(fanout):
        if not alive[pre, j]:
            free_slot = j
            break
    if free_slot < 0:
        return
    pre_count = 0
    for k in range(hidx.shape[0]):
        pre_count += history[hidx[k], pre]
    if pre_count <= 0:
        return
    best = -1.0
    best_post = -1
    for off in range(-radius, radius + 1):
        q = pre + off
        if q < starts[tl] or q >= starts[tl + 1] or q == pre or recent_count[q] <= 0:
            continue
        duplicate = False
        for j in range(fanout):
            if alive[pre, j] and post[pre, j] == q:
                duplicate = True
                break
        if duplicate:
            continue
        inter = 0
        post_count = 0
        for k in range(hidx.shape[0]):
            h = hidx[k]
            inter += history[h, pre] * history[h, q]
            post_count += history[h, q]
        denom = pre_count if pre_count < post_count else post_count
        if denom <= 0:
            continue
        corr = inter / denom
        if corr >= grow_thresh and corr > best:
            best = corr
            best_post = q
    if best_post < 0:
        return
    p_grow = 1.0 / (1.0 + math.exp(-(best - grow_thresh) / grow_temp))
    if rand_grow[pre] >= p_grow:
        return
    mag = grow_w_lo + (grow_w_hi - grow_w_lo) * rand_w[pre]
    post[pre, free_slot] = best_post
    new_delay = 1 + abs(pre - best_post) // 8
    if new_delay > max_delay:
        new_delay = max_delay
    delay[pre, free_slot] = new_delay
    w[pre, free_slot] = mag if ntype[pre] else -0.05 * mag
    trace_s[pre, free_slot] = 0.0
    last_active[pre, free_slot] = now
    alive[pre, free_slot] = True
    cuda.atomic.add(grown, 0, 1)


def fused_growth(core, spike):
    lo = max(0, core.t - core.activity_window + 1)
    hidx = torch.arange(lo, core.t + 1, device=core.device) % 100
    recent = core.history[hidx].sum(dim=0).to(torch.int32)
    starts = torch.tensor(core.starts, dtype=torch.int64, device=core.device)
    rand_grow = core._rand((core.n,), dtype=torch.float32)
    rand_w = core._rand((core.n,), dtype=torch.float32)
    grown = torch.zeros(1, dtype=torch.int64, device=core.device)
    arrays = [cuda.as_cuda_array(x) for x in
              (core.post, core.alive, spike, core.layer, starts, core.history, hidx, recent,
               core.ntype, core.trace_s, core.last_active, core.w, core.delay,
               rand_grow, rand_w, grown)]
    threads = 256
    blocks = (core.n + threads - 1) // threads
    _growth_kernel[blocks, threads](
        *arrays, core.t, core.sub_couple_dist, core.grow_thresh, core.grow_temp,
        core.grow_w_lo, core.grow_w_hi, core.max_delay)
    n = int(grown[0])
    core.total_grown += n
    core.conn_epoch += int(n > 0)
    return n


def fused_plasticity(core, spike):
    if core.device.type != 'cuda':
        raise RuntimeError('fused_plasticity requires CUDA')
    changed = torch.zeros(1, dtype=torch.int64, device=core.device)
    arrays = [cuda.as_cuda_array(x) for x in
              (core.post, core.alive, spike, core.last_spike, core.trace_n,
               core.ntype, core.trace_s, core.w, changed)]
    edges = core.w.numel()
    threads = 256
    blocks = (edges + threads - 1) // threads
    _plasticity_kernel[blocks, threads](
        *arrays, core.stdp_window, core.lr_stdp, core.a_plus, core.a_minus,
        core.tau_plus, core.tau_minus, core.trace_inc_s, core.post_mod_s,
        core.post_add_s, core.k_e, core.trace_max_s, core.trace_drop)
    return int(changed[0])
