# -*- coding: utf-8 -*-
"""probe_730_native_scale.py — 原生核心标量等价 + 3万/10万/30万真实规模测试。"""
import gc
import json
import math
import os
import sys
import time

import numpy as np
import torch

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(ROOT, 'tenn_core_v2'))
from native_event_core import NativeEventCore
from neuron import LIFNeuron

OUT = os.path.join(BASE, 'outputs')
os.makedirs(OUT, exist_ok=True)


def sync(core):
    if core.device.type == 'cuda':
        torch.cuda.synchronize()


def equivalence(device='cuda', n=64, ticks=100):
    core = NativeEventCore(n=n, fanout=4, device=device, dtype=torch.float64,
                           seed=730, block=16, plasticity=False)
    scalar = []
    for i in range(n):
        lay = int(core.layer[i])
        typ = 'E' if int(core.ntype[i]) else 'I'
        tau_m = -1.0 / math.log(1.0 - float(core.k_leak[i]))
        x = LIFNeuron(i, lay, typ, {
            'tau_m': tau_m, 'tau_inh': 6.0, 'tau_quiet': 200.0,
            'v_thr0': float(core.v_thr0[i]), 'refrac_dur': 1,
            'theta_step': 0.01,
        })
        x.v_exc = float(core.v_exc[i]); x.v_quiet = float(core.v_quiet[i])
        x.g_inh = float(core.g_inh[i]); x.trace = float(core.trace_n[i])
        x.theta = float(core.theta[i]); x.refrac = int(core.refrac[i])
        x.state = int(core.state[i]); x.last_spike_step = int(core.last_spike[i])
        x.refresh_constants()
        scalar.append(x)
    rng = np.random.default_rng(730)
    spike_bad = state_bad = 0
    max_v = max_tr = 0.0
    for t in range(ticks):
        exc = rng.uniform(0, 7, n) * (rng.random(n) < 0.35)
        inh = rng.uniform(0, 1.5, n) * (rng.random(n) < 0.25)
        gt = torch.tensor(exc, dtype=torch.float64, device=core.device)
        gi = torch.tensor(inh, dtype=torch.float64, device=core.device)
        core.t = t
        sp = core.lif_step(gt, gi).cpu().numpy()
        st = core.state.cpu().numpy()
        ve = core.v_exc.cpu().numpy()
        tr = core.trace_n.cpu().numpy()
        for i, x in enumerate(scalar):
            x.now = t
            s = x.step_fast(float(exc[i]), float(inh[i]))
            x.update_trace(bool(exc[i] > 0), s == 1)
            spike_bad += int(s != int(sp[i]))
            state_bad += int(x.state != int(st[i]))
            max_v = max(max_v, abs(x.v_exc - float(ve[i])))
            max_tr = max(max_tr, abs(x.trace - float(tr[i])))
    ok = spike_bad == 0 and state_bad == 0 and max_v < 1e-9 and max_tr < 1e-9
    result = {'test': 'scalar_lif_equivalence', 'device': device, 'n': n, 'ticks': ticks,
              'spike_mismatch': spike_bad, 'state_mismatch': state_bad,
              'max_abs_v': max_v, 'max_abs_trace': max_tr, 'pass': ok}
    print('EQUIV', json.dumps(result, ensure_ascii=False), flush=True)
    with open(os.path.join(OUT, 'native_730_equiv_%s.json' % device), 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    if not ok:
        raise AssertionError(result)
    del core, scalar
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()


def scale(n, ticks=30, fanout=64, drive=0.0005, plasticity=True):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    core = NativeEventCore(n=n, fanout=fanout, device='cuda', dtype=torch.float64,
                           seed=730 + n, block=8192, plasticity=plasticity)
    sync(core)
    init_s = time.perf_counter() - t0
    free0, total0 = torch.cuda.mem_get_info()
    print('INIT', {'n': n, 'synapses': n * fanout, 'sizes': core.sizes,
                   'persistent_GB': core.persistent_bytes / 1e9,
                   'init_s': init_s, 'free_GB': free0 / 1e9}, flush=True)
    rows = []
    failure = None
    for k in range(ticks):
        sync(core); q0 = time.perf_counter()
        r = core.step(drive_rate=drive)
        sync(core)
        ms = (time.perf_counter() - q0) * 1000
        row = {'tick': k, 'ms': ms, **r}
        rows.append(row)
        print('TICK', n, row, flush=True)
        if not r['ok']:
            failure = r['reason']
            break
    good = [r['ms'] for r in rows if r['ok']]
    result = {
        'round': '#730', 'n': n, 'fanout': fanout, 'synapses_allocated': n * fanout,
        'layer_sizes': core.sizes, 'ticks_requested': ticks, 'ticks_completed': len(good),
        'drive_rate': drive, 'plasticity': plasticity, 'init_seconds': init_s,
        'persistent_bytes': core.persistent_bytes,
        'persistent_GB': core.persistent_bytes / 1e9,
        'peak_allocated_GB': torch.cuda.max_memory_allocated() / 1e9,
        'peak_reserved_GB': torch.cuda.max_memory_reserved() / 1e9,
        'free_after_GB': torch.cuda.mem_get_info()[0] / 1e9,
        'mean_ms_per_tick': float(np.mean(good)) if good else None,
        'p95_ms_per_tick': float(np.percentile(good, 95)) if good else None,
        'total_fired': core.total_fired, 'total_released': core.total_released,
        'state_counts_quiet_exc_inh': core.state_counts(),
        'theta_minmax': [float(core.theta.min()), float(core.theta.max())],
        'trace_s_minmax': [float(core.trace_s.min()), float(core.trace_s.max())],
        'finite': bool(torch.isfinite(core.v_exc).all() and torch.isfinite(core.trace_s).all()),
        'failure': failure, 'rows': rows,
        'scope': '固定拓扑原生三态 LIF 核心；含延迟/量子释放/突触迹/STDP/阈值稳态；不含高层概念账本、生长修剪与突触稳态缩放',
    }
    result['pass_core_stress'] = failure is None and len(good) == ticks and result['finite']
    path = os.path.join(OUT, 'native_730_scale_%d_f%d_d%g_p%d.json' %
                        (n, fanout, drive, int(plasticity)))
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print('RESULT', n, {k: v for k, v in result.items() if k != 'rows'}, flush=True)
    del core
    gc.collect(); torch.cuda.empty_cache()
    return result


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'equiv'
    if mode == 'equiv':
        equivalence('cuda')
    elif mode == 'scale':
        scale(int(sys.argv[2]) if len(sys.argv) > 2 else 30000,
              int(sys.argv[3]) if len(sys.argv) > 3 else 30,
              int(sys.argv[4]) if len(sys.argv) > 4 else 64,
              float(sys.argv[5]) if len(sys.argv) > 5 else 0.0005,
              bool(int(sys.argv[6])) if len(sys.argv) > 6 else True)
    else:
        raise SystemExit('usage: equiv | scale N TICKS FANOUT DRIVE PLASTICITY')
