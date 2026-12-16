# -*- coding: utf-8 -*-
"""#733：30 万原生核心块大小/精度实测与逐阶段热点。"""
import gc
import json
import os
import time
import sys
import numpy as np
import torch
from native_event_core import NativeEventCore

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')


def sync():
    torch.cuda.synchronize()


def one(block, dtype=torch.float64, ticks=15, drive=0.02, syn_dtype=None, fused=False):
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    core = NativeEventCore(n=300000, fanout=64, device='cuda', dtype=dtype,
                           seed=300730, block=block, plasticity=True, syn_dtype=syn_dtype,
                           fused_plasticity=fused)
    rows = []
    try:
        for t in range(ticks):
            sync(); q = time.perf_counter()
            r = core.step(drive_rate=drive)
            sync(); ms = (time.perf_counter() - q) * 1000
            rows.append({'tick': t, 'ms': ms, **r})
            if not r['ok']:
                break
        good = rows[5:]
        result = {'block': block, 'dtype': str(dtype), 'syn_dtype': str(core.syn_dtype),
                  'fused': fused, 'ticks': len(rows),
                  'mean_ms_after_warmup': float(np.mean([r['ms'] for r in good])),
                  'p95_ms_after_warmup': float(np.percentile([r['ms'] for r in good], 95)),
                  'fired': core.total_fired, 'released': core.total_released,
                  'stdp': sum(r['stdp_changed'] for r in rows),
                  'peak_GB': torch.cuda.max_memory_allocated() / 1e9,
                  'persistent_GB': core.persistent_bytes / 1e9,
                  'finite': bool(torch.isfinite(core.w).all() and torch.isfinite(core.trace_s).all()),
                  'failure': None if rows[-1]['ok'] else rows[-1]['reason'], 'rows': rows}
    except torch.cuda.OutOfMemoryError as e:
        result = {'block': block, 'dtype': str(dtype), 'failure': 'OOM', 'error': str(e)}
    print('VARIANT', {k: v for k, v in result.items() if k != 'rows'}, flush=True)
    del core
    gc.collect(); torch.cuda.empty_cache()
    return result


def profile(block):
    core = NativeEventCore(n=300000, fanout=64, device='cuda', dtype=torch.float64,
                           seed=300731, block=block, plasticity=True)
    for _ in range(8):
        core.step(drive_rate=0.02)
    stages = {}
    idx = core.t % core.max_delay
    sync(); q = time.perf_counter()
    exc = core.pending_exc[idx].clone(); inh = core.pending_inh[idx].clone()
    core.pending_exc[idx].zero_(); core.pending_inh[idx].zero_()
    exc += (core._rand((core.n,), dtype=torch.float32) < 0.02).to(core.dtype) * 18.0
    spike = core.lif_step(exc, inh)
    core.history[core.t % 100] = spike
    sync(); stages['drive_lif_ms'] = (time.perf_counter() - q) * 1000
    q = time.perf_counter(); changed = core._plasticity(spike); sync()
    stages['plasticity_ms'] = (time.perf_counter() - q) * 1000
    q = time.perf_counter(); released = core._emit(spike); sync()
    stages['emit_ms'] = (time.perf_counter() - q) * 1000
    q = time.perf_counter(); core._homeostatic_threshold(); sync()
    stages['homeo_ms'] = (time.perf_counter() - q) * 1000
    stages['block'] = block; stages['changed'] = changed; stages['released'] = released
    print('PROFILE', stages, flush=True)
    del core
    gc.collect(); torch.cuda.empty_cache()
    return stages


if __name__ == '__main__':
    mixed = len(sys.argv) > 1 and sys.argv[1] == 'mixed'
    fused = len(sys.argv) > 1 and sys.argv[1] == 'fused'
    if fused:
        results = [one(65536, dtype=torch.float64, syn_dtype=torch.float32, fused=True),
                   one(65536, dtype=torch.float64, syn_dtype=torch.float64, fused=True)]
    elif mixed:
        results = [one(65536, dtype=torch.float64, syn_dtype=torch.float32),
                   one(131072, dtype=torch.float64, syn_dtype=torch.float32),
                   one(65536, dtype=torch.float32, syn_dtype=torch.float32)]
    else:
        results = [one(b) for b in (8192, 16384, 32768, 65536, 131072)]
    valid = [r for r in results if not r.get('failure')]
    best = min(valid, key=lambda r: r['mean_ms_after_warmup'])
    prof = None if (mixed or fused) else profile(best['block'])
    result = {'round': '#733', 'n': 300000, 'variants': results,
              'best_block': best['block'], 'best_mean_ms': best['mean_ms_after_warmup'],
              'target_50ms': best['mean_ms_after_warmup'] <= 50.0, 'profile_best': prof}
    name = ('native_733_fused_sweep.json' if fused else
            'native_733_mixed_sweep.json' if mixed else 'native_733_block_sweep.json')
    with open(os.path.join(OUT, name), 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print('SUMMARY', {k: v for k, v in result.items() if k not in ('variants', 'profile_best')}, flush=True)
