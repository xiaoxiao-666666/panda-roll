# -*- coding: utf-8 -*-
"""#731 原生结构功能规模整链压测。"""
import gc
import json
import os
import sys
import time
import numpy as np
import torch
from native_event_core import NativeEventCore

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')


def run(n=30000, ticks=100):
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    c = NativeEventCore(n=n, fanout=64, device='cuda', dtype=torch.float64,
                        seed=731000 + n, block=65536, fused_plasticity=True,
                        structural=True, initial_occupancy=0.75, fused_structure=True)
    initial_in = c._incoming_sum(c.alive.long())
    rows = []
    for t in range(ticks):
        torch.cuda.synchronize(); q = time.perf_counter()
        r = c.step(drive_rate=0.02)
        torch.cuda.synchronize(); ms = (time.perf_counter() - q) * 1000
        rows.append({'tick': t, 'ms': ms, **r})
        if t % 10 == 9 or not r['ok']:
            print('TICK', n, rows[-1], flush=True)
        if not r['ok']:
            break
    final_in = c._incoming_sum(c.alive.long())
    required = initial_in.clamp(max=2)
    good = [r for r in rows if r['ok']]
    result = {'round': '#731', 'n': n, 'ticks': len(good), 'rows': rows,
              'mean_ms': float(np.mean([r['ms'] for r in good[5:]])),
              'p95_ms': float(np.percentile([r['ms'] for r in good[5:]], 95)),
              'grown': c.total_grown, 'pruned': c.total_pruned, 'scaled': c.total_scaled,
              'alive_edges': int(c.alive.sum()), 'fired': c.total_fired,
              'released': c.total_released, 'conn_epoch': c.conn_epoch,
              'persistent_GB': c.persistent_bytes / 1e9,
              'peak_GB': torch.cuda.max_memory_allocated() / 1e9,
              'min_degree_protected': bool((final_in >= required).all()),
              'min_out_protected': bool((c.alive.sum(dim=1)[c.layer != 5] >= 1).all()),
              'finite': bool(torch.isfinite(c.w).all() and torch.isfinite(c.trace_s).all())}
    result['pass'] = (len(good) == ticks and result['finite'] and result['min_degree_protected']
                      and result['min_out_protected'])
    path = os.path.join(OUT, 'native_731_structural_scale_%d.json' % n)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print('RESULT', {k: v for k, v in result.items() if k != 'rows'}, flush=True)
    del c
    gc.collect(); torch.cuda.empty_cache()
    if not result['pass']:
        raise AssertionError({k: v for k, v in result.items() if k != 'rows'})
    return result


if __name__ == '__main__':
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 30000,
        int(sys.argv[2]) if len(sys.argv) > 2 else 100)
