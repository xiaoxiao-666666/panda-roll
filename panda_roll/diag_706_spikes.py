# -*- coding: utf-8 -*-
"""diag_706_spikes.py —— 按周期相位归因单拍延迟尖峰（只读诊断）"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tenn_runtime import TENNRuntime            # noqa: E402
from probe_706_eng import _scene, _tone         # noqa: E402


def main(scale='large', seed=1, ticks=80):
    rt = TENNRuntime(scale=scale, seed=seed)
    core = rt.model.contract.core()
    flow = core.flow
    for i in range(10):
        rt.step(vision=_scene(i), audio=_tone(300.0))
    rows = []
    for i in range(ticks):
        t = rt.t
        t0 = time.perf_counter()
        rt.step(vision=_scene(i), audio=_tone(300.0 + 100.0 * (i % 2)))
        ms = (time.perf_counter() - t0) * 1000.0
        tags = []
        if (t + flow.phase_scaling) % flow.scaling_period == 0:
            tags.append('scale')
        if (t + flow.phase_homeo) % flow.homeo_period == 0:
            tags.append('homeo')
        if (t + flow.phase_grow) % flow.grow_period == 0:
            tags.append('grow')
        if (t + flow.phase_prune) % flow.prune_period == 0:
            tags.append('prune')
        if (t + flow.phase_cluster) % flow.repr_cluster_period == 0:
            tags.append('cluster')
        if (t + flow.phase_match) % flow.repr_match_period == 0:
            tags.append('match')
        cm = rt.concept
        if (t + cm.form_phase) % cm.form_period == 0:
            tags.append('concept')
        rows.append((t, ms, tags))
    base = np.array([r[1] for r in rows if not r[2]])
    print('基线拍（无周期任务）: n=%d mean=%.1f p95=%.1f max=%.1f'
          % (len(base), base.mean(), np.percentile(base, 95), base.max()))
    from collections import defaultdict
    agg = defaultdict(list)
    for t, ms, tags in rows:
        for tg in (tags or ['-']):
            agg[tg].append(ms)
    for tg, v in sorted(agg.items(), key=lambda kv: -np.mean(kv[1])):
        print('  %-8s n=%3d mean=%6.1f max=%6.1f'
              % (tg, len(v), float(np.mean(v)), float(np.max(v))))
    # 最常见组合
    comb = defaultdict(list)
    for t, ms, tags in rows:
        comb['+'.join(tags) or '-'].append(ms)
    print('  -- 组合 --')
    for k, v in sorted(comb.items(), key=lambda kv: -np.mean(kv[1]))[:8]:
        print('  %-24s n=%2d mean=%6.1f max=%6.1f' % (k, len(v), float(np.mean(v)), float(np.max(v))))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'large',
         int(sys.argv[2]) if len(sys.argv) > 2 else 1,
         int(sys.argv[3]) if len(sys.argv) > 3 else 80)
