# -*- coding: utf-8 -*-
"""#709 单进程净计时：同一负载下各 L1 宽度的单拍耗时（排除并行争核影响）。"""
import os
import sys
import time

sys.path.insert(0, r'..')
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from probe_708_open_world import shape_frame  # noqa: E402
from probe_709_concept_capacity import make, scaled_conn_prob  # noqa: E402

TICKS = 40


def bench(l1):
    t0 = time.time()
    m = make(l1, 'bench_%d' % l1)
    init = time.time() - t0
    objs = [('circle', 1), ('square', 2), ('triangle', 3), ('star5', 4)]
    frames = [shape_frame(s, c) for s, c in objs]
    t0 = time.time()
    for t in range(TICKS):
        m.step(t, {'vision': frames[t % len(frames)],
                   'text': 'w%d' % (t % 4)}, credit=0)
    dt = time.time() - t0
    print('L1=%5d  init %5.1fs  单拍 %7.1f ms  突触 %6d'
          % (l1, init, 1000.0 * dt / TICKS, m.model.core.synapse_count()))


if __name__ == '__main__':
    for a in sys.argv[1:]:
        bench(int(a))
