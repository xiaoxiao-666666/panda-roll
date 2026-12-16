# -*- coding: utf-8 -*-
"""probe_670_yellow_l1.py —— 失败 seed 下黄圆 L1 发放与旧簇覆盖分析。

seed=1（黄圆未独立），黄圆暴露后统计 L1 累计发放神经元、被旧簇覆盖的部分、
旧簇未覆盖的新发放部分，判断缺口在并入判据还是 L0→L1 募集。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame)

RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])
BLUE_SQUARE = _make_frame([('square', 1, 8, 8, 3)])
YELLOW_CIRCLE = _make_frame([('circle', 4, 8, 8, 4)])

for seed in (1, 2):
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_670'),
                   scale_name='small', seed=seed,
                   core_overrides={'ts_enabled': False})
    m = c.model
    core = m.contract.core()
    t = 0

    def feed(frame, audio, n):
        global t
        for i in range(n):
            m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
            t += 1

    feed(FRAME_CIRCLE, LOW, 40)
    feed(FRAME_SQUARE, HIGH, 40)
    feed(FRAME_TRIANGLE, WEAK, 40)
    feed(RED_CIRCLE, HIGH, 40)
    feed(BLUE_SQUARE, LOW, 40)
    feed(YELLOW_CIRCLE, LOW, 40)

    win = list(core.repr.l1_window)
    fired = set().union(*win) if win else set()
    old = set()
    for x in core.repr.clusters.values():
        old |= x['members']
    covered = fired & old
    fresh = fired - old
    objs = [(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
            for oc in m.contract.concepts().values()]
    print(f'\nseed={seed} 概念={objs}')
    print(f'  黄圆L1累计发放 n={len(fired)} 被旧簇覆盖={len(covered)} 旧簇未覆盖新发放={len(fresh)}')
    print(f'  未覆盖新发放神经元={sorted(fresh)}')
