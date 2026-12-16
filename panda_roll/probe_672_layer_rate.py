# -*- coding: utf-8 -*-
"""probe_672_layer_rate.py —— 各阶段 L0/L1 发放率对照。

分阶段记录末 10 拍 L0、L1 发放神经元数与有发放拍数，定位黄圆段静默发生在哪一层。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame)

RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])
BLUE_SQUARE = _make_frame([('square', 1, 8, 8, 3)])
YELLOW_CIRCLE = _make_frame([('circle', 4, 8, 8, 4)])

STAGES = [('蓝圆', FRAME_CIRCLE, LOW), ('红方', FRAME_SQUARE, HIGH),
          ('绿三角', FRAME_TRIANGLE, WEAK), ('红圆', RED_CIRCLE, HIGH),
          ('蓝方', BLUE_SQUARE, LOW), ('黄圆', YELLOW_CIRCLE, LOW)]

for seed in (1, 3):
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_672'),
                   scale_name='small', seed=seed,
                   core_overrides={'ts_enabled': False})
    m = c.model
    core = m.contract.core()
    t = 0
    print(f'\nseed={seed}')
    for tag, frame, audio in STAGES:
        l0_active = l1_active = 0
        l0_union = set(); l1_union = set()
        for i in range(40):
            m.step(t, {'vision': frame, 'audio': audio[t % len(audio)]}, credit=0)
            t += 1
            f0 = core.flow.layer_fire_sets.get(0, [])
            f1 = core.flow.layer_fire_sets.get(1, [])
            if i >= 30:
                l0_active += int(len(f0) > 0); l1_active += int(len(f1) > 0)
                l0_union |= set(f0); l1_union |= set(f1)
        print(f'  [{tag}] 末10拍 L0活跃={l0_active}/10 并集={len(l0_union)} | '
              f'L1活跃={l1_active}/10 并集={len(l1_union)}')
