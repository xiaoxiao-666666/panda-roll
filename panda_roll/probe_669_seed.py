# -*- coding: utf-8 -*-
"""probe_669_seed.py —— 纯自主组合分化多 seed 稳定性复测。

复刻 638 流程，跑多个 seed，统计每个对象独立情况与黄圆独立率，判断 638 的黄圆
✓ 是稳定结果还是单次随机。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame)

RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])
BLUE_SQUARE = _make_frame([('square', 1, 8, 8, 3)])
YELLOW_CIRCLE = _make_frame([('circle', 4, 8, 8, 4)])

STAGES = [
    ('蓝圆', FRAME_CIRCLE, LOW, ('circle', 'color_1')),
    ('红方', FRAME_SQUARE, HIGH, ('square', 'color_2')),
    ('绿三角', FRAME_TRIANGLE, WEAK, ('triangle', 'color_3')),
    ('红圆', RED_CIRCLE, HIGH, ('circle', 'color_2')),
    ('蓝方', BLUE_SQUARE, LOW, ('square', 'color_1')),
    ('黄圆', YELLOW_CIRCLE, LOW, ('circle', 'color_4')),
]
SEEDS = [20261209, 1, 2, 3]
STEPS = 40

yellow_hit = 0
for seed in SEEDS:
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_669'),
                   scale_name='small', seed=seed,
                   core_overrides={'ts_enabled': False})
    m = c.model
    t = 0
    hits = []
    for tag, frame, audio, expect in STAGES:
        for i in range(STEPS):
            m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
            t += 1
        objs = {(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
                for oc in m.contract.concepts().values()}
        ok = expect in objs
        hits.append(ok)
    yellow_hit += int(hits[-1])
    print(f'seed={seed}: ' + ' '.join(f'{t}{"✓" if h else "✗"}' for (t, *_), h in zip(STAGES, hits)))

print(f'\n黄圆独立率 = {yellow_hit}/{len(SEEDS)}')
