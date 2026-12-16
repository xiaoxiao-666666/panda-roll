# -*- coding: utf-8 -*-
"""probe_677_autoname_seed.py —— 自主命名回路多 seed 组合分化复测。"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame)
RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])
BLUE_SQUARE = _make_frame([('square', 1, 8, 8, 3)])
YELLOW_CIRCLE = _make_frame([('circle', 4, 8, 8, 4)])
STAGES = [('蓝圆', FRAME_CIRCLE, LOW, ('circle', 'color_1')),
          ('红方', FRAME_SQUARE, HIGH, ('square', 'color_2')),
          ('绿三角', FRAME_TRIANGLE, WEAK, ('triangle', 'color_3')),
          ('红圆', RED_CIRCLE, HIGH, ('circle', 'color_2')),
          ('蓝方', BLUE_SQUARE, LOW, ('square', 'color_1')),
          ('黄圆', YELLOW_CIRCLE, LOW, ('circle', 'color_4'))]
for seed in (1, 2, 3):
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_677'),
                   scale_name='small', seed=seed,
                   core_overrides={'ts_enabled': False, 'autoname_enabled': True})
    m = c.model; t = 0; hits = []
    for tag, frame, audio, expect in STAGES:
        for i in range(48):
            m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
            t += 1
        objs = {(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
                for oc in m.contract.concepts().values()}
        hits.append(expect in objs)
        print(f'seed={seed} {tag}={"✓" if hits[-1] else "✗"}', flush=True)
    print(f'RESULT seed={seed} autoname_hits={sum(hits)}/{len(hits)} '
          f'named={m.autonomous_naming.summary()["autonamed"]}', flush=True)
