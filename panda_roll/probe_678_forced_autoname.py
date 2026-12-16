# -*- coding: utf-8 -*-
"""probe_678_forced_autoname.py —— delay=0 强制自主命名，实际走文本锚定通路。"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame)
STAGES = [('蓝圆', FRAME_CIRCLE, LOW, ('circle', 'color_1')),
          ('红方', FRAME_SQUARE, HIGH, ('square', 'color_2')),
          ('绿三角', FRAME_TRIANGLE, WEAK, ('triangle', 'color_3')),
          ('红圆', _make_frame([('circle', 2, 8, 8, 4)]), HIGH, ('circle', 'color_2')),
          ('蓝方', _make_frame([('square', 1, 8, 8, 3)]), LOW, ('square', 'color_1')),
          ('黄圆', _make_frame([('circle', 4, 8, 8, 4)]), LOW, ('circle', 'color_4'))]
for seed in (1, 3):
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_678'),
                   scale_name='small', seed=seed,
                   core_overrides={'ts_enabled': False, 'autoname_enabled': True,
                                   'autoname_delay': 0})
    m = c.model; t = 0; hits = []
    for tag, frame, audio, expect in STAGES:
        for i in range(40):
            m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
            t += 1
        objs = {(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
                for oc in m.contract.concepts().values()}
        hits.append(expect in objs)
    summary = m.autonomous_naming.summary()
    ok = all(hits) and summary['log_len'] > 0
    print(f'RESULT seed={seed} forced_autoname={"PASS" if ok else "FAIL"} '
          f'hits={hits} log_len={summary["log_len"]} named={summary["autonamed"]}', flush=True)
