# -*- coding: utf-8 -*-
"""probe_674_ablate.py —— L1 衰减四臂消融：稳态缩权 × 长静默硬剪。"""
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
VARIANTS = {
    'BASE': {},
    'NO_SCALE': {'beta_scaling': 0.0},
    'NO_HARD_PRUNE': {'prune_silent_limit': 1000000000},
    'BOTH': {'beta_scaling': 0.0, 'prune_silent_limit': 1000000000},
}
for name, extra in VARIANTS.items():
    for seed in (1, 3):
        cfg = {'ts_enabled': False}; cfg.update(extra)
        c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_674'),
                       scale_name='small', seed=seed, core_overrides=cfg)
        m = c.model; core = m.contract.core(); t = 0; hits = []; rates = []
        for tag, frame, audio, expect in STAGES:
            recent = []
            for i in range(40):
                m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
                t += 1
                recent.append(len(core.l1_fired_last()))
            objs = {(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
                    for oc in m.contract.concepts().values()}
            hits.append(expect in objs)
            rates.append(round(sum(recent[-10:]) / 10.0, 2))
        l01 = [s for s in core.topo.iter_synapses() if s.from_layer == 0 and s.to_layer == 1]
        meanw = sum(s.w for s in l01) / max(1, len(l01))
        print(f'{name:13s} seed={seed} hits={"".join("1" if x else "0" for x in hits)} '
              f'L1均发/拍={rates} L01边={len(l01)} 均权={meanw:.3f} 总边={core.topo.total_connections()}',
              flush=True)
