# -*- coding: utf-8 -*-
"""probe_700_profile.py —— 每拍热点画像（只读测量），决定 GPU 化范围。"""
import os, sys, cProfile, pstats, io
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, WEAK, _make_frame, SCALES

SHAPES = ['circle', 'square', 'triangle']
AUDIOS = [LOW, HIGH, WEAK]
PAIRS = [('circle', 1), ('square', 2), ('triangle', 3), ('circle', 2)]
FRAMES = {(sh, co): _make_frame([(sh, co, 4 + (i % 3) * 4, 8, 4 if sh == 'circle' else 3)])
          for i, (sh, co) in enumerate(PAIRS)}

scale = sys.argv[1] if len(sys.argv) > 1 else 'small'
ov = dict(SCALES[scale].get('core_overrides') or {}); ov['ts_enabled'] = False
c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_700'), scale_name=scale,
               seed=1, core_overrides=ov)
m = c.model


def work():
    t = 0
    for pair in PAIRS:
        audio = AUDIOS[SHAPES.index(pair[0])]
        for i in range(36):
            m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
            t += 1
    for _ in range(60):
        m.step(t, {}, credit=0); t += 1


pr = cProfile.Profile()
pr.enable()
work()
pr.disable()
s = io.StringIO()
ps = pstats.Stats(pr, stream=s).sort_stats('cumulative')
ps.print_stats(28)
print(s.getvalue())
