# -*- coding: utf-8 -*-
"""probe_694_cid3_sig.py —— 逐拍打印 cid3 的视觉签名与属性，直看改判成因。"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, WEAK, _make_frame

SHAPES = ['circle', 'square', 'triangle']
AUDIOS = [LOW, HIGH, WEAK]
PAIRS = [('circle', 1), ('square', 2), ('triangle', 3), ('circle', 2),
         ('square', 1), ('circle', 4), ('triangle', 2), ('square', 4),
         ('triangle', 1), ('circle', 3), ('square', 3), ('triangle', 4)]
FRAMES = {(sh, co): _make_frame([(sh, co, 4 + (i % 3) * 4, 8, 4 if sh == 'circle' else 3)])
          for i, (sh, co) in enumerate(PAIRS)}

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_694'),
               scale_name='small', seed=1, core_overrides={'ts_enabled': False})
m = c.model; core = m.contract.core(); cm = m.contract.concept_mgr(); t = 0
for idx, pair in enumerate(PAIRS):
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(36):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
for _ in range(200):
    m.step(t, {}, credit=0); t += 1

for idx, pair in enumerate(PAIRS[:5]):
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(12):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
        oc = cm.concepts.get(3)
        if oc is None:
            print(f't={t} cid3 不存在'); continue
        vis = dict(list(sorted(oc['sig'].get('vision', {}).items(), key=lambda kv: -kv[1]))[:5])
        raw = dict(list(sorted(oc['raw'].get('vision', {}).items(), key=lambda kv: -kv[1]))[:5])
        print(f't={t} seg{idx+1}{pair} cid3 主导={cm._dominant_labels(oc["sig"])} '
              f'attrs=({oc["attrs"].get("vision_shape")},{oc["attrs"].get("vision_color")})')
        print(f'    sig={[(k, round(v,4)) for k,v in vis.items()]}')
        print(f'    raw={[(k, round(v,3)) for k,v in raw.items()]}')
