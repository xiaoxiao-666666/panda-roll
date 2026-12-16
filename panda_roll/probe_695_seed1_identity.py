# -*- coding: utf-8 -*-
"""probe_695_seed1_identity.py —— 只读：学完12组合→静默200拍后逐概念快照。

用途：定位 seed=1 长静默后“身份数=11、前段命中 triangle_3”是哪个锚点掉了身份
或被回并吞掉；只读，不改任何状态。
"""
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

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_695'), scale_name='small',
               seed=seed, core_overrides={'ts_enabled': False})
m = c.model; cm = m.contract.concept_mgr(); t = 0
for pair in PAIRS:
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(36):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1


def dump(tag):
    con = m.contract.concepts()
    ids = [(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color')) for oc in con.values()]
    print(f'--- {tag} 概念={len(con)} 去重身份={len(set(ids))}')
    for cid, oc in sorted(con.items()):
        print(f'   cid={cid} attrs=({oc["attrs"].get("vision_shape")},'
              f'{oc["attrs"].get("vision_color")}) 主导={cm._dominant_labels(oc["sig"])} '
              f'born={oc["born"]} last={oc["last_active"]} size={len(oc["cluster_ids"])} '
              f'status={oc["status"]}')


dump('学习末')
SIL = int(os.environ.get('SIL', '200'))
for _ in range(SIL):
    m.step(t, {}, credit=0); t += 1
dump(f'静默{SIL}后')
for idx, pair in enumerate(PAIRS):
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(12):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
    dump(f'复现段{idx + 1} {pair}')
