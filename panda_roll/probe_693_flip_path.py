# -*- coding: utf-8 -*-
"""probe_693_flip_path.py —— 在 t=675 前后逐集群打印归属决策，锁定 cid3 被改判路径。

包装 _sig_exclusive / _pathway_match：记录每个候选概念的匹配分与互斥判定；
在 t in {670..680} 打印全部调用，配合 form_concepts 前后的 sig 变化。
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

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_693'),
               scale_name='small', seed=1, core_overrides={'ts_enabled': False})
m = c.model; core = m.contract.core(); cm = m.contract.concept_mgr(); t = 0
for idx, pair in enumerate(PAIRS):
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(36):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
for _ in range(200):
    m.step(t, {}, credit=0); t += 1

orig_match = cm._pathway_match
orig_form = cm.form_concepts
LOG = {'on': True}


def wrapped_match(members, oc, ocid):
    s = orig_match(members, oc, ocid)
    if LOG['on']:
        print(f'    [match] t={cm.t} cid={ocid} {cm._dominant_labels(oc["sig"])} score={s:.3f} '
              f'成员n={len(members)}')
    return s


def wrapped_form():
    if not LOG['on']:
        return orig_form()
    print(f'  [form] t={cm.t} 起始 cid3={cm._dominant_labels(cm.concepts[3]["sig"]) if 3 in cm.concepts else None}')
    res = orig_form()
    if 3 in cm.concepts:
        print(f'  [form] t={cm.t} 结束 cid3={cm._dominant_labels(cm.concepts[3]["sig"])} '
              f'sig={dict(list(sorted(cm.concepts[3]["sig"].get("vision", {}).items(), key=lambda kv: -kv[1]))[:4])}')
    return res


cm._pathway_match = wrapped_match
cm.form_concepts = wrapped_form

for idx, pair in enumerate(PAIRS[:5]):
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(12):
        LOG['on'] = (idx == 3 and i >= 1)   # 段4 从第 2 拍开始开日志
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
LOG['on'] = False
