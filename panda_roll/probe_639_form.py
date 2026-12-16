# -*- coding: utf-8 -*-
"""probe_639_form.py —— 红圆暴露时核心簇形成诊断：有无新簇 vs 概念判定。

基础三对象后红圆暴露，逐 5 拍打印核心簇数 n_clusters 与概念数 n_concepts。
若簇增而概念不增 → 概念判定层问题；若簇不增 → 深层未为新组合募集独立表征。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame, snapshot)

RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_639'),
               scale_name='small', core_overrides={'ts_enabled': False})
m = c.model
t = 0

def feed(frame, audio, n):
    global t
    for i in range(n):
        m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
        t += 1

feed(FRAME_CIRCLE, LOW, 40)
feed(FRAME_SQUARE, HIGH, 40)
feed(FRAME_TRIANGLE, WEAK, 40)
s = snapshot(m, t)
print(f'基础三对象后 t={t} n_clusters={s["n_clusters"]} n_concepts={s["n_concepts"]}')
print('各簇 members 数 =', {cid: len(cl["members"]) for cid, cl in m.model.core.clusters().items()})

print('\n红圆暴露（逐5拍看簇/概念）：')
for k in range(8):
    feed(RED_CIRCLE, HIGH, 5)
    s = snapshot(m, t)
    cl = m.model.core.clusters()
    print(f'  t={t} n_clusters={s["n_clusters"]} n_concepts={s["n_concepts"]} '
          f'簇members={[len(x["members"]) for x in cl.values()]}')
print('\n概念属性 =', [(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
                  for oc in m.contract.concepts().values()])
