# -*- coding: utf-8 -*-
"""probe_664_combo_form.py —— 卡住的连续组合（蓝方/黄圆）核心簇形成诊断。

复刻 649（autoname 开）：蓝圆→红方→绿三角→红圆→蓝方→黄圆。
在蓝方、黄圆阶段逐 5 拍打印核心簇数、各簇 members/签名、概念数。
判读：簇不增 = 深层未为新组合募集独立簇（被已有簇吸收）；
      簇增而概念不增 = 概念判定层把新簇归并掉。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame)

RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])
BLUE_SQUARE = _make_frame([('square', 1, 8, 8, 3)])
YELLOW_CIRCLE = _make_frame([('circle', 4, 8, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_664'),
               scale_name='small',
               core_overrides={'ts_enabled': False, 'autoname_enabled': True})
m = c.model
t = 0
cm = m.contract.concept_mgr()


def feed(frame, audio, n):
    global t
    for i in range(n):
        m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
        t += 1


def dump(tag):
    cl = m.model.core.clusters()
    rows = []
    for cid, x in cl.items():
        sig, _ = cm._signature_of(x['members'])
        lab = cm._dominant_labels(sig) if sig else None
        rows.append((len(x['members']), lab))
    objs = [(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
            for oc in m.contract.concepts().values()]
    print(f'  [{tag}] t={t} n_clusters={len(cl)} n_concepts={len(objs)}')
    print(f'        簇(members,label)={rows}')
    print(f'        概念={objs}')


feed(FRAME_CIRCLE, LOW, 40)
feed(FRAME_SQUARE, HIGH, 40)
feed(FRAME_TRIANGLE, WEAK, 40)
feed(RED_CIRCLE, HIGH, 40)
print('=== 蓝方暴露（square,color_1）逐 5 拍 ===')
for k in range(8):
    feed(BLUE_SQUARE, LOW, 5)
    dump('蓝方')
print('\n=== 黄圆暴露（circle,color_4）逐 5 拍 ===')
for k in range(8):
    feed(YELLOW_CIRCLE, LOW, 5)
    dump('黄圆')
