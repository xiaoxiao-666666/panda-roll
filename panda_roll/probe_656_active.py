# -*- coding: utf-8 -*-
"""probe_656_active.py —— 复现时核心成簇与概念活跃诊断。

教学蓝圆/红圆后给蓝圆图，逐拍看 core.clusters() 数量、各概念 last_active/active/
status，定位为什麽 active_concepts() 为空（复现是否重新激活了概念）。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, _make_frame

BLUE_CIRCLE = _make_frame([('circle', 1, 8, 8, 4)])
RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_656'),
               scale_name='small', core_overrides={'ts_enabled': False})
m = c.model
t = 0

def teach(frame, audio, text, n=48):
    global t
    for i in range(n):
        ext = {'vision': frame, 'audio': audio[i % len(audio)]}
        if i % 6 == 0:
            ext['text'] = text
        m.step(t, ext, credit=0)
        t += 1

teach(BLUE_CIRCLE, LOW, 'this is the blue circle')
teach(RED_CIRCLE, HIGH, 'this is the red circle')
print('教学后概念数 =', len(m.contract.concepts()), ' t =', t)

cm = m.contract.concept_mgr()
core = cm.core

print('\n=== 复现蓝圆：核心成簇与概念活跃 ===')
for i in range(12):
    m.step(t, {'vision': BLUE_CIRCLE, 'audio': LOW[i % len(LOW)]}, credit=0)
    t += 1
    ncl = len(core.clusters())
    acts = [(cid, m.contract.concepts()[cid]['attrs'].get('vision_color'),
             round(m.contract.concepts()[cid].get('active', 0), 3),
             m.contract.concepts()[cid]['last_active'],
             m.contract.concepts()[cid]['status'])
            for cid in m.contract.concepts()]
    print(f'  t={t} 核心簇数={ncl} 概念={acts}')
