# -*- coding: utf-8 -*-
"""probe_657_spike.py —— 复现时核心是否被视觉激活发放。

教学蓝圆/红圆后复现蓝圆，逐拍看核心发放事件数、各簇 members/last_seen 与
签名主导，定位"复现不激活概念"是核心没发放、还是 form_concepts 没匹配上。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, _make_frame

BLUE_CIRCLE = _make_frame([('circle', 1, 8, 8, 4)])
RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_657'),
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

cm = m.contract.concept_mgr()
core = cm.core

print('=== 复现蓝圆：簇激活（last_seen 是否随复现更新） ===')
for i in range(12):
    m.step(t, {'vision': BLUE_CIRCLE, 'audio': LOW[i % len(LOW)]}, credit=0)
    t += 1
    if i % 3 == 0:
        cl_info = []
        for cid, cl in core.clusters().items():
            sig, _ = cm._signature_of(cl['members'])
            lab = cm._dominant_labels(sig) if sig else None
            cl_info.append((len(cl['members']), cl['last_seen'], lab))
        print(f'  t={t} 簇数={len(core.clusters())}')
        for info in cl_info:
            print(f'      簇 members={info[0]} last_seen={info[1]} labels={info[2]}')
