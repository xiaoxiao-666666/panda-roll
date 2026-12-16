# -*- coding: utf-8 -*-
"""probe_655_percept.py —— 感知层"共享圆能否分开"：不同颜色输入激活哪个概念。

同源前置归并后蓝圆/红圆各一个锚点。分别给蓝圆图/红圆图，看当前活跃概念
（active_concepts）的 attrs：若蓝圆图激活 color_1、红圆图激活 color_2，
则共享"圆"的两对象在感知层即可区分（分得开）；若都激活同一概念才是分不开。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, _make_frame

BLUE_CIRCLE = _make_frame([('circle', 1, 8, 8, 4)])
RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_655'),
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

def active(tag, frame, audio, n=12):
    global t
    for i in range(n):
        m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
    cm = m.contract.concept_mgr()
    acts = cm.active_concepts()
    desc = [(cid, m.contract.concepts()[cid]['attrs'].get('vision_shape'),
             m.contract.concepts()[cid]['attrs'].get('vision_color')) for cid in acts]
    print(f'  [{tag}] 活跃概念 = {desc}')

print('=== 感知层：不同颜色输入激活哪个概念 ===')
active('给蓝圆图', BLUE_CIRCLE, LOW)
active('给红圆图', RED_CIRCLE, HIGH)
active('再给蓝圆图', BLUE_CIRCLE, LOW)
