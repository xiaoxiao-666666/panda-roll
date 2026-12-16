# -*- coding: utf-8 -*-
"""probe_645_name_only.py —— 命名单独是否足以让新组合独立（credit=0）。

基础三对象自主暴露。红圆：视觉+命名 text='this is the red circle'，credit=0。
与 probe_642（命名+credit=1）对照，确认命名是否单独即为组合概念独立的充分条件。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame)

RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_645'),
               scale_name='small', core_overrides={'ts_enabled': False})
m = c.model
t = 0

def feed(frame, audio, n, text=None, credit=0):
    global t
    for i in range(n):
        ext = {'vision': frame, 'audio': audio[i % len(audio)]}
        if text and i % 6 == 0:
            ext['text'] = text
        m.step(t, ext, credit=credit)
        t += 1

def objs():
    return [(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'), oc.get('name'))
            for oc in m.contract.concepts().values()]

feed(FRAME_CIRCLE, LOW, 40)
feed(FRAME_SQUARE, HIGH, 40)
feed(FRAME_TRIANGLE, WEAK, 40)
print('基础三对象后 objs =', objs())
feed(RED_CIRCLE, HIGH, 40, text='this is the red circle', credit=0)
print('\n红圆 只命名(credit=0)后 objs =', objs())
print('红圆独立?', ('circle', 'color_2') in [(s, c) for s, c, _ in objs()])
