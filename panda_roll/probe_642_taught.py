# -*- coding: utf-8 -*-
"""probe_642_taught.py —— 有教师引导的新组合学习：命名+信用能否让红圆独立。

基础三对象自主暴露（无 text 无 credit）。红圆改用课程式教师引导：
text 命名 'this is the red circle' + credit=1 正信用。看是否形成独立概念。
若独立 → 教师信号可助新组合锚定，自主学习缺的是内生"新对象"信号；
若仍不独立 → 概念形成机制本身无法为新组合建锚点，与教师无关。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame)

RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_642'),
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

print('\n红圆：命名+credit=1 教师引导 40 拍')
feed(RED_CIRCLE, HIGH, 40, text='this is the red circle', credit=1)
print('红圆后 objs =', objs())
print('红圆独立?' , ('circle', 'color_2') in [(s, c) for s, c, _ in objs()])
