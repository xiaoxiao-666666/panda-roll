# -*- coding: utf-8 -*-
"""probe_649_autoname_builtin.py —— 固化自主命名模块的内生能力验证。

模型 core_overrides={'autoname_enabled':True}，纯自主暴露（无外部 text/credit），
由模型内置自主命名回路驱动。看组合概念能否独立、已有概念名是否干净。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame)

RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])
BLUE_SQUARE = _make_frame([('square', 1, 8, 8, 3)])
YELLOW_CIRCLE = _make_frame([('circle', 4, 8, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_649'),
               scale_name='small',
               core_overrides={'ts_enabled': False, 'autoname_enabled': True})
m = c.model
t = 0

def stage(tag, frame, audio, n=48):
    global t
    for i in range(n):
        m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
    objs = [(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'), oc.get('name'))
            for oc in m.contract.concepts().values()]
    print(f'[{tag}] objs={objs}')

stage('1 蓝圆', FRAME_CIRCLE, LOW)
stage('2 红方', FRAME_SQUARE, HIGH)
stage('3 绿三角', FRAME_TRIANGLE, WEAK)
stage('4 红圆', RED_CIRCLE, HIGH)
stage('5 蓝方', BLUE_SQUARE, LOW)
stage('6 黄圆', YELLOW_CIRCLE, LOW)
print('\n自主命名账本 =', m.autonomous_naming.summary())
