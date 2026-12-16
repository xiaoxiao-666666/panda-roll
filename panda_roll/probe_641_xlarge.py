# -*- coding: utf-8 -*-
"""probe_641_xlarge.py —— 真正扩规模对照：690 神经元能否支持更多独立概念。

small(276) 实测约 3 个独立对象后新组合被吸收。本探针传 xlarge layer_sizes(690)
重测同一组部分重叠新组合（红圆/蓝方/黄圆），验证"容量不足"假说。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame, snapshot)

RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])
BLUE_SQUARE = _make_frame([('square', 1, 8, 8, 3)])
YELLOW_CIRCLE = _make_frame([('circle', 4, 8, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_641'),
               scale_name='xlarge',
               core_overrides={'layer_sizes': [160, 240, 120, 60, 80, 30], 'ts_enabled': False})
m = c.model
print('实际核心神经元数 =', snapshot(m, 0)['n_neurons'])
t = 0
STEPS = 40

def stage(tag, frame, audio, expect):
    global t
    for i in range(STEPS):
        m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
    objs = [(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
            for oc in m.contract.concepts().values()]
    has = expect in objs
    print(f'[{tag}] n={len(objs)} 期望{expect}{"✓独立" if has else "✗未独立"} objs={objs}')

stage('1 蓝圆', FRAME_CIRCLE, LOW, ('circle', 'color_1'))
stage('2 红方', FRAME_SQUARE, HIGH, ('square', 'color_2'))
stage('3 绿三角', FRAME_TRIANGLE, WEAK, ('triangle', 'color_3'))
stage('4 红圆', RED_CIRCLE, HIGH, ('circle', 'color_2'))
stage('5 蓝方', BLUE_SQUARE, LOW, ('square', 'color_1'))
stage('6 黄圆(新色)', YELLOW_CIRCLE, LOW, ('circle', 'color_4'))
