# -*- coding: utf-8 -*-
"""probe_638_continual2.py —— 持续学习：部分特征重叠新组合的分化能力。

基础三对象后，顺序教与已有对象"同形不同色/同色不同形"的新组合（红圆、蓝方）
及全新颜色（黄圆）。音频沿用旧档，逼模型靠视觉分化。看每个新组合能否长成独立概念。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame)

RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])    # 红圆：同形(蓝圆)不同色+同色(红方)不同形
BLUE_SQUARE = _make_frame([('square', 1, 8, 8, 3)])   # 蓝方：同形(红方)不同色+同色(蓝圆)不同形
YELLOW_CIRCLE = _make_frame([('circle', 4, 8, 8, 4)]) # 黄圆：全新颜色 color_4

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_638'),
               scale_name='small', core_overrides={'ts_enabled': False})
m = c.model
t = 0
STEPS = 40

def stage(tag, frame, audio, expect):
    global t
    for i in range(STEPS):
        m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
    objs = {cid: (oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
            for cid, oc in m.contract.concepts().items()}
    has = expect in objs.values()
    print(f'[{tag}] n={len(objs)} 期望{expect}{"✓已独立" if has else "✗未独立"} objs={list(objs.values())}')

stage('1 蓝圆', FRAME_CIRCLE, LOW, ('circle', 'color_1'))
stage('2 红方', FRAME_SQUARE, HIGH, ('square', 'color_2'))
stage('3 绿三角', FRAME_TRIANGLE, WEAK, ('triangle', 'color_3'))
stage('4 红圆', RED_CIRCLE, HIGH, ('circle', 'color_2'))
stage('5 蓝方', BLUE_SQUARE, LOW, ('square', 'color_1'))
stage('6 黄圆(新色)', YELLOW_CIRCLE, LOW, ('circle', 'color_4'))
