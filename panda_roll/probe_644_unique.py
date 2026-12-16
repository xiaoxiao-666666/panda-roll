# -*- coding: utf-8 -*-
"""probe_644_unique.py —— 自主新组合学习的实用边界：独特共现成分的作用。

与 probe_638 唯一差别：红圆/蓝方/黄圆各配一个与已有对象都不同的独特音高
（真实新对象总有独特特征）。自主暴露、无命名、无信用。
若独立 → 自主新组合学习对"有独特特征的对象"成立；全特征重叠的组合受限属合理。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame, _make_tone)

RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])
BLUE_SQUARE = _make_frame([('square', 1, 8, 8, 3)])
YELLOW_CIRCLE = _make_frame([('circle', 4, 8, 8, 4)])
TONE_A = _make_tone(1200.0)   # 红圆独特音高
TONE_B = _make_tone(500.0)    # 蓝方独特音高
TONE_C = _make_tone(1000.0)   # 黄圆独特音高

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_644'),
               scale_name='small', core_overrides={'ts_enabled': False})
m = c.model
t = 0

def stage(tag, frame, audio, expect, n=40):
    global t
    for i in range(n):
        m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
    objs = [(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
            for oc in m.contract.concepts().values()]
    print(f'[{tag}] 期望{expect}{"✓独立" if expect in objs else "✗未独立"} objs={objs}')

stage('1 蓝圆', FRAME_CIRCLE, LOW, ('circle', 'color_1'))
stage('2 红方', FRAME_SQUARE, HIGH, ('square', 'color_2'))
stage('3 绿三角', FRAME_TRIANGLE, WEAK, ('triangle', 'color_3'))
stage('4 红圆+独特音高', RED_CIRCLE, TONE_A, ('circle', 'color_2'))
stage('5 蓝方+独特音高', BLUE_SQUARE, TONE_B, ('square', 'color_1'))
stage('6 黄圆+独特音高', YELLOW_CIRCLE, TONE_C, ('circle', 'color_4'))
