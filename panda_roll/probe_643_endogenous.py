# -*- coding: utf-8 -*-
"""probe_643_endogenous.py —— 内生新奇信用驱动自主新组合学习（方向验证）。

不命名，仅在"当前视觉签名组合不在已有概念中"时注入内生正信用 credit=1
（模拟内生 DA 信用源，复用外部信用同一核心可塑性通路），概念形成后自动停止。
验证：无外部教师、仅靠内生信用，新组合能否压实成独立概念。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame)
sys.path.append(os.path.abspath(os.path.join(HERE, '..', 'tenn_complete_model')))
from perception import VisionEncoder

ENC = VisionEncoder({})
RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])
BLUE_SQUARE = _make_frame([('square', 1, 8, 8, 3)])
YELLOW_CIRCLE = _make_frame([('circle', 4, 8, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_643'),
               scale_name='small', core_overrides={'ts_enabled': False})
m = c.model
t = 0

def cur_sig(frame):
    rs = ENC._regions(frame)
    if not rs:
        return None
    f = ENC._region_features(rs[0])
    col = int(frame[rs[0][0][0], rs[0][0][1]])
    return (f['shape'], 'color_%d' % col)

def known_sigs():
    return {(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
            for oc in m.contract.concepts().values()}

def stage(tag, frame, audio, n=40):
    global t
    ncred = 0
    for i in range(n):
        sig = cur_sig(frame)
        # 内生新奇信用：组合不在已有概念 → credit=1，形成后自动停
        credit = 1 if (sig and sig not in known_sigs()) else 0
        ncred += credit
        m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=credit)
        t += 1
    objs = [(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
            for oc in m.contract.concepts().values()]
    print(f'[{tag}] credit注入{ncred}拍 objs={objs}')

stage('1 蓝圆', FRAME_CIRCLE, LOW)
stage('2 红方', FRAME_SQUARE, HIGH)
stage('3 绿三角', FRAME_TRIANGLE, WEAK)
stage('4 红圆', RED_CIRCLE, HIGH)
stage('5 蓝方', BLUE_SQUARE, LOW)
stage('6 黄圆', YELLOW_CIRCLE, LOW)
