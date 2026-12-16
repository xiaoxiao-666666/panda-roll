# -*- coding: utf-8 -*-
"""probe_646_autoname.py —— 自主命名修复自主组合概念学习（方向验证）。

核心发现：命名(无信用)是组合概念独立的充分条件。本探针把"外部教师命名"
换成"模型自主命名"：检测到当前视觉签名组合与所有已有概念互斥(新组合)时，
自主生成内部身份标签注入 text 模态，触发同一命名锚定通路，credit=0。
若独立 → 自主组合概念学习可经"自主命名"成立，固化为内生机制即可。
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

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_646'),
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
    for i in range(n):
        sig = cur_sig(frame)
        ext = {'vision': frame, 'audio': audio[i % len(audio)]}
        # 自主命名：新组合且每 6 拍一次，自主生成内部身份标签
        if sig and sig not in known_sigs() and i % 6 == 0:
            ext['text'] = 'this is the %s_%s' % (sig[0], sig[1])
        m.step(t, ext, credit=0)
        t += 1
    objs = [(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'), oc.get('name'))
            for oc in m.contract.concepts().values()]
    print(f'[{tag}] objs={objs}')

stage('1 蓝圆', FRAME_CIRCLE, LOW)
stage('2 红方', FRAME_SQUARE, HIGH)
stage('3 绿三角', FRAME_TRIANGLE, WEAK)
stage('4 红圆(自主命名)', RED_CIRCLE, HIGH)
stage('5 蓝方(自主命名)', BLUE_SQUARE, LOW)
stage('6 黄圆(自主命名)', YELLOW_CIRCLE, LOW)
