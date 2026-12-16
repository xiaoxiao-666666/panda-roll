# -*- coding: utf-8 -*-
"""probe_648_autoname2.py —— 自主命名改进版：延迟锚定解决命名污染与多组合独立。

命名时机从暴露初期改为中后期（i>=12 每6拍）：旧概念已退出活跃窗、只有新组合
活跃，命名文本只锚定目标新组合。验证红圆/蓝方/黄圆能否干净独立且已有概念名不被污染。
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

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_648'),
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

def stage(tag, frame, audio, n=48):
    global t
    for i in range(n):
        sig = cur_sig(frame)
        ext = {'vision': frame, 'audio': audio[i % len(audio)]}
        # 延迟自主命名：仅暴露中后期(i>=12 每6拍)且仍是新组合时
        if sig and sig not in known_sigs() and i >= 12 and i % 6 == 0:
            ext['text'] = 'this is the %s_%s' % (sig[0], sig[1])
        m.step(t, ext, credit=0)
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
