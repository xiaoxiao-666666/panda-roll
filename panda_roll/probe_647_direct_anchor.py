# -*- coding: utf-8 -*-
"""probe_647_direct_anchor.py —— 概念层自主身份锚定（避开文本命名污染）。

检测到"当前视觉签名组合与所有已有概念互斥(新组合)"且核心有稳定 L1 激活时，
直接在概念账本登记独立概念，cluster_ids 锚定当前真实发放的 L1 神经元，
attrs 由既有 _extract_attributes_all 自动提取。不写权重、不动核心动力学，
仅概念账本登记新身份。验证多组合能否干净独立且不污染已有概念。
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

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_647'),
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

def anchor(sig):
    """概念层自主锚定：为新组合登记独立概念，锚定当前 L1 发放神经元。"""
    cm = m.contract.concept_mgr()
    members = set(m.model.core.l1_fired_last())
    if len(members) < 3:
        return False
    nc = cm.next_cid
    cm.next_cid += 1
    shape, color = sig
    cm.concepts[nc] = {
        'cluster_ids': members,
        'sig': {'vision': {shape: 1.0, color: 1.0}},
        'raw': {'vision': {shape: 1.0, color: 1.0}},
        'code': None, 'born': t, 'last_active': t,
        'status': 'new', 'name': None, 'attrs': {}, 'relations': {}}
    cm._extract_attributes_all()
    return True

def stage(tag, frame, audio, n=40):
    global t
    anchored = 0
    for i in range(n):
        sig = cur_sig(frame)
        # 新组合且核心已有稳定激活（暴露数拍后）→ 自主锚定一次
        if sig and sig not in known_sigs() and i == n // 2:
            if anchor(sig):
                anchored += 1
        m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
    objs = [(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
            for oc in m.contract.concepts().values()]
    print(f'[{tag}] 锚定{anchored} objs={objs}')

stage('1 蓝圆', FRAME_CIRCLE, LOW)
stage('2 红方', FRAME_SQUARE, HIGH)
stage('3 绿三角', FRAME_TRIANGLE, WEAK)
stage('4 红圆', RED_CIRCLE, HIGH)
stage('5 蓝方', BLUE_SQUARE, LOW)
stage('6 黄圆', YELLOW_CIRCLE, LOW)
