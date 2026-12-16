# -*- coding: utf-8 -*-
"""probe_636_continual.py —— 持续学习 + 自主学习多对象实测（无 text 无 credit）。

顺序自主暴露 4 个对象：蓝圆→红方→绿三角→黄圆（同形不同色，测不混绑）。
每阶段充分暴露 36 拍（含形成+归并），测：
  - 旧概念是否保留（不遗忘）；
  - 新概念是否习得；
  - 不同对象是否各归各锚点（不混绑、不永久分裂）。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame)

FRAME_YCIRCLE = _make_frame([('circle', 4, 8, 8, 4)])   # 黄圆 color_4

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_636'),
               scale_name='small', core_overrides={'ts_enabled': False})
m = c.model
t = 0
STEPS = 36

def stage(tag, frame, audio):
    global t
    for i in range(STEPS):
        m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
    cm = m.contract.concepts()
    cats = m.concept_rel.summary()['categories']
    objs = {cid: (oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
            for cid, oc in cm.items()}
    print(f'[{tag}] t={t} n_concepts={len(cm)} categories={cats}')
    print(f'     objs={objs}')

stage('1 蓝圆', FRAME_CIRCLE, LOW)
stage('2 红方', FRAME_SQUARE, HIGH)
stage('3 绿三角', FRAME_TRIANGLE, WEAK)
stage('4 黄圆(同形不同色)', FRAME_YCIRCLE, LOW)

print('\n=== 遗忘复查：再复现蓝圆/红方，看旧概念是否仍激活 ===')
for tag, frame, audio in [('复现蓝圆', FRAME_CIRCLE, LOW), ('复现红方', FRAME_SQUARE, HIGH)]:
    for i in range(24):
        m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
    cm = m.contract.concepts()
    cats = m.concept_rel.summary()['categories']
    print(f'[{tag}] n_concepts={len(cm)} categories={cats}')
