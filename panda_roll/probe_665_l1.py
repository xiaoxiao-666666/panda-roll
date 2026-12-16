# -*- coding: utf-8 -*-
"""probe_665_l1.py —— 黄圆暴露时 L1 发放神经元与旧簇归属诊断。

基础三对象后，对比蓝圆复现 / 黄圆暴露的最近 L1 发放集合，
打印发放神经元与各旧簇成员交集，判断新颜色神经元是否被募集、并入哪个簇。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame)

YELLOW_CIRCLE = _make_frame([('circle', 4, 8, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_665'),
               scale_name='small', core_overrides={'ts_enabled': False})
m = c.model
t = 0
core = m.contract.core()
print('core type:', type(core).__name__)
print('core attrs:', [a for a in dir(core) if 'repr' in a.lower() or 'cluster' in a.lower() or 'window' in a.lower()])


def feed(frame, audio, n):
    global t
    for i in range(n):
        m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
        t += 1


def last_fired():
    win = list(core.repr.l1_window)
    if not win:
        return []
    return sorted(set().union(*win))


def show(tag, frame, audio, n=12):
    feed(frame, audio, n)
    last = last_fired()
    print(f'  [{tag}] 窗口累计 L1 发放={last}')
    for cid, x in core.repr.clusters.items():
        inter = sorted(set(last) & x['members'])
        print(f'      簇{cid} 交集={inter}')


feed(FRAME_CIRCLE, LOW, 40)
feed(FRAME_SQUARE, HIGH, 40)
feed(FRAME_TRIANGLE, WEAK, 40)
print('基础簇成员:')
for cid, x in core.repr.clusters.items():
    print(f'  簇{cid} members={sorted(x["members"])}')

print('\n=== 蓝圆复现 ===')
show('蓝圆', FRAME_CIRCLE, LOW)
print('\n=== 黄圆暴露（circle,color_4） ===')
show('黄圆', YELLOW_CIRCLE, LOW)
