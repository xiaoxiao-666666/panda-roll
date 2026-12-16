# -*- coding: utf-8 -*-
"""probe_666_l0map.py —— 各对象事件 channel / tags / L0 注入槽位实证。

打印每个对象暴露时感知事件的位置通道、特征标签，以及核心 L0 注入槽，
确认颜色/形状是否进入脉冲通路。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame)

YELLOW_CIRCLE = _make_frame([('circle', 4, 8, 8, 4)])
# 同形不同色、换位置的对照
YELLOW_CIRCLE_OFF = _make_frame([('circle', 4, 12, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_666'),
               scale_name='small', core_overrides={'ts_enabled': False})
m = c.model
core = m.contract.core()
t = 0


def dump(tag, frame, audio):
    global t
    m.step(t, {'vision': frame, 'audio': audio[0]}, credit=0)
    t += 1
    evs = m.model.perception.recent_events(1)
    sched = core.flow.input_schedule.get(t - 1, {})
    for e in evs:
        print(f'  [{tag}] mod={e["modality"]} chan={e["channel"]} tags={e["tags"]}')
    print(f'  [{tag}] L0注入={dict(sorted(sched.items()))}')


dump('蓝圆(左,color1,circle)', FRAME_CIRCLE, LOW)
dump('红方(右,color2,square)', FRAME_SQUARE, HIGH)
dump('绿三角(左,color3,tri)', FRAME_TRIANGLE, WEAK)
dump('黄圆(左,color4,circle)', YELLOW_CIRCLE, LOW)
dump('黄圆换位(右,color4,circle)', YELLOW_CIRCLE_OFF, LOW)
