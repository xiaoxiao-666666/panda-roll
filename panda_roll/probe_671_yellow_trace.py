# -*- coding: utf-8 -*-
"""probe_671_yellow_trace.py —— 黄圆段逐拍 L1 发放轨迹 + L0 注入。

失败/成功 seed 对照：黄圆 40 拍内逐拍记录 L1 发放数、有发放拍数、累计并集，
并 dump 各段 L0 注入槽，定位 L1 静默发生在哪一环。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame)

RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])
BLUE_SQUARE = _make_frame([('square', 1, 8, 8, 3)])
YELLOW_CIRCLE = _make_frame([('circle', 4, 8, 8, 4)])


def run(seed):
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_671'),
                   scale_name='small', seed=seed,
                   core_overrides={'ts_enabled': False})
    m = c.model
    core = m.contract.core()
    t = 0

    def step(frame, audio):
        nonlocal t
        m.step(t, {'vision': frame, 'audio': audio[t % len(audio)]}, credit=0)
        t += 1

    for _ in range(40):
        step(FRAME_CIRCLE, LOW)
    for _ in range(40):
        step(FRAME_SQUARE, HIGH)
    for _ in range(40):
        step(FRAME_TRIANGLE, WEAK)
    for _ in range(40):
        step(RED_CIRCLE, HIGH)
    for _ in range(40):
        step(BLUE_SQUARE, LOW)

    l1_per = []
    union = set()
    yellow_l0 = []
    for _ in range(40):
        m.step(t, {'vision': YELLOW_CIRCLE, 'audio': LOW[t % len(LOW)]}, credit=0)
        fired = core.l1_fired_last()
        l1_per.append(len(fired))
        union |= fired
        yellow_l0.append(dict(core.flow.input_schedule.get(t, {})))
        t += 1
    active = sum(1 for x in l1_per if x > 0)
    objs = [(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
            for oc in m.contract.concepts().values()]
    print(f'\nseed={seed} 概念={objs}')
    print(f'  黄圆段 L1 发放：有发放拍={active}/40，累计并集={len(union)}，逐拍={l1_per}')
    print(f'  黄圆首拍 L0注入={yellow_l0[0]}')
    print(f'  黄圆末拍 L0注入={yellow_l0[-1]}')


for seed in (1, 3):
    run(seed)
