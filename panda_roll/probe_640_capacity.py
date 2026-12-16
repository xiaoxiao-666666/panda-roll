# -*- coding: utf-8 -*-
"""probe_640_capacity.py —— 容量对照：small vs large 红圆/蓝方分化。

若 large 能为部分重叠新组合募集独立表征，则 small 不独立是容量不足（扩规模可解）；
若 large 仍不独立，则是表征绑定机制缺陷。打印核心神经元数以对照容量。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, LOW, HIGH,
                              _make_frame, snapshot)

RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])
BLUE_SQUARE = _make_frame([('square', 1, 8, 8, 3)])

for scale in ('small', 'large'):
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_640'),
                   scale_name=scale, core_overrides={'ts_enabled': False})
    m = c.model
    t = 0
    s0 = snapshot(m, 0)
    print(f'\n===== {scale}: 初始核心神经元数 n_neurons={s0["n_neurons"]} =====')

    def feed(frame, audio, n):
        global t
        for i in range(n):
            m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
            t += 1

    def objs():
        return [(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
                for oc in m.contract.concepts().values()]

    feed(FRAME_CIRCLE, LOW, 40)
    feed(FRAME_SQUARE, HIGH, 40)
    s = snapshot(m, t)
    print(f'  基础后 n_neurons={s["n_neurons"]} n_clusters={s["n_clusters"]} objs={objs()}')
    feed(RED_CIRCLE, HIGH, 50)
    print(f'  红圆后 n_clusters={snapshot(m,t)["n_clusters"]} objs={objs()} '
          f'{"✓红圆独立" if ("circle","color_2") in objs() else "✗红圆未独立"}')
    feed(BLUE_SQUARE, LOW, 50)
    print(f'  蓝方后 n_clusters={snapshot(m,t)["n_clusters"]} objs={objs()} '
          f'{"✓蓝方独立" if ("square","color_1") in objs() else "✗蓝方未独立"}')
