# -*- coding: utf-8 -*-
"""probe_673_prune_timing.py —— 新颜色首次出现与静默修剪时间窗对照。"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, _make_frame)
from perception import COLOR_BASE, SHAPE_BASE
RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])
BLUE_SQUARE = _make_frame([('square', 1, 8, 8, 3)])
YELLOW_CIRCLE = _make_frame([('circle', 4, 8, 8, 4)])
STAGES = [('蓝圆', FRAME_CIRCLE, LOW), ('红方', FRAME_SQUARE, HIGH),
          ('绿三角', FRAME_TRIANGLE, WEAK), ('红圆', RED_CIRCLE, HIGH),
          ('蓝方', BLUE_SQUARE, LOW), ('黄圆', YELLOW_CIRCLE, LOW)]

def snap(core, t, tag):
    topo = core.topo
    l1 = set(topo.layer_ids(1))
    def stat(ids):
        syn = [s for pre in ids for s in topo.out_conns[pre] if s.post in l1]
        return (len(syn), round(sum(s.w for s in syn) / max(1, len(syn)), 4),
                sum(bool(s.queue) for s in syn))
    yellow = stat([COLOR_BASE + 3, COLOR_BASE + 2, COLOR_BASE + 4])
    circle = stat([SHAPE_BASE, SHAPE_BASE + 1])
    all01 = stat(list(range(topo.layer_size[0])))
    l1_ids = topo.layer_ids(1)
    inh = [core.neurons[n] for n in l1_ids if core.neurons[n].ntype == 'I']
    exc = [core.neurons[n] for n in l1_ids if core.neurons[n].ntype == 'E']
    print(f't={t:3d} {tag:8s} 黄槽(出边,均权,在途)={yellow} 圆槽={circle} '
          f'L0全体={all01} L1发放={len(core.l1_fired_last())} '
          f'L1_E阈={sum(n.theta for n in exc)/len(exc):.3f} '
          f'L1_I阈={sum(n.theta for n in inh)/len(inh):.3f} '
          f'g_inh={sum(core.neurons[n].g_inh for n in l1_ids)/len(l1_ids):.3f} '
          f'总突触={topo.total_connections()}')

for seed in (1, 3):
    print('\nSEED', seed)
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_673'),
                   scale_name='small', seed=seed, core_overrides={'ts_enabled': False})
    m = c.model; core = m.contract.core()
    snap(core, 0, '初始')
    t = 0
    for tag, frame, audio in STAGES:
        for i in range(40):
            if tag == '黄圆' and i < 3:
                snap(core, t, f'{tag}前{i}')
            m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0)
            t += 1
            if tag == '黄圆' and i < 3:
                snap(core, t - 1, f'{tag}后{i}')
        snap(core, t - 1, tag + '末')
