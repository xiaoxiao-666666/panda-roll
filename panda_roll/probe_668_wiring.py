# -*- coding: utf-8 -*-
"""probe_668_wiring.py —— 各段 L0 神经元到 L1 出连数统计。

核对补的形状槽(64..71)/颜色槽(72..87)是否与位置/音频/文本槽一样接到 L1。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_668'),
               scale_name='small', core_overrides={'ts_enabled': False})
m = c.model
topo = m.contract.core().topo
L1 = set(topo.layer_ids(1))
segments = [('vis_pos', 0, 24), ('aud', 24, 44), ('txt', 44, 64),
            ('shape', 64, 72), ('color', 72, 88)]
for label, lo, hi in segments:
    out_counts = []
    for n in range(lo, hi):
        conn = topo.get_connections(n)
        l1_out = [p for p, *_ in conn['out_exc'] if p in L1]
        l1_out += [p for p, *_ in conn['out_inh'] if p in L1]
        out_counts.append(len(l1_out))
    avg = sum(out_counts) / max(1, len(out_counts))
    print(f'{label:9s} 槽 {lo}-{hi-1}: L1出连 avg={avg:.2f} 各槽={out_counts}')
