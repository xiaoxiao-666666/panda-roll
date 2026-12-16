# -*- coding: utf-8 -*-
"""probe_734_input_population.py — 30 万稀疏事件的最小群体编码密度扫描。"""
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import TENNGeneralModel
from native_event_core import NativeEventCore
from train_curriculum import FRAME_CIRCLE, LOW, NAMING_BLUE

# 从完整感知/门控链取得同一份真实 L0 事件图，不手编理想输入。
m = TENNGeneralModel(out_dir=os.path.join(HERE, 'outputs', 'native_734_popmap'),
    seed=734, core_overrides={'native_backend': True, 'native_neurons': 1024,
    'native_fused': False, 'native_fused_structure': False,
    'ts_enabled': False, 'open_color': True})
m.step(0, {'vision': FRAME_CIRCLE, 'audio': LOW[0], 'text': NAMING_BLUE}, credit=0)
l0_map = dict(m.model.core.last_l0_map)
del m

rows = []
for pop in (32, 64, 96, 128, 160, 192, 224, 256, 320, 392):
    core = NativeEventCore(n=300000, seed=734, fused_plasticity=True,
                           structural=False, track_spike_times=False)
    counts = []
    t0 = time.time()
    for t in range(10):
        ext = torch.zeros(core.n, dtype=core.dtype, device=core.device)
        ids, vals = [], []
        for nid, cnt in l0_map.items():
            for j in range(pop):
                ids.append(int(nid) * pop + j)
                vals.append(int(cnt) * 18.0)
        if ids:
            ext[torch.tensor(ids, dtype=torch.long, device=core.device)] = \
                torch.tensor(vals, dtype=core.dtype, device=core.device)
        core.step(drive_rate=0.0, abort_rate=1.1, external_exc=ext)
        sp = core.current_spikes()
        a, b = core.starts[1:3]
        counts.append(int(sp[a:b].sum()))
    row = {'population': pop, 'l1_counts': counts,
           'l1_mean': sum(counts) / len(counts), 'l1_max': max(counts),
           'elapsed_s': time.time() - t0}
    rows.append(row)
    print(row, flush=True)
    del core
    torch.cuda.empty_cache()
path = os.path.join(HERE, 'outputs', 'native_734_input_population.json')
with open(path, 'w', encoding='utf-8') as f:
    json.dump({'l0_map': l0_map, 'rows': rows}, f, ensure_ascii=False, indent=2)
print(path, flush=True)
