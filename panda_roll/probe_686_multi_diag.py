# -*- coding: utf-8 -*-
"""诊断：多对象同场训练后，circle 表征以什么形式存在（独立概念/被归并/未成形）。"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, _make_frame, SCALES
import probe_685_multi_object as P

ov = dict(SCALES['small'].get('core_overrides') or {})
ov['ts_enabled'] = False
c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_686'),
               scale_name='small', seed=1, core_overrides=ov)
m = c.model; t = 0
for seg in range(4):
    for i in range(36):
        m.step(t, {'vision': P.JOINT, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1
print('=== 同场训练后全部概念 ===', flush=True)
for cid, oc in m.contract.concepts().items():
    a = oc['attrs']
    print(f'cid={cid} status={oc.get("status")} shape={a.get("vision_shape")} '
          f'color={a.get("vision_color")} audio={a.get("audio")} text={a.get("text")}', flush=True)
core = m.contract.core()
print('簇数=', len(core.clusters()), 'synapses=', core.topo.total_connections(), flush=True)
# 单独给圆蓝帧 12 拍，看 L1 与概念活跃
print('=== 单圆复现 ===', flush=True)
for i in range(12):
    m.step(t, {'vision': P.CIRCLE, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1
print('current_stimulus=', sorted(P.current(m)), flush=True)
print('全部身份=', sorted(set(P.identities(m))), flush=True)
