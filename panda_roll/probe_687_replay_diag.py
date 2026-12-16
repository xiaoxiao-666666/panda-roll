# -*- coding: utf-8 -*-
"""诊断：同场拆分修复后，复现阶段各概念的簇活跃度/状态/身份。"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, _make_frame, SCALES
import probe_685_multi_object as P

ov = dict(SCALES['small'].get('core_overrides') or {})
ov['ts_enabled'] = False
c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_687'),
               scale_name='small', seed=1, core_overrides=ov)
m = c.model; t = 0
cm = m.contract.concept_mgr()
for seg in range(4):
    for i in range(36):
        m.step(t, {'vision': P.JOINT, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1


def dump(tag):
    print(f'=== {tag} (t={t}) ===', flush=True)
    for cid, oc in m.contract.concepts().items():
        print(f'cid={cid} shape={oc["attrs"].get("vision_shape")} '
              f'color={oc["attrs"].get("vision_color")} status={oc.get("status")} '
              f'active={oc.get("active", 0):.3f} nclust={len(oc.get("cluster_ids", []))}', flush=True)


dump('训练后')
for i in range(12):
    m.step(t, {'vision': P.JOINT, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1
dump('joint复现后')
# 单圆
for i in range(12):
    m.step(t, {'vision': P.CIRCLE, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1
dump('单圆复现后')
