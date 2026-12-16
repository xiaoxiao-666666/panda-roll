# -*- coding: utf-8 -*-
"""probe_635_sibling.py —— 自主暴露下红方概念分裂根因诊断。

蓝圆教 30 拍后红方连续暴露 72 拍，每 12 拍打印每个概念的属性/签名强度/生成时刻，
判断是"归并速度跟不上"还是"_sibling_match 判据不满足（签名太弱/互斥）"。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, LOW, HIGH)

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_635'),
               scale_name='small', core_overrides={'ts_enabled': False})
m = c.model
t = 0

def dump(tag):
    cm = m.contract.concepts()
    print(f'\n[{tag}] t={t} n_concepts={len(cm)}')
    for cid, oc in cm.items():
        sig = oc.get('sig', {})
        nl = {mod: len(d) for mod, d in sig.items()}
        dom = {mod: (max(d, key=d.get) if d else None) for mod, d in sig.items()}
        print(f'  cid={cid} shape={oc["attrs"].get("vision_shape")} '
              f'color={oc["attrs"].get("vision_color")} born={oc.get("born")} '
              f'status={oc.get("status")} cd={oc.get("_merged_cooldown",0)} '
              f'sig_n={nl} dom={dom}')

for i in range(30):
    m.step(t, {'vision': FRAME_CIRCLE, 'audio': LOW[i % len(LOW)]}, credit=0)
    t += 1
dump('蓝圆30拍后')

for i in range(72):
    m.step(t, {'vision': FRAME_SQUARE, 'audio': HIGH[i % len(HIGH)]}, credit=0)
    t += 1
    if (i + 1) % 12 == 0:
        dump(f'红方{i+1}拍')
