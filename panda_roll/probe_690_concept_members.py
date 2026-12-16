# -*- coding: utf-8 -*-
"""probe_690_concept_members.py —— 概念成员集合膨胀与互相重叠取证。

学完 12 组合后：
1. 打印每概念 cluster_ids（实为成员集合）规模、与 L1 全层的占比；
2. 概念两两 Jaccard 重叠，判断是否所有概念都吞掉整层（成员归属失效）；
3. 复现 circle/1 8 拍，观察各概念 sig 主导标签是否被“污染改判”。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, WEAK, _make_frame

SHAPES = ['circle', 'square', 'triangle']
AUDIOS = [LOW, HIGH, WEAK]
PAIRS = [('circle', 1), ('square', 2), ('triangle', 3), ('circle', 2),
         ('square', 1), ('circle', 4), ('triangle', 2), ('square', 4),
         ('triangle', 1), ('circle', 3), ('square', 3), ('triangle', 4)]
FRAMES = {(sh, co): _make_frame([(sh, co, 4 + (i % 3) * 4, 8, 4 if sh == 'circle' else 3)])
          for i, (sh, co) in enumerate(PAIRS)}

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_690'),
               scale_name='small', seed=1, core_overrides={'ts_enabled': False})
m = c.model; core = m.contract.core(); cm = m.contract.concept_mgr(); t = 0
for idx, pair in enumerate(PAIRS):
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(36):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1

con = m.contract.concepts()
n1 = len(core.topo.layer_ids(1))
print(f'L1={n1}')
for cid, oc in con.items():
    print(f'  cid={cid} 成员={len(oc["cluster_ids"])} ({len(oc["cluster_ids"])/n1:.2f} 层) '
          f'attrs=({oc["attrs"].get("vision_shape")},{oc["attrs"].get("vision_color")}) '
          f'主导={cm._dominant_labels(oc["sig"])}')

ids = list(con)
jac = []
for i, a in enumerate(ids):
    for b in ids[i + 1:]:
        sa, sb = set(con[a]['cluster_ids']), set(con[b]['cluster_ids'])
        j = len(sa & sb) / float(len(sa | sb))
        jac.append((round(j, 2), a, b))
jac.sort(reverse=True)
print('最高 8 个两两 Jaccard=', jac[:8])
print('最低 3 个=', jac[-3:])
print('均值 Jaccard=%.2f' % (sum(x[0] for x in jac) / len(jac)))

# 复现 circle/1，看签主导是否漂移
before = {cid: cm._dominant_labels(oc['sig']) for cid, oc in con.items()}
for i in range(8):
    m.step(t, {'vision': FRAMES[('circle', 1)], 'audio': LOW[i % len(LOW)]}, credit=0)
    t += 1
print('复现 circle/1 后主导标签变化：')
for cid, oc in m.contract.concepts().items():
    now = cm._dominant_labels(oc['sig'])
    if before.get(cid) != now:
        print(f'  cid={cid} {before.get(cid)} → {now} 成员={len(oc["cluster_ids"])} '
              f'attrs=({oc["attrs"].get("vision_shape")},{oc["attrs"].get("vision_color")})')
