# -*- coding: utf-8 -*-
"""probe_680_cluster_frag.py —— 十二组合后核心簇数(46~54) 与 12 个视觉概念非一对一 的定责。

只读取证，不改主链：
1. 每段学习中记录 L1 近窗发放并集结；
2. 段末快照全部核心簇成员，按“与该段 L1 发放并集的成员重合率”归属视觉身份；
3. 统计真实碎片（重合≥0.6）、跨界混合（0.2~0.6）、无主死簇（<0.2 且从未归属）；
4. 记录死簇出生时刻、存活年龄，判断是否为早期瞬时共发放残留。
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

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_680'),
               scale_name='small', seed=1, core_overrides={'ts_enabled': False})
m = c.model
core = m.contract.core()
t = 0
block_fire = {}
born_at = {}

for idx, pair in enumerate(PAIRS):
    audio = AUDIOS[SHAPES.index(pair[0])]
    fired_union = set()
    for i in range(36):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        fired_union |= set(core.l1_fired_last())
        t += 1
    block_fire[pair] = fired_union
    for cid, cl in core.clusters().items():
        born_at.setdefault(cid, cl.get('birth'))

# ---- 归属：每个簇对每个身份的重合率（相对簇成员数）
own = {}
for cid, cl in core.clusters().items():
    mem = set(cl['members'])
    best, best_r = None, 0.0
    for pair, fu in block_fire.items():
        r = len(mem & fu) / float(max(1, len(mem)))
        if r > best_r:
            best, best_r = pair, r
    own[cid] = (best, best_r)

frag = {p: [] for p in PAIRS}
mixed, dead = [], []
for cid, (pair, r) in own.items():
    if r >= 0.6:
        frag[pair].append(cid)
    elif r >= 0.2:
        mixed.append((cid, pair, round(r, 2)))
    else:
        dead.append((cid, pair, round(r, 2)))

print(f'总簇={len(core.clusters())} 身份碎片(≥0.6)={sum(len(v) for v in frag.values())} '
      f'跨界(0.2~0.6)={len(mixed)} 无主(<0.2)={len(dead)}')
print('每身份碎片数（应为1=无碎片分裂；>1 为表征碎片）:')
for pair in PAIRS:
    ids = [frag[pair][0]] if frag[pair] else []
    print(f'  {pair} 碎片={len(frag[pair])} 簇={frag[pair]}')

nodes = len(core.topo.layer_ids(1))
used = set()
for cl in core.clusters().values():
    used |= cl['members']
print(f'L1 神经元={nodes} 被簇占用={len(used)} 占用率={len(used)/nodes:.2f}')

# 死簇年龄与出生分布
now = t
ages = sorted([(now - born_at.get(cid, 0), cid) for cid, _, _ in dead], reverse=True)
print(f'无主死簇年龄 top5={ages[:5]} 最年轻={ages[-3:] if ages else []}')
print(f'跨界簇样例={mixed[:8]}')
print(f'无主簇样例={dead[:8]}')

# 死簇是否已被概念引用（概念 cluster_ids 实为成员集合）
cid_members = [set(oc['cluster_ids']) for oc in m.contract.concepts().values()]
in_concept = 0
for cid, _, _ in dead:
    mem = set(core.clusters()[cid]['members'])
    if any(mem & cm for cm in cid_members):
        in_concept += 1
print(f'无主死簇中与概念成员有交集的={in_concept}/{len(dead)}')
