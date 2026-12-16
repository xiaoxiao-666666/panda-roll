# -*- coding: utf-8 -*-
"""probe_681_cluster_owner.py —— 核心簇归属重做（逐拍亲和度，不用段并集防饱和）。

只读取证：
1. 每拍记录 L1 发放集；段末用“逐拍 |members∩fired|/|members| 的段内均值”作亲和度，
   避免 36 拍并集覆盖全层导致归属退化；
2. 每簇记录出生段，检查是否在后续段被重新激活（跨段复用）还是一次性碎片；
3. 簇两两包含/重叠关系：若 A ⊂ B 则为冗余碎片（同一对象的多份副本）。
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

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_681'),
               scale_name='small', seed=1, core_overrides={'ts_enabled': False})
m = c.model
core = m.contract.core()
t = 0
history = {}          # pair -> list of fired sets
born_block = {}       # cid -> pair index
prev_ids = set()

for idx, pair in enumerate(PAIRS):
    audio = AUDIOS[SHAPES.index(pair[0])]
    steps = []
    for i in range(36):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        steps.append(set(core.l1_fired_last()))
        t += 1
    history[pair] = steps
    for cid in core.clusters():
        if cid not in born_block:
            born_block[cid] = idx

cl = core.clusters()
aff = {}
for cid, rec in cl.items():
    mem = set(rec['members'])
    per = {}
    for pair, steps in history.items():
        vals = [len(mem & s) / float(max(1, len(mem))) for s in steps]
        per[pair] = sum(vals) / len(vals)
    aff[cid] = per

# 归属：最高段均值 + 次高，检查主导性
owner = {}
for cid, per in aff.items():
    srt = sorted(per.items(), key=lambda kv: -kv[1])
    owner[cid] = (srt[0][0], srt[0][1], srt[1][1])

per_pair = {p: [] for p in PAIRS}
for cid, (p, a1, a2) in owner.items():
    if a1 >= 0.5:
        per_pair[p].append((cid, round(a1, 2), round(a2, 2)))

print(f'总簇={len(cl)} 有主导归属(≥0.5)={sum(len(v) for v in per_pair.values())}')
for idx, pair in enumerate(PAIRS):
    rows = per_pair[pair]
    print(f'  段{idx+1:02d} {pair} 归属簇={len(rows)} {rows}')

# 出生段 vs 归属段
mis = [(cid, born_block[cid], owner[cid][0]) for cid in cl
       if PAIRS[born_block[cid]] != owner[cid][0]]
print(f'出生段≠归属段的簇={len(mis)} 样例={mis[:8]}')

# 冗余：A ⊂ B（严格子集）
members = {cid: set(rec['members']) for cid, rec in cl.items()}
sizes = sorted(members, key=lambda x: len(members[x]))
subset_pairs = []
for i, a in enumerate(sizes):
    for b in sizes[i + 1:]:
        if members[a] and members[a] <= members[b]:
            subset_pairs.append((a, b, len(members[a]), len(members[b])))
print(f'严格子集关系对数={len(subset_pairs)} 前8={subset_pairs[:8]}')
lens = sorted(len(v) for v in members.values())
print(f'簇规模 min/median/max = {lens[0]}/{lens[len(lens)//2]}/{lens[-1]}')
print(f'簇规模分布={lens}')

# 概念成员并集覆盖率
cms = [set(oc['cluster_ids']) for oc in m.contract.concepts().values()]
allc = set().union(*cms) if cms else set()
allcl = set().union(*members.values())
print(f'概念成员并集={len(allc)} 簇成员并集={len(allcl)} 簇独有={len(allcl - allc)}')
