# -*- coding: utf-8 -*-
"""probe_682_cluster_life.py —— 簇生命周期取证：每次形成周期新建了多少、被复用多少次。

只读取证，用包装器记录 form_object_cluster 的 labeled 结果：
- 每个 cid 的复用次数（被 merge 命中次数）；
- 一次性簇（出生后从未被再命中）占比；
- 每周期平均新建数（判断是否“一周期一碎片”）。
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

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_682'),
               scale_name='small', seed=1, core_overrides={'ts_enabled': False})
m = c.model
core = m.contract.core()
reprm = core.repr

hits = {}
created_log = []
orig = reprm.form_object_cluster


def wrapped():
    before = set(reprm.clusters.keys())
    labeled = orig()
    now = set(reprm.clusters.keys())
    new = now - before
    for cid in set(labeled.values()):
        hits[cid] = hits.get(cid, 0) + 1
    created_log.append((reprm.t, len(new), len(labeled)))
    return labeled


reprm.form_object_cluster = wrapped

t = 0
for idx, pair in enumerate(PAIRS):
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(36):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1

total = len(reprm.clusters)
once = [cid for cid in reprm.clusters if hits.get(cid, 0) <= 1]
never = [cid for cid in reprm.clusters if hits.get(cid, 0) == 0]
multi = [cid for cid in reprm.clusters if hits.get(cid, 0) >= 3]
print(f'总簇={total} 形成周期数={len(created_log)} 平均每周期新建={sum(x[1] for x in created_log)/len(created_log):.2f}')
print(f'仅1次命中(出生即孤立)={len(once)} 从未命中={len(never)} 复用≥3次={len(multi)}')
print(f'复用分布 top10={sorted(((hits.get(cid,0), len(r["members"])) for cid, r in reprm.clusters.items()), reverse=True)[:10]}')
print(f'前12周期 (t,新建数,本周期落标组数)={created_log[:12]}')
print(f'后12周期={created_log[-12:]}')
