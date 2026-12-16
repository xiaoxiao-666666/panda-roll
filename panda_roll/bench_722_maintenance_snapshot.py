# -*- coding: utf-8 -*-
"""在同一 320 末态快照上测概念维护旧/新路径，排除训练课程与后台负载差异。"""
import copy
import json
import os
import pickle
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(BASE, 'outputs', 'scale_512_320_b3_final.pkl')
if not os.path.exists(PATH):
    raise RuntimeError('320 末态快照尚未生成')
with open(PATH, 'rb') as f:
    data = pickle.load(f)
base = data['model'].model.concept


def clone(cm, n, flag):
    x = copy.copy(cm)
    x.concepts = copy.deepcopy(dict(list(cm.concepts.items())[:n]))
    x.succ = copy.deepcopy({a: {b: v for b, v in row.items() if b in x.concepts}
                            for a, row in cm.succ.items() if a in x.concepts})
    x.maintenance_index = flag
    return x


def state(cm):
    return {cid: (oc.get('status'), oc.get('active'), oc.get('relations'))
            for cid, oc in cm.concepts.items()}


def one(cm):
    cm._classify_all()
    cm._extract_relations_all()


results = []
for n in (64, 128, 192, 256, len(base.concepts)):
    # 先做一次严格状态对照。
    old = clone(base, n, False)
    new = clone(base, n, True)
    one(old)
    one(new)
    same = state(old) == state(new)
    if not same:
        raise AssertionError('旧新维护状态不一致 n=%d' % n)
    times = {False: [], True: []}
    for rep in range(8):
        # 交替先后，减少热缓存/后台负载固定偏向一边。
        order = (False, True) if rep % 2 == 0 else (True, False)
        for flag in order:
            cm = clone(base, n, flag)
            t0 = time.perf_counter()
            one(cm)
            times[flag].append(time.perf_counter() - t0)
    old_med = sorted(times[False])[len(times[False]) // 2]
    new_med = sorted(times[True])[len(times[True]) // 2]
    rec = {'n': n, 'same': same, 'old_ms': old_med * 1000.0,
           'new_ms': new_med * 1000.0, 'speedup': old_med / max(new_med, 1e-12),
           'old_conflict_candidates': old.last_conflict_candidates,
           'new_conflict_candidates': new.last_conflict_candidates,
           'old_relation_candidates': old.last_relation_candidates,
           'new_relation_candidates': new.last_relation_candidates}
    results.append(rec)
    print(json.dumps(rec, ensure_ascii=False), flush=True)
with open(os.path.join(BASE, 'outputs', 'maint_snapshot_bench.json'), 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
