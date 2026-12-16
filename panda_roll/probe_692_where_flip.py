# -*- coding: utf-8 -*-
"""probe_692_where_flip.py —— 定位 circle_2 锚点在 t=676 被改判为 square_1 的具体路径。

包装 concept 层三个入口：
- form_concepts：逐周期打印目标概念 cid 的 sig 视觉主导前后与所有 cluster 的候选归属结果；
- _merge_siblings：打印任何回并（谁并谁、标签、是否同码）；
- _sig_exclusive：打印返回 False（允许合并）但两侧视觉标签实际不同的调用。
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

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_692'),
               scale_name='small', seed=1, core_overrides={'ts_enabled': False})
m = c.model; core = m.contract.core(); cm = m.contract.concept_mgr(); t = 0
for idx, pair in enumerate(PAIRS):
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(36):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
for _ in range(200):
    m.step(t, {}, credit=0); t += 1

TARGET_T = t + 36 + 12 + 12  # 段4 circle/2 中段
orig_form = cm.form_concepts
orig_merge = cm._merge_siblings
orig_excl = cm._sig_exclusive


def label_of(oc):
    return cm._dominant_labels(oc['sig'])


def wrapped_merge():
    before = {cid: label_of(oc) for cid, oc in cm.concepts.items()}
    res = orig_merge()
    if res:
        for pair in res:
            a, b = pair
            print(f'  [merge] t={cm.t} {a}{before.get(a)} ← {b}{before.get(b)}')
    return res


def wrapped_form():
    before = {cid: label_of(oc) for cid, oc in cm.concepts.items()}
    res = orig_form()
    after = {cid: label_of(oc) for cid, oc in cm.concepts.items()}
    for cid in set(before) & set(after):
        if before[cid] != after[cid]:
            print(f'  [flip] t={cm.t} cid={cid} {before[cid]} → {after[cid]} '
                  f'raw_vision={dict(list(sorted(cm.concepts[cid]["raw"].get("vision", {}).items(), key=lambda kv: -kv[1]))[:4])}')
    return res


cm.form_concepts = wrapped_form
cm._merge_siblings = wrapped_merge

for idx, pair in enumerate(PAIRS[:5]):
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(12):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
