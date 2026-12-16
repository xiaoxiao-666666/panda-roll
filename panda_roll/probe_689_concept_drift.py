# -*- coding: utf-8 -*-
"""probe_689_concept_drift.py —— 静默期概念身份漂移追踪：谁把 (circle,2) 弄丢、谁被复制成 (square,1)。

学完 12 组合后逐拍越过 tt 静默期，只在某概念身份元组发生变化时打印：
t、cid、旧→新、sig 主导标签、raw vision top、size、last_active。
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

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_689'),
               scale_name='small', seed=1, core_overrides={'ts_enabled': False})
m = c.model; core = m.contract.core(); cm = m.contract.concept_mgr(); t = 0
for idx, pair in enumerate(PAIRS):
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(36):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1


def snap():
    return {cid: (oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
            for cid, oc in m.contract.concepts().items()}


prev = snap()
print('静默前身份=', sorted(map(str, prev.values())))
for step in range(200):
    m.step(t, {}, credit=0); t += 1
    cur = snap()
    for cid in set(cur) | set(prev):
        a = prev.get(cid); b = cur.get(cid)
        if a != b:
            oc = m.contract.concepts().get(cid)
            if oc is None:
                print(f't={t} cid={cid} {a} → 概念删除')
                continue
            sv = sorted(oc['sig'].get('vision', {}).items(), key=lambda kv: -kv[1])[:4]
            print(f't={t} cid={cid} {a} → {b} 主导={cm._dominant_labels(oc["sig"])} '
                  f'sig={[(k, round(v,3)) for k,v in sv]} size={len(oc["cluster_ids"])} '
                  f'active={oc.get("active"):.2f} status={oc.get("status")} last_active={oc.get("last_active")}')
    prev = cur
print('静默后身份=', sorted(map(str, prev.values())))
print('末拍 概念数=', len(prev), '重复=', len(prev) - len(set(prev.values())))
