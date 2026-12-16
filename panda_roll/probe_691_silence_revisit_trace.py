# -*- coding: utf-8 -*-
"""probe_691_silence_revisit_trace.py —— 长静默后逐段复现，逐拍打印概念账本变化（增/删/改判）。

只在概念集合或某概念 (shape,color) 元组变化时打印，定位“旧锚点被改判/重复锚点产生”的确切时刻。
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

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_691'),
               scale_name='small', seed=1, core_overrides={'ts_enabled': False})
m = c.model; core = m.contract.core(); cm = m.contract.concept_mgr(); t = 0
for idx, pair in enumerate(PAIRS):
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(36):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
for _ in range(200):
    m.step(t, {}, credit=0); t += 1


def snap():
    out = {}
    for cid, oc in m.contract.concepts().items():
        out[cid] = (oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'),
                    cm._dominant_labels(oc['sig']))
    return out


prev = snap()
print(f'静默后 t={t} 概念={len(prev)} 身份数={len(set((v[0], v[1]) for v in prev.values()))}')
for idx, pair in enumerate(PAIRS[:6]):
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(12):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
        cur = snap()
        if cur != prev:
            added = set(cur) - set(prev)
            removed = set(prev) - set(cur)
            changed = [(cid, prev[cid], cur[cid]) for cid in set(cur) & set(prev) if cur[cid] != prev[cid]]
            print(f'  t={t} 段{idx+1}{pair} 概念={len(cur)} 新增={sorted(added)} 删除={sorted(removed)}')
            for ch in changed:
                print(f'     改判 cid={ch[0]} {ch[1]} → {ch[2]}')
            for cid in added:
                print(f'     新锚 cid={cid} attrs=({cur[cid][0]},{cur[cid][1]}) 主导={cur[cid][2]}')
            prev = cur
