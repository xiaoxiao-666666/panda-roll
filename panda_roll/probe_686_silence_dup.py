# -*- coding: utf-8 -*-
"""probe_686_silence_dup.py —— 长静默后复现出现同视觉身份重复概念的定责。

在 circle/2 复现段逐拍打印：
- 概念总数、身份元组列表（含重复）；
- 新建概念的 born/sig 主导标签（形状/颜色是否同时可得）；
- 用于判断 duplicate 是“签名缺一维导致同源前置归并没命中”。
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

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_686'),
               scale_name='small', seed=1, core_overrides={'ts_enabled': False})
m = c.model; core = m.contract.core(); cm = m.contract.concept_mgr(); t = 0
for idx, pair in enumerate(PAIRS):
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(36):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
for _ in range(200):
    m.step(t, {}, credit=0); t += 1
print('静默后 概念数=', len(m.contract.concepts()))

before = {cid: dict(oc) for cid, oc in m.contract.concepts().items()}
pair = ('circle', 2)
audio = HIGH
for i in range(12):
    m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
    t += 1
    con = m.contract.concepts()
    ids = [(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color')) for oc in con.values()]
    dups = {x for x in ids if ids.count(x) > 1}
    new = [cid for cid in con if cid not in before]
    if new or dups:
        print(f't={t} 概念={len(con)} dup={dups} 新建={new}')
        for cid in new:
            oc = con[cid]
            la = cm._dominant_labels(oc['sig'])
            print(f'   新概念 {cid} born={oc["born"]} 主导标签={la} '
                  f'sig_vision={dict(oc["sig"].get("vision", {}))} '
                  f'raw_vision={dict(oc["raw"].get("vision", {}))}')
            vals = sorted(oc['raw'].get('vision', {}).items(), key=lambda kv: -kv[1])[:4]
            print(f'   raw vision top={vals}')
print('末态身份=', [(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
                   for oc in m.contract.concepts().values()])
