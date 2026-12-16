# -*- coding: utf-8 -*-
"""probe_688_silence_dup2.py —— 复现长静默后前 6 段，捕获同身份重复概念的创建瞬间。

输出：出现重复身份的那一拍，新建/重复概念的 cid、born、主导标签（形状/颜色是否齐全）、
sig/raw vision 证据，用于定责“同源前置归并为何没命中”。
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

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_688'),
               scale_name='small', seed=1, core_overrides={'ts_enabled': False})
m = c.model; core = m.contract.core(); cm = m.contract.concept_mgr(); t = 0
for idx, pair in enumerate(PAIRS):
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(36):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
for _ in range(200):
    m.step(t, {}, credit=0); t += 1
prev = set(m.contract.concepts())
hits = 0
for idx, pair in enumerate(PAIRS):
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(12):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
        con = m.contract.concepts()
        new = [cid for cid in con if cid not in prev]
        ids = [(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color')) for oc in con.values()]
        dups = {x for x in ids if ids.count(x) > 1}
        if new or dups:
            hits += 1
            print(f'段{idx+1} {pair} t={t} 概念={len(con)} dup={sorted(map(str,dups))} 新建={new} '
                  f'L1={len(core.l1_fired_last())} 簇={len(core.clusters())}')
            for cid in new:
                oc = con[cid]
                sv = sorted(oc['sig'].get('vision', {}).items(), key=lambda kv: -kv[1])[:4]
                rv = sorted(oc['raw'].get('vision', {}).items(), key=lambda kv: -kv[1])[:4]
                print(f'   新建{cid} born={oc["born"]} 主导={cm._dominant_labels(oc["sig"])} sig={sv} raw={rv}')
            if new:
                print('   —— 全概念主导标签快照 ——')
                for cid, oc in con.items():
                    print(f'     cid={cid} attrs=({oc["attrs"].get("vision_shape")},'
                          f'{oc["attrs"].get("vision_color")}) 主导={cm._dominant_labels(oc["sig"])} '
                          f'active={oc.get("active", 0):.2f} status={oc.get("status")} '
                          f'last_active={oc.get("last_active")} size={len(oc["cluster_ids"])}')
            prev = set(con)
    prev = set(m.contract.concepts())
print(f'共捕获 {hits} 次新建/重复拍；末态身份数='
      f'{len(set((oc["attrs"].get("vision_shape"), oc["attrs"].get("vision_color")) for oc in m.contract.concepts().values()))}')
