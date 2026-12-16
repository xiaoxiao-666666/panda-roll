# -*- coding: utf-8 -*-
"""probe_687_quad_diag.py —— 未见形状(菱形 quad)不形成独立概念的定责。

步骤：
1. 打印菱形帧的前端分类结果（应判 quad）与事件 shape_idx（应落兜底槽 3）；
2. 12 组合学完后喂 quad/1，逐 5 拍打印：概念数、新建概念、签名主导标签、L1 发放；
3. 对比 circle/1 复现段，判断是 L0 形状槽未接线、签名缺维，还是同源归并误吞。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, WEAK, _make_frame
from perception import VisionEncoder

SHAPES = ['circle', 'square', 'triangle']
AUDIOS = [LOW, HIGH, WEAK]
PAIRS = [('circle', 1), ('square', 2), ('triangle', 3), ('circle', 2),
         ('square', 1), ('circle', 4), ('triangle', 2), ('square', 4),
         ('triangle', 1), ('circle', 3), ('square', 3), ('triangle', 4)]
FRAMES = {(sh, co): _make_frame([(sh, co, 4 + (i % 3) * 4, 8, 4 if sh == 'circle' else 3)])
          for i, (sh, co) in enumerate(PAIRS)}
QUAD = _make_frame([('quad', 1, 8, 8, 5)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_687'),
               scale_name='small', seed=1, core_overrides={'ts_enabled': False})
m = c.model; core = m.contract.core(); cm = m.contract.concept_mgr(); t = 0
vf = VisionEncoder({})

ev = vf.process(0, QUAD)
print('菱形前端事件=', [(e.get('shape_idx'), tuple(e.get('tags', ())) if isinstance(e.get('tags'), list) else e.get('tags')) for e in ev])
print('菱形帧非零像素=', int((QUAD > 0).sum()), '颜色集合=', sorted(set(QUAD.flatten().tolist())))

for idx, pair in enumerate(PAIRS):
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(36):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1
print(f'12 组合末 概念={len(m.contract.concepts())} 身份='
      f'{sorted((oc["attrs"].get("vision_shape"), oc["attrs"].get("vision_color")) for oc in m.contract.concepts().values())}')
base = set(m.contract.concepts())
for k in range(8):
    for i in range(5):
        m.step(t, {'vision': QUAD, 'audio': LOW[i % len(LOW)]}, credit=0)
        t += 1
    con = m.contract.concepts()
    new = [cid for cid in con if cid not in base]
    info = []
    for cid in new:
        oc = con[cid]
        info.append((cid, cm._dominant_labels(oc['sig']),
                     dict(list(sorted(oc['sig'].get('vision', {}).items(), key=lambda kv: -kv[1]))[:3]),
                     dict(list(sorted(oc['raw'].get('vision', {}).items(), key=lambda kv: -kv[1]))[:3])))
    print(f'quad t={t} 概念={len(con)} 新建={new} L1发放={len(core.l1_fired_last())} 簇={len(core.clusters())}')
    for x in info:
        print('   新建详情=', x)
print('末态身份=', sorted((oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
                        for oc in m.contract.concepts().values()))
