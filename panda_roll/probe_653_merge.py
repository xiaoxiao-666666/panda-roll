# -*- coding: utf-8 -*-
"""probe_653_merge.py —— 红圆碎片未归并根因诊断。

教学蓝圆/红圆后，红圆裂成多个 (circle,color_2) 碎片。打印每个概念的 attrs、
_dominant_labels(形状/颜色/音高主导)、视觉签名强度、归并冷却，定位 _merge_siblings
的 _sibling_match 为何没把同视觉身份的碎片归并。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, _make_frame

BLUE_CIRCLE = _make_frame([('circle', 1, 8, 8, 4)])
RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_653'),
               scale_name='small', core_overrides={'ts_enabled': False})
m = c.model
t = 0

def teach(frame, audio, text, n=48):
    global t
    for i in range(n):
        ext = {'vision': frame, 'audio': audio[i % len(audio)]}
        if i % 6 == 0:
            ext['text'] = text
        m.step(t, ext, credit=0)
        t += 1

teach(BLUE_CIRCLE, LOW, 'this is the blue circle')
teach(RED_CIRCLE, HIGH, 'this is the red circle')

cm = m.contract.concept_mgr()
print('概念总数 =', len(m.contract.concepts()))
for cid, oc in m.contract.concepts().items():
    dom = cm._dominant_labels(oc['sig'])
    vis = oc['sig'].get('vision', {})
    vis_n = len(vis)
    vis_top = sorted(vis.items(), key=lambda kv: -kv[1])[:3]
    print(f'cid={cid} attrs=({oc["attrs"].get("vision_shape")},{oc["attrs"].get("vision_color")}) '
          f'dom={dom} name={oc.get("name")} cd={oc.get("_merged_cooldown",0)} '
          f'vis_n={vis_n} vis_top={vis_top}')

# 手动测 _sibling_match 对任意两红圆碎片
red = [cid for cid, oc in m.contract.concepts().items()
       if oc['attrs'].get('vision_color') == 'color_2']
print('\n红圆碎片 cid =', red)
for i in range(len(red)):
    for j in range(i+1, len(red)):
        a, b = m.contract.concepts()[red[i]], m.contract.concepts()[red[j]]
        sm = cm._sibling_match(a, b)
        if not sm:
            print(f'  _sibling_match({red[i]},{red[j]}) = False')
print('  （若上面无 False 行，说明判据本身认可同源，是归并调度/冷却未追上）')
