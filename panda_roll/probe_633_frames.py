# -*- coding: utf-8 -*-
"""probe_633_frames.py —— 课程帧渲染修复后的前端分类与连通区域验证。

所有课程帧过 VisionEncoder：单形状帧应 1 region 且 shape 正确；trio 应 3 region
（circle/square/triangle）。确认真三角被分为 triangle（旧版菱形被分为 quad）。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_curriculum as tc   # 先导候选课程（其内部已处理 base 路径）
sys.path.append(os.path.abspath(os.path.join(HERE, '..', 'tenn_complete_model')))
from perception import VisionEncoder

ENC = VisionEncoder({})

FRAMES = {
    'FRAME_CIRCLE': ('circle',),
    'FRAME_SQUARE': ('square',),
    'FRAME_TRIANGLE': ('triangle',),
    'FRAME_CIRCLE_V2': ('circle',),
    'FRAME_SQUARE_V2': ('square',),
    'FRAME_TRIANGLE_V2': ('triangle',),
    'FRAME_TRIO': ('circle', 'square', 'triangle'),
}

COLOR = {1: 'color_1', 2: 'color_2', 3: 'color_3', 4: 'color_4'}

ok_all = True
for name, expect in FRAMES.items():
    frame = getattr(tc, name)
    regions = list(ENC._regions(frame))
    shapes = []
    for cells in regions:
        f = ENC._region_features(cells)
        col = int(frame[cells[0][0], cells[0][1]])
        shapes.append((f['shape'], COLOR.get(col, col), f['corner_n'],
                       round(f['circularity'], 3)))
    got = tuple(sorted(s[0] for s in shapes))
    exp = tuple(sorted(expect))
    ok = (got == exp)
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} {name:18s} regions={len(regions)} "
          f"expect={exp} got={got}  detail={shapes}")
print('\n全部通过' if ok_all else '\n存在不匹配，需调整布局')
