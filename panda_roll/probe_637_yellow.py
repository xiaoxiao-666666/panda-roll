# -*- coding: utf-8 -*-
"""probe_637_yellow.py —— 黄圆前端分类核查：color_4 是否被视觉前端正确识别。"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_curriculum as tc
sys.path.append(os.path.abspath(os.path.join(HERE, '..', 'tenn_complete_model')))
from perception import VisionEncoder

ENC = VisionEncoder({})
YC = tc._make_frame([('circle', 4, 8, 8, 4)])

for name, frame in [('蓝圆 FRAME_CIRCLE', tc.FRAME_CIRCLE), ('黄圆 color_4', YC)]:
    print(f'\n{name}: 非零像素值集合 =', sorted(set(int(v) for v in frame.flatten() if v)))
    for cells in ENC._regions(frame):
        f = ENC._region_features(cells)
        col = int(frame[cells[0][0], cells[0][1]])
        # 视觉开放标签（含颜色标签）
        try:
            tags = ENC.encode(0, frame)
        except Exception as e:
            tags = f'<encode err {e}>'
        print(f'  region shape={f["shape"]} raw_color_val={col} corner={f["corner_n"]}')
        print(f'  encode tags={tags}')
