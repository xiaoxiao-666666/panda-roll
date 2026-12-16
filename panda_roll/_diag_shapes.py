# -*- coding: utf-8 -*-
"""诊断：正多边形渲染 → 前端 geo 桶，挑出与现有 8 形状不撞桶的 n。"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from probe_708_open_world import shape_frame  # noqa: E402
from model import TENNGeneralModel  # noqa: E402

W = H = 16


def poly_frame(n, color=1, r=6.0, rot=0.0):
    img = np.zeros((H, W), dtype=np.int32)
    cy = cx = 7.5
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / 2 + rot
    vx = cx + r * np.cos(ang)
    vy = cy - r * np.sin(ang)
    yy, xx = np.mgrid[0:H, 0:W]
    inside = np.zeros((H, W), dtype=bool)
    j = n - 1
    for i in range(n):
        xi, yi, xj, yj = vx[i], vy[i], vx[j], vy[j]
        cond = ((yi > yy) != (yj > yy)) & \
               (xx < (xj - xi) * (yy - yi) / (yj - yi + 1e-9) + xi)
        inside ^= cond
        j = i
    img[inside] = color
    return img


def geo_of(model, fr):
    ev = model.model.perception.vision.process(0, fr)
    return ev[0]['feats']['geo'] if ev else None


m = TENNGeneralModel()
base = ['circle', 'square', 'triangle', 'star5', 'ring', 'cross', 'lshape',
        'diamond', 'hexagon', 'hitarget']
seen = {}
for nm in base:
    k = geo_of(m, shape_frame(nm, 1))
    seen[k] = nm
    print('%-9s %s' % (nm, k))
print('---- 正多边形 ----')
for n in range(3, 15):
    k = geo_of(m, poly_frame(n, 1))
    tag = 'NEW' if k not in seen else 'DUP:' + seen[k]
    print('poly%-2d   %s  %s' % (n, k, tag))
