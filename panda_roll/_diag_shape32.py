# -*- coding: utf-8 -*-
"""诊断：32×32 画布下几何桶是否可分（16×16 角点检测饱和问题的对策）。

16×16 上正多边形 n>=6 全落 g12v3k4、n=3/4 都落 g6v3k2（低分辨率角点检测饱和）。
32×32 让周长翻倍，角点间隔够大，理论上 n=3..12 可分。本脚本只量前端，不训练。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from model import TENNGeneralModel  # noqa: E402
from probe_708_open_world import shape_frame  # noqa: E402

SIZES = {16: (16, 16), 32: (32, 32)}


def frame(fn, size, **kw):
    """把 16×16 渲染函数升采样到 size×size 画布（最近邻，保持像素几何语义）。"""
    base = shape_frame(fn, kw.get('color', 1))
    if size == 16:
        return base
    k = size // 16
    return np.repeat(np.repeat(base, k, axis=0), k, axis=1)


def poly(size, n, color=1, r=None, rot=0.0):
    """正 n 边形（画布中心，半径 r 像素）。"""
    img = np.zeros((size, size), dtype=np.int32)
    if r is None:
        r = size * 0.375
    c = (size - 1) / 2.0
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / 2 + rot
    vx = c + r * np.cos(ang)
    vy = c - r * np.sin(ang)
    yy, xx = np.mgrid[0:size, 0:size]
    inside = np.zeros((size, size), dtype=bool)
    j = n - 1
    for i in range(n):
        xi, yi, xj, yj = vx[i], vy[i], vx[j], vy[j]
        cond = ((yi > yy) != (yj > yy)) & \
               (xx < (xj - xi) * (yy - yi) / (yj - yi + 1e-9) + xi)
        inside ^= cond
        j = i
    img[inside] = color
    return img


def geo(model, fr):
    ev = model.model.perception.vision.process(0, fr)
    return ev[0]['feats']['geo'] if ev else None


def main():
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    base = ['circle', 'square', 'triangle', 'star5', 'ring', 'cross', 'lshape',
            'diamond', 'hexagon', 'hitarget']
    ov = {'open_geo': True, 'open_color': True, 'vis_h': size, 'vis_w': size}
    m = TENNGeneralModel(out_dir=os.path.join(HERE, 'outputs', 'diag_shape32'),
                         seed=1, core_overrides=ov)
    print('画布 %d×%d' % (size, size))
    seen = {}
    for nm in base:
        try:
            fr = frame(nm, size)
        except Exception as e:                       # noqa: BLE001
            print('%-9s 渲染失败 %s' % (nm, e))
            continue
        k = geo(m, fr)
        seen.setdefault(k, []).append(nm)
        print('%-9s %s' % (nm, k))
    print('---- 正多边形 n=3..12 ----')
    for n in range(3, 13):
        k = geo(m, poly(size, n))
        dup = ' NEW' if k not in seen else ('  撞:' + ','.join(seen[k]))
        seen.setdefault(k, []).append('poly%d' % n)
        print('poly%-2d   %s%s' % (n, k, dup))
    print('---- 唯一桶数 %d ----' % len(seen))
    for k, v in seen.items():
        if len(v) > 1:
            print('  撞桶 %s ← %s' % (k, v))


if __name__ == '__main__':
    main()
