# -*- coding: utf-8 -*-
"""
verify_shape_607.py —— 模块四离线可分性验证（M4 验证标准 V1/V3）

内容：
    1. 三类形状（三角/菱形/圆）各 ≥3 实例（不同尺寸/位置/颜色），
       经 VisionEncoder 真实提取四类几何特征，输出 3×3 两两 shape_key 距离矩阵；
       判据：类间 ≥0.3 且类内 ≤0.15；LOO 最近质心 3/3 全对。
    2. 隔离对照：同形状换色 → shape_key 不变；同色异形 → shape_key 变。
    3. 兼容回归：圆/方/菱形（原课程帧）形状标签核对。

运行：cd panda_roll && python verify_shape_607.py
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'tenn_complete_model')))
from perception import VisionEncoder

ENC = VisionEncoder({})


def render(shapes, h=16, w=16):
    frame = np.zeros((h, w), dtype=np.int32)
    for kind, color, cx, cy, size in shapes:
        for y in range(h):
            for x in range(w):
                if kind == 'circle' and (x - cx) ** 2 + (y - cy) ** 2 <= size ** 2:
                    frame[y, x] = color
                elif kind == 'square' and abs(x - cx) <= size and abs(y - cy) <= size:
                    frame[y, x] = color
                elif kind == 'triangle' and abs(x - cx) + abs(y - cy) <= size:
                    frame[y, x] = color
                elif kind == 'wedge' and 0 <= (x - cx) <= size \
                        and 0 <= (y - cy) <= (size - (x - cx)):
                    frame[y, x] = color                     # 直角三角（真 3 角）
                elif kind == 'diamond' and abs(x - cx) + abs(y - cy) <= size:
                    frame[y, x] = color
    return frame


def feats_of(frame):
    out = []
    for cells in ENC._regions(frame):
        f = ENC._region_features(cells)
        f['color'] = int(frame[cells[0][0], cells[0][1]])
        out.append(f)
    return out


def shape_key(f):
    c = min(int(f['corner_n']), 6)
    circ = f['circularity']
    p = 0 if circ < 0.55 else (1 if circ < 0.75 else 2)
    ang = f['curv_peak']
    k = 0 if ang < 45.0 else (1 if ang < 90.0 else 2)
    return 'c%dp%dk%d' % (c, p, k)


def key_dist(a, b):
    pa, pb = OpenPerf._parse_shape_key(a), OpenPerf._parse_shape_key(b)
    if pa is None or pb is None:
        return 1.0
    dc = 0.0 if pa[0] == pb[0] else min(0.5 + 0.25 * abs(pa[0] - pb[0]), 1.0)
    return 0.6 * dc + 0.2 * abs(pa[1] - pb[1]) / 2.0 + 0.2 * abs(pa[2] - pb[2]) / 2.0


import open_perception as _op  # noqa: E402
OpenPerf = _op.OpenPerception

CLASSES = {
    'triangle': [render([('wedge', 1, 3, 3, 6)]), render([('wedge', 1, 5, 4, 8)]),
                 render([('wedge', 2, 4, 5, 9)])],
    'diamond': [render([('diamond', 2, 8, 8, 4)]), render([('diamond', 2, 7, 8, 5)]),
                render([('diamond', 3, 9, 7, 3)])],
    'circle': [render([('circle', 1, 8, 8, 4)]), render([('circle', 2, 7, 9, 3)]),
               render([('circle', 3, 8, 7, 5)])],
}


def main():
    print('=' * 72)
    print('M4 离线可分性验证：三角 / 菱形 / 圆（各 3 实例）')
    print('=' * 72)
    keys = {}
    for cls, frames in CLASSES.items():
        keys[cls] = []
        for fr in frames:
            fs = feats_of(fr)
            assert len(fs) == 1, '每帧应恰一个连通区域: %s' % fs
            f = fs[0]
            sk = shape_key(f)
            keys[cls].append(sk)
            print('  [%s] shape=%s key=%s corner=%d circ=%.3f curv=%.0f perim=%d'
                  % (cls, f['shape'], sk, f['corner_n'], f['circularity'],
                     f['curv_peak'], f['perimeter']))
    # 类内 / 类间距离
    names = list(CLASSES)
    ok_intra, ok_inter = True, True
    print('-' * 72)
    for cls in names:
        ks = keys[cls]
        intra = max((key_dist(a, b) for i, a in enumerate(ks)
                     for j, b in enumerate(ks) if i < j), default=0.0)
        print('  类内最大距离 [%s] = %.3f (判据 ≤0.15)' % (cls, intra))
        ok_intra &= intra <= 0.15
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = min(key_dist(x, y) for x in keys[a] for y in keys[b])
            print('  类间最小距离 [%s vs %s] = %.3f (判据 ≥0.30)' % (a, b, inter))
            ok_inter &= inter >= 0.30
    # LOO 最近质心（桶空间）
    hits = 0
    for cls in names:
        for i in range(len(CLASSES[cls])):
            train = {c: [k for j, k in enumerate(keys[c]) if not (c == cls and j == i)]
                     for c in names}
            test = keys[cls][i]
            cents = {c: tuple(np.mean(np.array(
                [OpenPerf._parse_shape_key(k) for k in v]), axis=0))
                for c, v in train.items()}
            best = min(cents, key=lambda c: np.linalg.norm(
                np.array(OpenPerf._parse_shape_key(test)) - cents[c]))
            hits += (best == cls)
    print('-' * 72)
    print('  LOO 最近质心: %d/3 全对判据 → %d/9 实例正确' % (3, hits))
    # 隔离对照：换色不变 / 换形必变
    fr_a = render([('diamond', 2, 8, 8, 4)])
    fr_b = render([('diamond', 3, 8, 8, 4)])            # 同形换色
    fr_c = render([('circle', 2, 8, 8, 4)])             # 同色异形
    ka, kb, kc = shape_key(feats_of(fr_a)[0]), shape_key(feats_of(fr_b)[0]), \
        shape_key(feats_of(fr_c)[0])
    print('  隔离对照: 换色 shape_key %s→%s (须不变=%s) | 换形 %s→%s (须变=%s)'
          % (ka, kb, ka == kb, ka, kc, ka != kc))
    # 兼容回归：课程帧
    trio = {'circle': render([('circle', 1, 4, 8, 4)]),
            'square': render([('square', 2, 12, 8, 3)]),
            'diamond_L1': render([('triangle', 3, 8, 8, 4)])}
    print('-' * 72)
    for nm, fr in trio.items():
        f = feats_of(fr)[0]
        print('  课程帧 [%s] → shape=%s corner=%d circ=%.3f'
              % (nm, f['shape'], f['corner_n'], f['circularity']))
    circle_ok = feats_of(trio['circle'])[0]['shape'] == 'circle'
    square_ok = feats_of(trio['square'])[0]['shape'] == 'square'
    diamond_ok = feats_of(trio['diamond_L1'])[0]['shape'] not in ('circle',)
    verdict = ok_intra and ok_inter and hits == 9 and ka == kb and ka != kc \
        and circle_ok and square_ok and diamond_ok
    print('=' * 72)
    print('M4 验证判定: %s' % ('PASS' if verdict else 'FAIL'))
    return 0 if verdict else 1


if __name__ == '__main__':
    sys.exit(main())
