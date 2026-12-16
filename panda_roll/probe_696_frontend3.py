# -*- coding: utf-8 -*-
"""probe_696_frontend3.py —— >2 对象同场前端形状分类诊断（只读）。

3 对象帧（circle/square/triangle 不同色、水平排列），直接看 perception.process
输出的每连通域形状/质心通道，定位 triangle 被误判 square 是前端还是核心问题。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import _make_frame
from perception import VisionEncoder


def main():
    p = VisionEncoder({})
    objs = [('circle', 1, 4, 8, 4), ('square', 2, 8, 8, 3), ('triangle', 3, 12, 8, 3)]
    frame = _make_frame(objs)
    print('输入对象:', [(o[0], o[1], 'x=%d' % o[2]) for o in objs], flush=True)
    evs = p.process(0, frame)
    print(f'前端连通域事件数={len(evs)}', flush=True)
    for e in evs:
        f = e['feats']
        print(f"  shape={e['tags'][0]} color={e['tags'][1]} chan={e['channel']} "
              f"cx={f['cx']:.1f} area={f['area']:.0f} feats={f}", flush=True)


if __name__ == '__main__':
    main()
