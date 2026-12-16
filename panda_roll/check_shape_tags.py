# -*- coding: utf-8 -*-
"""check_shape_tags.py —— 只读校验：课程帧经前端编码后的形状标签是否与渲染形状一致。

用途：长静默复现段出现“同身份重复锚点”时，先排除前端形状分类不稳定这一层。
对每个课程帧，按真实渲染位置扫描整幅画布，检查是否只出现单一形状标签。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from train_curriculum import _make_frame
from tenn_complete_model.perception import VisionEncoder

SHAPES = ['circle', 'square', 'triangle']
PAIRS = [('circle', 1), ('square', 2), ('triangle', 3), ('circle', 2),
         ('square', 1), ('circle', 4), ('triangle', 2), ('square', 4),
         ('triangle', 1), ('circle', 3), ('square', 3), ('triangle', 4)]
SHAPE_TAGS = {'circle', 'square', 'triangle', 'quad', 'blob'}

enc = VisionEncoder()
bad = 0
for i, (sh, co) in enumerate(PAIRS):
    cx = 4 + (i % 3) * 4
    size = 4 if sh == 'circle' else 3
    fr = _make_frame([(sh, co, cx, 8, size)])
    evs = enc.process(0, fr)
    tags = sorted({t for e in evs for t in e['tags'] if t in SHAPE_TAGS})
    fills = [round(e['feats'].get('fill', -1), 3) for e in evs]
    flag = '' if tags == [sh] else '  <== 形状标签不一致'
    if flag:
        bad += 1
    print(f'{i:2d} 渲染={sh}_color{co} cx={cx} size={size} -> 标签={tags} fill={fills} '
          f'事件={len(evs)}{flag}')
print(f'不一致帧={bad}/{len(PAIRS)}')
