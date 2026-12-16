# -*- coding: utf-8 -*-
"""
output_vision.py —— 视觉输出执行器（对象/空间/场景状态 → 图像渲染 → PGM）

职责：
    执行出口之四：把结论概念的视觉属性（位置通道、颜色标签、形状标签）
    组织成场景渲染：在网格上按形状（方形=满填充、圆形=半径内）与颜色
    逐像素绘制，输出真实图像文件（PGM P2 格式）。执行器侧渲染，不反向
    改写中心。

本文件不是什么：
    - 不是中心：只读概念视觉属性，产出图像文件；
    - 不是扩散/生成模型：渲染规则显式，无外部教师。

✅ 保留（执行器统计/渲染允许）
➕ 新增（推导依据：G-01 属性主导标签提取 → 渲染取概念签名主导视觉标签）
"""

import numpy as np


def _djb2(s):
    """确定性字符串哈希（跨进程稳定）。"""
    h = 5381
    for ch in str(s):
        h = ((h * 33) + ord(ch)) & 0x7FFFFFFF
    return h


class VisionOutput:
    """视觉出口：概念视觉属性 → 网格渲染 → PGM 文件。"""

    def __init__(self, params=None):
        p = {} if params is None else params
        self.H = int(p.get('out_vis_h', 32))        # 输出高 | 像素 | 32
        self.W = int(p.get('out_vis_w', 32))        # 输出宽 | 像素 | 32
        self.bg = 0                                 # 背景灰度
        self.palette = {1: 90, 2: 180, 3: 60, 4: 220}   # 颜色标签 → 灰度
        self.last_file = None

    # ------------------------------------------------------------------ #
    def _position_from(self, info):
        """视觉位置：由签名主导通道推导（显式，见概念层视觉通道规则）。"""
        attrs = info.get('attrs', {})
        vtag = attrs.get('vision', None)
        if vtag is None:
            return self.W * 0.5
        return (_djb2(vtag) % 24) / 23.0 * (self.W - 1)

    # ------------------------------------------------------------------ #
    def render(self, conclusions, concept_mgr, fname):
        """渲染：每个结论概念按其属性绘制形状（逐像素显式循环）。"""
        grid = np.full((self.H, self.W), self.bg, dtype=np.int32)
        for cid in conclusions:
            info = concept_mgr.recall(cid)
            if info is None:
                continue
            attrs = info.get('attrs', {})
            color_tag = attrs.get('vision_color', 'color_1')
            gray = self.palette.get(int(color_tag.split('_')[1]) if color_tag else 1, 90)
            shape = attrs.get('vision_shape', 'blob')
            cx = int(round(self._position_from(info)))
            cy = self.H // 2
            radius = max(2, min(6, 2 + len(info.get('cluster_ids', [])) // 4))
            for y in range(max(0, cy - radius), min(self.H, cy + radius + 1)):
                for x in range(max(0, cx - radius), min(self.W, cx + radius + 1)):
                    if shape == 'circle' and (x - cx) ** 2 + (y - cy) ** 2 > radius ** 2:
                        continue
                    grid[y, x] = gray
        # PGM P2 文本格式写出（真实图像文件）
        with open(fname, 'w', encoding='ascii') as fh:
            fh.write('P2\n%d %d\n255\n' % (self.W, self.H))
            for y in range(self.H):
                fh.write(' '.join(str(grid[y, x]) for x in range(self.W)) + '\n')
        self.last_file = fname
        return fname, grid
