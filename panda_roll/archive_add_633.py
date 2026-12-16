# -*- coding: utf-8 -*-
"""archive_add_633.py —— 归档 #633 真三角形渲染修复。"""
import json, os
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)
ar['#633_TRIANGLE_RENDER_FIX'] = {
    'round': 633,
    'focus': '课程 triangle 渲染 bug 修复：曼哈顿菱形→真直角三角形 + 布局防出界黏连',
    'changes': [
        '_make_frame triangle 由 abs(x-cx)+abs(y-cy)<=size（曼哈顿距离=菱形，前端实测 quad）'
        '改为 wedge 直角三角形 0<=(x-cx)<=size 且 0<=(y-cy)<=(size-(x-cx))，与 verify_shape_607 真三角一致',
        'FRAME_TRIO 重排 circle(4,10,3)/square(12,10,2)/triangle(4,2,4) 防 wedge 出界与黏连；'
        'FRAME_TRIANGLE=(GREEN,5,4,6)、V2=(GREEN,9,6,4)',
        '前端逐帧验证：FRAME_TRIANGLE/V2 corner=3 分类 triangle（旧为 quad）；TRIO 3 region  cleanly 分离',
    ],
    'validation': [
        'probe_633_frames 全部 7 帧 PASS：单形状帧各 1 正确 region，trio 3 region 各形状正确',
        '渲染修复后 small/large 课程 retained=True、S9/S11=(circle,color_1)、S10=weak_ask_abstained、'
        'conf=0.675（较修前 0.667 略升）、named=3、part_of=2',
        '离线回归 PASS 64/64 ALL PASS；形状 M4 PASS（verify_shape 用 wedge/diamond 独立帧不受影响）',
        'weak_ask 误指判定保留 #632 的颜色口径 color_3（真三角 vision_shape=triangle 后文本判定亦可，颜色更稳健）',
    ],
    'verdict': '课程渲染与前端分类口径已一致，真三角形被正确识别；判别闭环不回退。'
               '此前“概念名不副实（triangle 实为菱形）”的根因已除。',
    'next': '成体系人学课程扩展 + 训练效果保持 + 持续学习/自主学习能力实测',
}
with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
