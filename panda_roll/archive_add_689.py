# -*- coding: utf-8 -*-
"""归档 #689：开放域语义——空间关系查询能力（基于真实质心）。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)

ar['#689_SPATIAL_RELATION_QUERY'] = {
    'round': 689,
    'focus': '开放域语义推进：基于 #687a 的真实空间位置（vis_channel），在概念账本落地'
             '空间关系查询能力（最左/最右/左右邻居），可实测的空间关系理解。',
    'changes': [
        'concept.py 新增 spatial_query(kind, cid)：leftmost/rightmost/left_of/right_of，'
        '基于概念真实质心 vis_channel 排序与比较，证据为脉冲共现派生的真实空间位置'
        '（非统计聚类/向量距离）。挂在概念账本，属主链读出。',
    ],
    'validation': [
        'probe_695：2 对象同场 leftmost/rightmost 双 seed 2/2 全对（最左 circle/1、最右 square/2）。',
        '3 对象同场：最左、方的左邻正确；最右/方右邻误——因 triangle/3 被误识别为 square/3'
        '（概念形成层形状误判），空间查询机制本身对 circle/square 关系正确。',
        '离线 74/74 PASS（spatial_query 为只读新增，不改既有逻辑）。',
    ],
    'negative_results': [
        '探针初版把 _identity_of 的颜色（color_N 字符串）与期望 int 混用导致全“误”，'
        '统一格式后 2 对象真实通过——测量口径需与身份表示一致。',
    ],
    'residual_blockers': [
        '>2 对象同场概念形成缺陷：3 对象时 triangle/3 被误归属为 square/3（形状混淆），'
        '需排查注意串行化 >2 轮换 / 前端多连通域形状分类 / 归属竞争。本轮多对象已验证到 2 对象。',
        '_extract_relations_all 依赖 attrs["vision"]（身份实际存于 vision_shape/vision_color），'
        '关系自动建立可能因此落空，待修。',
        '开放域语义的指代消解、未见组合泛化推理、自由文本关系问答仍未实现——本项仅落地空间'
        '关系查询这一可测子能力，不等于开放域语义理解完整达成。',
    ],
    'main_chain_change': '纯新增只读查询方法，LIF/共现生长/归并数值未改。',
    'next': '>2 对象同场概念形成修复 + 听觉概念归并 + 长程链式推理控制器 + 开放域指代/组合泛化。',
}
with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
