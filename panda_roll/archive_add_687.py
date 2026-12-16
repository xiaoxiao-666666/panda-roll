# -*- coding: utf-8 -*-
"""归档 #687a：长程难推理前置——真实空间关系修复（_vision_channel_of 用真实质心）。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)

ar['#687a_REAL_SPATIAL_RELATION_FIX'] = {
    'round': 687,
    'focus': '长程难推理现状核查 + 前置缺陷修复：left_of/right_of 原由“签名标签哈希%24”派生，'
             '是伪空间序；改为视觉事件真实质心 channel，空间关系落到真实左右。',
    'diagnosis': [
        '推理引擎（reasoning.py，48 个同类三态 LIF 推理柱）是 A/B 两候选的假设验证（单步判别），'
        '非任意链式推理；max_depth=3、plan_steps BFS max_steps=3 为硬上限。',
        '结论经 _conclusion_events 设为工作目标，但未回注成下一轮前提，无多步链式串联控制。',
        'relations 仅 left_of/right_of/part_of，每关系一名（线性无分叉）。',
        'perception 视觉事件本带真实质心（207 行 channel=round(cx/(W-1)*(VIS_N-1))、feats 含 cx/cy），'
        '但 _vision_channel_of 用签名标签哈希%24 当空间位置——有真实数据却用伪序。',
    ],
    'changes': [
        'concept.py 新增 _vis_channel_of_members(members, shape, color)：近窗内与簇共现的 vision 事件'
        '真实 channel 按时效/强度加权均值；多对象同场按概念身份过滤（事件形状/颜色与概念身份冲突才跳过），'
        '只累积本对象质心，避免多对象被平均到中间。',
        '_assign_concept 的 merge/bind/new 三分支把该真实空间位置存 oc["vis_channel"]（merge/bind 用'
        '_identity_of(oc) 身份过滤，new 用签名主导标签 la）。',
        '_vision_channel_of 改用 oc["vis_channel"]（真实质心通道）替代标签哈希伪序。',
    ],
    'validation': [
        'probe_693_spatial：左圆(circle/1,x=2) 右方(square/2,x=13) 同场，vis_channel circle/1=4.0 < '
        'square/2=19.0，真实左右序正确，seed=1/3 双 PASS（修复前两概念都被平均成 11.41，序 FAIL）。',
        '离线 74/74 PASS（空间关系改动无回归）。',
    ],
    'negative_results': [
        '第一版 _vis_channel_of_members 不按身份过滤，多对象同场共享簇把两对象质心平均成同一值（11.41），'
        '空间序失效；按概念身份过滤后才分开（4.0 vs 19.0）。',
    ],
    'residual_blockers': [
        '多步链式推理控制器（结论回注串联、>3 步不跑偏）未实现——当前仍是单步 A/B 判别。',
        'relation_dist 阈值使相距较远的对象不建 left_of/right_of（本探针两对象 channel 差 15 未建关系），'
        '空间链课程与链式推理验证仍待做。',
        '听觉理解（多音/节奏/音色）、开放域语义（指代/组合泛化/关系查询）尚未实质推进。',
    ],
    'main_chain_change': '仅改空间关系派生的数据源（真实质心替代哈希），不动 LIF/共现生长/归并数值；'
                         '离线回归通过。',
    'next': '链式推理控制器 + 空间链课程实测多步；听觉多音扩展；开放域语义组合泛化/指代。',
}
with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
