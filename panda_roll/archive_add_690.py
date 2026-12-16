# -*- coding: utf-8 -*-
"""归档 #690：概念成员高重叠——活跃串扰修复（last_active 回并污染 + 身份区分门控）。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)

ar['#690_CONCEPT_OVERLAP_CROSSTALK_FIX'] = {
    'round': 690,
    'focus': '实测概念成员高重叠（12 概念两两 Jaccard 73–77%），定位其对“共享后能否分开”'
             '的真实危害在 active_concepts 活跃列表串扰（非最终判别输出），用两处合规修复收口。',
    'measurements': [
        '12 组合课程：概念簇大小 mean≈78/96，两两 Jaccard 重叠 seed1 mean=0.732/max=0.979、'
        'seed3 mean=0.765/max=1.000，>0.5 占比 88–91%（成员高重叠为结构事实）。',
        '复现单对象时 active_concepts 活跃列表严重串扰：复现一个对象会把全部 12 个概念都带活跃'
        '（活跃选择性 1/12、0/12）——共享簇发放把所有共享概念 active 抬过 0.02 阈值。',
        '关键甄别：最终判别/检索走 evidence_for 归一化证据，输出层面本就能分开（真实语料 6/6、'
        '多对象选择性 PASS、_assign_concept 复现归属零错误）；串扰仅发生在 active 活跃读出接口。',
    ],
    'changes': [
        'concept.py::_merge_siblings：回并是账本整理而非真实输入激活，不再把 last_active 刷成当前 t'
        '（原 433 行 a["last_active"]=self.t 会伪造“当前被激活”，污染复现/活跃判据）。真实激活仅由'
        '_assign_concept 的 merge/bind 推进。',
        'concept.py::_classify_all：新增活跃的身份区分门控。取当前拍（e.t==self.t）vision 事件标签'
        '集合，分维度（当前拍出现颜色维才查颜色、形状维才查形状）判定概念已确立身份是否与当前输入'
        '匹配；不匹配的共享概念活跃清零（active_id_gate=0.0），匹配的保持。无视觉输入（静默/纯听觉）'
        '不门控，退化为簇发放本身。标签在事件层，不改深层动力学/归属/学习。',
    ],
    'validation': [
        '复现活跃串扰消除：身份门控后复现单对象不再带出任何错误身份（原带全部 12 个→错误清零），'
        '活跃选择性 seed1 1/12→8/12、seed3 0/12→6/12。',
        '全回归：离线 74/74 PASS；多对象同场 joint seed=1/3 双 PASS（身份独立、单圆/单方区分、'
        '同场双激活保持，与注意串行化兼容）；主课程三规模 retained=True、置信均 1.000。',
    ],
    'negative_results': [
        '第一版门控用 recent_events(80) 近窗标签，被跨段历史身份污染而失效；改当前拍标签才生效。',
        '门控系数 0.1 不够——共享簇 base 发放高，×0.1 仍过 0.02 阈值；不匹配需清零。',
        '探针判据两轮纠偏：last_active 受回并污染（假象串扰）、_assign_concept 复现期静默（对象已学稳'
        '无新归属）都不足以判复现选择性；真实判据是 active_concepts 的脉冲活跃 + 身份门控。',
    ],
    'residual_blockers': [
        '部分对象复现时活跃身份=[]（正确对象 base 发放不足，非串扰）——属表征强度/长课程衰减问题，'
        '与 #673/#679 表征维持相关，非本项重叠串扰。',
        '成员高重叠本身（73–77%）作为共享权重保留（用户认可共享正常），本项修的是“共享后活跃能否'
        '分开”，已达成；簇一对一表征压缩（降冗余）未做，属效率优化而非功能正确性。',
    ],
    'main_chain_change': '改动在概念账本活跃读出与回并时间戳，LIF/共现生长/归并数值公式未改；'
                         '离线/多对象/主课程全回归通过。',
    'next': '长程难推理（已诊断：单步判别+max3+哈希伪空间+结论不回注）、听觉理解、开放域语义。',
}
with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
