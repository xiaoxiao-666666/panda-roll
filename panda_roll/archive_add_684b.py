# -*- coding: utf-8 -*-
"""归档 #684b：多对象同场修复进展（身份独立达成，选择性激活残留）。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)

ar['#684b_MULTI_OBJECT_IDENTITY_SPLIT_FIX'] = {
    'round': 684,
    'focus': '在 #684 根因（同拍共现把同场多对象绑成一簇）基础上落地修复，'
             '目标：同场多对象各自成独立身份概念、复现能选择性激活单个对象。',
    'changes': [
        'concept.py：新增 _vision_identity_pairs_near（同拍多对象检测）/_sub_signature/'
        '_assign_concept（归属逻辑抽出复用）；form_concepts 在同拍 ≥2 身份时把混合簇签名'
        '按视觉身份拆成独立子签名分别归属。单对象每拍至多 1 个 vision 事件→pairs 空→'
        '走原路径，行为零变化。',
        'concept.py::_classify_all：conflict 判据加身份互斥否决——同码但视觉身份互斥'
        '=同场不同对象共享簇（共享表征正常），不是同一对象的签名漂移，不再误判 conflict。',
        'model.py::step：注意串行化——同拍 ≥2 个视觉对象时逐拍轮换只放行一个焦点对象进核心，'
        '其余对象由对象恒常回环保持，避免同拍共现把多对象 L1 表征绑死。单对象不触发，零影响。',
        '探针：probe_685 复现区分改“段末活跃(last_active 近期推进)”判据；新增 probe_687 复现诊断。',
    ],
    'validation': [
        '同场训练后身份独立达成：joint seed=1/3 训练后身份=[circle/1, square/2]，目标齐=True、'
        '伪概念=[]（修复前只成 1 个 square/2 混合概念）。',
        '回归安全：全部改动后离线 74/74 PASS；500 拍静默 seed=1/3 双 PASS（异常段空、总身份 12）。',
        'conflict 误判修复：同场两概念不再互相标 conflict。',
    ],
    'negative_results': [
        '复现选择性激活仍未通过：复现单圆时 square/2 概念的 last_active 仍被推进。'
        '逐层压实：注意串行化（感知层防同拍共现）+ 概念拆分（身份分开）都做了，但复现激活'
        '由共享 L1 表征驱动——同场共现生长把两对象表征绑死，复现单圆激活整个共享表征，'
        'square 偏向簇随之部分激活，且其签名经 4 周期回看含 square/2 历史残留、主导 square/2，'
        '被误归属更新。这是 binding problem（绑定问题）的核心：概念层能分开身份标签，'
        '分不开由共享表征驱动的复现激活。',
    ],
    'residual_blockers': [
        '下一刀（根因明确）：复现/归属时加“当前形成周期新视觉证据”闸——只靠历史残留存活的簇'
        '在当前段不参与归属（w_age 衰减不足以致其主导）。须回归学习早期弱簇不被误挡。',
        '更彻底：表征层对象槽位（同拍不同对象路由到可分 L1 子表征），使选择性激活在表征层成立；'
        '注意串行化的逐拍轮换太密（仍落在 STDP 时间窗内），块轮换/对象槽位是后续方向。',
    ],
    'main_chain_change': '改动集中在概念账本归属与输入注意门控；LIF/共现生长/归并数值公式未改；'
                         '单对象课程走原路径，离线 74 与 500 静默回归全过。',
    'next': '当前周期证据闸收口选择性激活，再评估是否需表征层对象槽位；随后工程实时性、规模。',
}
with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
