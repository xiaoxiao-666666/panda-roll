# -*- coding: utf-8 -*-
"""归档 #675/#676/#677：扩域压力、长静默重复锚点根因、共现时效与身份唯一性修复。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)

ar['#675_UNSEEN_EXT_DOMAIN'] = {
    'round': 675,
    'focus': '扩域压力：学完 12 组合后追加未见颜色(circle/5、square/6)与未见形状(quad/1、quad/4)，检验新组合能否独立成锚且旧知识零丢失。',
    'root_cause_chain': [
        '首次失败是探针自身缺陷：train_curriculum._make_frame 无 quad 分支，菱形帧全零 → 无视觉事件、L1 静默，判为“扩域失败”属假失败。已补真菱形渲染 abs(x-cx)+abs(y-cy)<=size。',
        '二次失败仍是布局缺陷：quad 帧 cx=12、size=4 贴边被裁。改为居中渲染（cx=6+(i%3)*2、size=5/3）后恢复正常。',
        '前端形状分类另做只读校验（check_shape_tags.py）：12 个课程帧逐一过 VisionEncoder，全部只出现渲染形状标签，形状不一致帧 0/12，排除前端分类不稳定这一层。',
    ],
    'validation': [
        'seed=1 扩域：circle/5、square/6、quad/1、quad/4 四项全部独立，旧 12 组合全在、无重复，总身份 16，t=720。',
        'seed=3 扩域：同样 PASS，总身份 16，旧知识丢失段=[]。',
        '结论：未见颜色与未见形状都能募集独立锚点，旧课程判别不回退。',
    ],
    'artifacts': ['probe_683_unseen_ext.py', 'check_shape_tags.py', 'train_curriculum.py（quad 渲染分支）'],
    'verdict': '扩域能力成立（限当前形状/颜色词表与课程布局）；quad 两次“失败”均为探针缺陷，不计入模型负结果。',
}

ar['#676_LONG_SILENCE_DUP_ROOT_CAUSE'] = {
    'round': 676,
    'focus': '长静默 200 拍后复现段出现“同视觉身份两个锚点”的根因定责。',
    'root_cause_chain': [
        '静默本身无损伤：静默后仍 12 身份、丢失=[]、新增=[]；probe_689 证明静默期无漂移，改判/删除只发生在复现段内。',
        '逐拍追踪（probe_688/691/694）暴露三处真实机制缺陷，而非记忆衰减本身：',
        '① 共现跨段污染：_signature_of 回看窗 4 个形成周期（20 拍），而课程段长 12 拍，签名会把上一段的形状/颜色标签计入本段。实测 circle_2 段用 raw 11.0 的 square 标签建出 square/color_2 新锚；更严重时把已有 circle_2 锚点的主导标签顶成 square_1。',
        '② 归一化掩盖证据量：签名按模态归一（每模态和恒为 1），raw=0.0026 的残留共现归一化后也显示 0.5，于是“零证据碎片”被当成完整身份，t=716 直接用该碎片建出 circle/color_4 重复锚点。',
        '③ 同身份可重复立锚：新锚点成立只看形状+颜色两维是否齐备，不检查该身份是否已有锚点，长静默后同一对象可短暂挂两个锚点，再由 sibling merge 收回，形成“重复—回并”抖动。',
        '另查明概念成员集合膨胀（每概念 77–96 个 L1 成员、两两 Jaccard 均值 0.89）是结构常态，对象区分靠身份签名而非专属神经元群；受红线约束不能用成员分离或统计聚类解决。',
    ],
    'negative_results': [
        '把身份属性改为“raw 持久证据主导占比”版本：属性大面积落空，概念互斥失效，整层从 12 身份塌到 7–9，已弃用。',
        '把身份唯一性写成“形状或颜色任一维相同即视为已被占用”：同形异色被一起挡掉，整层塌成每形状一个概念（3 身份），已弃用；必须两维同时相等才判同身份。',
        'raw_new_min 取 0.5 时三角类（面积小、强度低）证据量不足，学习末少建 triangle_3 锚点（11 身份），说明门槛必须按实际证据量级取 0.1 而不是拍脑袋取大值。',
    ],
    'artifacts': ['probe_684_long_silence.py', 'probe_688_silence_dup2.py', 'probe_689_concept_drift.py',
                  'probe_690_concept_members.py', 'probe_691_silence_revisit_trace.py',
                  'probe_694_cid3_sig.py', 'probe_695_seed1_identity.py'],
    'verdict': '长静默“改判/重复锚点”的根因不在记忆保持，而在概念账本的三处判据缺陷：共现无时效权重、证据量被归一化掩盖、身份不唯一。',
}

ar['#677_COOC_AGE_GATE_AND_IDENTITY_UNIQUE'] = {
    'round': 677,
    'focus': '按 #676 根因做合规修复，并完成长静默/多 seed/交错顺序压力回归。',
    'changes': [
        'concept._signature_of：共现按龄衰减加权 w *= intensity * sig_age_decay**age（sig_age_decay 默认 0.7，调节域 0.4–0.9）。跨段残留（>10 拍）权重降到千分之几，本段证据不受影响。',
        'concept.form_concepts：新增证据量闸——簇的原始视觉证据总和低于 raw_new_min（默认 0.1，调节域 0.05–0.5）时，本周期不参与归属也不立锚，随集群老化；防止归一化把零证据伪装成完整身份。',
        'concept._identity_owner：新增身份唯一性判据，形状与颜色两维同时相等才算同一身份（缺任一维不判），用于新锚点成立前查重。',
        'concept._extract_attributes_all：已锚定的视觉身份（形状/颜色）一旦写入即保持，不再被衰减后的弱证据擦除或改写；音频/文本等可变属性照常更新。',
        'concept._blend_into：视觉身份标签受主锚点保护（不吸收异形状/异颜色标签），merge/同源/回并三处统一走该入口。',
        '删除 concept.py 内全部 TENN_DBG 调试打印与 import os，清理临时调试面。',
        'tests_offline.py 新增三条固化判据：时效加权（fresh 1.0000 vs 跨段 0.000000）、零证据碎片不立新锚、同身份重复证据不新增锚点 + 同形异色正常分化。',
    ],
    'validation': [
        '离线 74/74 PASS（原 68 条 + 新增 6 条断言）。',
        '长静默 200 拍后复现：seed=1、seed=3 均 PASS，异常段=[]，总身份 12，丢失=[]，新增=[]，t=776。',
        '十二组合 blocked 顺序：seed=1/3 PASS（synapses 11268/11211）；seed=5/7/11 PASS（synapses 11427/11634/11782，簇 51/48/53）。',
        '十二组合 interleaved 交错顺序（新增覆盖）：seed=1/3 PASS，身份 12，synapses 11480/12039，簇 64/62。',
        '扩域 seed=1/3：总身份 16、旧知识丢失段=[]（回归不回退）。',
        '课程 small：S9/S11=(circle,color_1)、retained=True、abstain=False、named=3、part_of=2、S10=weak_ask_abstained，conf=0.752（较 #674 的 0.878 下降，仍在 0.5 阈值以上）。',
        '自主命名三 seed 6/6；强制 delay=0 命名 seed=1/3 均 PASS；形状 M4 PASS（类内 0、类间 0.450–0.600、LOO 9/9）。',
    ],
    'residual_blockers': [
        '课程置信 0.878→0.752：时效加权使证据窗口更窄，判别证据量下降；结论仍达标（>0.5、retained=True），但裕量变小，若后续加严阈值需重新标定 rc_conf 相关参数。',
        '概念成员集膨胀（77–96 成员/概念、Jaccard 0.89）未处理，受红线约束只能靠身份签名区分，不能用成员分离或统计聚类。',
        '核心簇数与视觉概念数仍非一对一（十二组合约 46–64 簇 vs 12 概念），簇老化/回收机制未定论。',
    ],
    'main_chain_change': '只改概念账本判据（签名共现时效权重、证据量闸、身份唯一性、身份恒常、主锚点保护），不写突触权重；LIF、STDP、三态、囊泡量子释放、本地 decide 终裁、L0 布局均未改；判据全部来自真实脉冲共现与事件强度，不读外部标签、不做统计聚类/向量距离/反传/梯度。',
    'next': '若要继续压实：给概念账本加簇老化/回收以收敛簇-概念比；重标定置信温度使裕量回到 0.85 以上；扩到更多 seed 与更长静默（500 拍以上）复测。',
}

with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
