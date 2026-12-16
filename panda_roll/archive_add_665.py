# -*- coding: utf-8 -*-
"""archive_add_665.py —— 归档 #665 前端颜色/形状脉冲槽补全（连续组合自主学习黄圆卡点根因定位 + 对症合规修复）。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)
ar['#665_FRONTEND_COLOR_SHAPE_SLOTS'] = {
    'round': 665,
    'focus': '连续多组合自主学习：全新颜色组合（黄圆 circle,color_4）核心不募集独立簇。'
             '定位根因链并在前端感知编码层补形状/颜色脉冲槽（合规对症修复）。',
    'root_cause_chain': [
        '现象：纯自主顺序暴露 蓝圆→红方→绿三角→红圆→蓝方→黄圆，前五对象独立，黄圆(全新色 color_4)不独立；核心簇数不为黄圆新增（probe_664/667）。',
        '根因1·前端颜色/形状未进脉冲通路：视觉 L0 只按质心 x 位置槽注入（events_to_l0 / model._spread_inject），形状、颜色仅作事件 tags 元数据，不参与 L0 发放；同位置对象 L0/L1 发放相同（probe_665 补槽前蓝圆/黄圆 L1 累计发放同一批神经元）。',
        '根因2·核心 L1 激发随学习推进衰减：补槽后 L0 形状/颜色槽注入正常、L0→L1 出连充分（颜色/形状槽 avg≈79/81，与位置/音频/文本槽相当，probe_668）；但黄圆段 L1 几乎不发放——失败 seed 0/40 拍、成功 seed 仅 2/40 拍 2 神经元（probe_671）；分层对照 L0 各阶段活跃 4-8/10 拍，L1 发放率逐阶段递减 蓝圆 9/10 → 蓝方/黄圆 0-1/10（probe_672），新颜色发放被已有圆通路高重叠吸收，未募集稳定独立簇。',
        '概念层归并/互斥判据核对正确：形状或颜色不同即判互斥（concept._sig_exclusive），视觉身份不同源不误并黄圆；同源前置归并不把异色圆并入。概念层无需改动。',
    ],
    'changes': [
        'perception.py L0 布局 64→88：追加形状槽 SHAPE_BASE=64 / SHAPE_N=8（circle=0,square=1,triangle=2，兜底槽3）、颜色槽 COLOR_BASE=72 / COLOR_N=16（color_id→槽位）；视觉事件带 shape_idx、color_id 字段。',
        'tenn_complete_model/model.py l0_map 构造：视觉事件除位置槽外，按形状槽、颜色槽各注入独立 L0 输入槽；_spread_inject 扩散区间 span 扩展 shape/color 两类。',
        'base_memory.py 默认 layer_sizes[0] 64→88（仅表层 L0 输入槽容量扩容，中心 LIF/STDP/三态/门控/稳态规则配方不变；large/xlarge 已显式 layer_sizes L0=128/160 覆盖，不受影响）。',
    ],
    'validation': [
        '离线 64/64 PASS（未回退）。',
        '课程回归 small/large retained=True、conf=0.851（#663 基线 0.833）、abstain=False、named=3、part_of=2、S10 弱侧正确拒答。',
        '形状 M4 验证 PASS。',
        '多 seed(20261209/1/2/3) 纯自主组合：蓝圆/红方/绿三角/红圆/蓝方全部稳定独立 ✓；黄圆独立率 2/4（临界波动，尚未稳定）。',
        '探针：probe_665 L1 归属、666 L0 槽位、667 命名关对照、668 接线统计、669 多 seed、670 新旧发放、671 段轨迹、672 分层发放率。',
    ],
    'verdict': '前端补槽把形状/颜色接入脉冲通路（根因1对症的必要修复），前五对象稳定分化；黄圆仍受核心 L1 激发/募集衰减限制，临界未稳，属深层残留卡点，未在本轮闭环。',
    'residual_blockers': [
        '核心 L1 对新颜色发放募集不足：L1 发放率随学习推进逐阶段衰减，新颜色簇募集不到活跃独立神经元组；需在脉冲共现/后继共现框架内排查 L0→L1 投递强度、门控放行、抑制累积、稳态阈值自适应（不得引入统计聚类/向量距离/反传/统计判别头）。',
        '自主命名回路开时黄圆立锚被干扰（probe_649 蓝方✓黄圆✗）：命名文本注入与临界分化耦合，待解耦排查。',
        '黄圆分化依赖阶段末段证据积累，鲁棒性不足；多 seed 稳定性待 L1 募集改善后复测。',
    ],
    'main_chain_change': '仅前端感知编码层（L0 表层输入槽）补形状/颜色通路；不改 LIF 动力学、STDP 规则、三态机制、囊泡量子释放、本地闸门终裁；核心突触硬连接与中心规则未改；无反传/梯度/统计判别头/旁路主模型。',
    'next': '核心 L1 新颜色募集（投递强度/门控/抑制/阈值合规排查）+ 自主命名回路耦合解耦。',
}
with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
