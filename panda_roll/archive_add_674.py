# -*- coding: utf-8 -*-
"""归档 #673/#674：核心 L1 衰减定责与事件驱动欠应答恢复最终闭环。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)
ar['#673_L1_DECAY_ROOT_CAUSE'] = {
    'round': 673,
    'focus': '拆解 #665 补形状/颜色槽后黄圆仍不稳定的深层根因：区分前端供给、稳态缩权、长静默修剪与概念账本。',
    'root_cause_chain': [
        'L0 各阶段持续活跃，L1 却从蓝圆约 9/10 拍逐步降至蓝方/黄圆约 0–1/10 拍；失败 seed 黄圆段 40 拍 L1 全静默，成功 seed 也仅 2/40 拍、2 个神经元。',
        '初始 L0→L1 权均约 0.95，经每 20 拍稳态缩放至蓝方末约 0.12–0.14。原规则把高扇入 L1 的全部输入拉向 target_total=3.0；其出生输入预算约 70，每轮被 scale_min=0.5 腰斩，形成指数衰减。',
        '第 200 拍恰为黄圆首次出现。原长静默修剪即使权重很强也删除：seed=1 总突触 14437→7378、L0→L1 出边 6666→1766；seed=3 总突触 14625→7267。黄槽并非全被删，根因是权重衰减与连接塌方叠加。',
        '四臂消融：BASE seed=1 六组 111110、seed=3 111111，但两者后期 L1 近零；NO_SCALE 两 seed 均 111111 且 L1 恢复；NO_HARD_PRUNE 两 seed 虽 111111 但 L1 仍衰减到零，证明只看概念命中会掩盖核心静默。NO_SCALE+NO_HARD_PRUNE 的 seed=1 六组全过、黄圆末10拍 L1 均发 3.2、L0→L1 均权约 0.914。',
        '概念层颜色互斥与同源归并无误并黄圆；不采用统计聚类、向量距离或标签硬写来修复。',
    ],
    'negative_results': [
        '全层出生预算、整个 L1 出生预算、仅 L0→L1 持续预算保护均导致课程 S9=None、retained=False；即使 S11 最终回到蓝圆，也不满足旧课程不回退，未采纳。',
        '原缩权+新修剪课程通过（S9/S11 蓝圆、retained=True、conf=0.895、S10正确拒答），但不能单独解决 L1 衰减；修剪修复可保留，持续稳态参照改动不可保留。',
    ],
    'artifacts': ['probe_673_prune_timing.py', 'probe_674_ablate.py', 'probe_679_variant_course.py', 'plasticity.py.bak673', 'topology.py.bak673'],
    'verdict': '主因定为固定低输入预算的稳态缩权；资源保护缺口定为强边也可被长静默硬剪。最终方案必须局部、事件驱动，不能以持续托住全部感知权重换取组合命中。',
}
ar['#674_EVENT_DRIVEN_L1_RECOVERY'] = {
    'round': 674,
    'focus': '在 TENN 红线内同时恢复连续多组合独立募集与旧课程判别/保持/置信/拒答。',
    'changes': [
        'plasticity.py 新增 L0→L1 feedforward_initial 出生权重账本、activity_window=scaling_period 与可塑性时钟 self.t；record_step 每拍记录时间。',
        '稳态缩放默认仍逐后件使用冻结 target_total=3.0。仅当 L1 后件近窗发放率低于其 target_rate，且存在近 activity_window 内真实发放的 L0 前件时，把这些活跃 L0→L1 入边单独成组，围绕其出生权重总和做有界乘性恢复；其余入边及无活跃前件情形仍走原规则。',
        'topology.py 修剪改为弱且超龄才删除：强边不因久静默单独删除，弱边仍按 prune_weak_grace/prune_silent_limit 清理，并保留最小输入/输出连接兜底。',
        'tests_offline.py 新增高扇入恢复、无活跃前件不恢复、强边保留、弱边修剪判据。',
    ],
    'validation': [
        '离线 68/68 PASS：活跃前件+低后件时恢复比值 1.0000；清空活跃前件后总权由 62.806 按旧规则降至 32.437；强边久静默保留、弱且久静默正常删除。',
        '课程 small/large：S9=(circle,color_1)、S11=(circle,color_1)、retained=True、conf=0.878、abstain=False、named=3、part_of=2、S10=weak_ask_abstained；不低于 #665 基线。',
        '纯自主四 seed 20261209/1/2/3：蓝圆、红方、绿三角、红圆、蓝方、黄圆六组全部独立，黄圆独立率 4/4。',
        '自主命名开启三 seed 1/2/3：六组全独立；强制 delay=0 命名 seed=1/3 均 6/6 PASS，文本命名回路真实触发且身份完整。',
        '十二组合（三形状×四颜色）双 seed 1/3：每组均形成独立视觉身份、无重复；学习末 missing=[]；倒序复现各 12/12，无缺失、无重复；最终分别 t=576、synapses=11268/11211。',
        '形状 M4 PASS：类内距离 0、类间距离 0.450–0.600、LOO 9/9；共享形状后仍可按颜色/条件分开。',
    ],
    'verdict': '本轮指定的持续学习与连续多组合自主学习卡点闭环：新组合可独立募集，旧任务不回退，自主命名与文本回路通过，长序列倒序复现通过。该结论限当前课程、对象/颜色/形状集合、seed 与拍数，不等同无限组合容量或通用商用智能已证明。',
    'residual_blockers': [
        '十二组合中核心簇数约 46–54，明显多于 12 个视觉概念；簇与概念非一对一，不能当概念分裂计数，但表征碎片/资源增长仍需单独定责。',
        '部分阶段 L1 末10拍均发接近 0，后期组合虽可恢复发放，但裕量有限；未覆盖无限颜色、无限课程、任意随机种子。',
        '自主命名默认 delay=12 时六组在命名前已独立，autoname 日志为空属时序结果；强制 delay=0 已单独验证命名回路，不能用空日志误判回路失效。',
    ],
    'main_chain_change': '只改核心可塑性中的局部事件驱动稳态恢复与弱且静默修剪；LIF、STDP、三态、囊泡量子释放、本地 decide 终裁均不变。触发只看真实脉冲活动，不看对象名、颜色名、课程阶段或外部标签；无反传/梯度/统计聚类/向量距离/旁路统计头。',
    'next': '如需继续扩域，先定责核心簇数与视觉概念数的非一对一增长，并做未见颜色/形状、长间隔静默和更多 seed 的压力回归；不得把本轮有限域通过外推为无限容量。',
}
with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
