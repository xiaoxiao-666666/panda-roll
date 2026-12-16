# -*- coding: utf-8 -*-
"""归档 #687b：长程难推理——多步链式推理控制器（结论回注，突破 3 步上限）。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)

ar['#687b_CHAIN_REASONING_SOLVED'] = {
    'round': 687,
    'focus': '长程难推理核心机制落地：多步链式推理控制器 ChainReasoner，结论回注串联，'
             '复用主链 48 LIF 推理柱做每步假设验证，脱离外部输入的内部多步推理，实测突破旧 3 步上限。',
    'diagnosis': [
        '原推理引擎是 A/B 两候选单步判别，max_depth=3 递归深度、plan BFS max_steps=3 为硬上限；'
        '结论仅设为工作目标、不回注成下一步前提，无多步链式串联——长程推理断层的根因。',
    ],
    'changes': [
        '新建 chain_reasoning.py::ChainReasoner：每步把当前节点的最近右邻（空间关系证据 '
        'exp(-d/tau)，d=真实质心通道差，脉冲共现派生）作假设 A、次近者作干扰 B，驱动 LIF 推理柱'
        '假设验证（ev_a>=floor 且 ev_a-ev_b>=margin 才接受）；结论 winner 回注为新当前节点，'
        '重置状态机进入下一步，直到目标/步数上限。步数上限由 max_steps 参数控制（默认 6，可调），'
        '绕开旧 max_depth=3。stall>60 拍无结论兜底终止（防死锁）；证据不足诚实终止不硬推。',
        'model.py：_drive_reasoning 加链式接管分支（仅 chain_reasoner.active 时，平时零影响）；'
        'reason_signal 纳入链式激活（无外部输入时也保持推理门增益，链式可纯内部推进）。',
    ],
    'validation': [
        'probe_697：4 圆空间链，1/2/3 步双 seed 全 PASS，path 精确等于真实空间链顺序、'
        '脱离外部输入（空输入）自主完成、done=True。',
        'probe_698：5 圆空间链，4 步双 seed 全 PASS（> 旧 3 步上限），path 走完 5 节点链不跑偏；'
        '5 圆概念形成干净、vis_channel 有序（3<7<12<16<21），color_5 独立识别。',
        '全回归：离线 74/74、多对象 joint 双 seed PASS、主课程三规模 retained=True 置信 1.000'
        '（链式改动对既有能力零副作用）。',
    ],
    'negative_results': [
        '链式启动瞬间 reason_signal 原为 0（无提问且推理柱 idle）会压住推理门增益致卡死，'
        '已把链式激活纳入 reason_signal。',
        '6 圆密集同场（16×16 帧挤 6 对象）概念形成混乱（color_1/3 身份未立、位置缺失），'
        '属 >4 对象密集同场的前端/归属瓶颈，非链式推理机制问题——4/5 圆间距适中时概念干净、'
        '链式正确。推理机制步数无 3 步硬限，演示长度受同场对象数（场景帧宽）限制。',
    ],
    'residual_blockers': [
        '更长链演示受 16×16 场景同场对象数限制；时序/因果链（不受空间帧限制、可任意长）'
        '的关系提取与链式迁移未做，是证明任意长链的下一步。',
        '分叉/带干扰的关系图多步推理（每步多候选竞争）当前用"最近右邻 vs 次近"两类，'
        '更复杂分叉与回溯未测。',
        '>4 对象密集同场概念形成（6 圆混乱）是独立瓶颈，与多对象扩展一并处理。',
    ],
    'main_chain_change': '链式调度复用既有 LIF 推理柱，不改 LIF/共现生长/归并数值；'
                         '证据来自概念账本真实空间位置，选择由推理柱脉冲活性+阈值完成，无旁路统计模型。',
    'next': '时序/因果链任意长链验证 + 分叉干扰多步 + >4 对象密集同场概念形成修复。',
}
with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
