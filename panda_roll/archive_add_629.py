# -*- coding: utf-8 -*-
"""归档追加：#629 商用级全链路脉冲类脑模型完整落地规格 v1（设计文档交付，无代码改动）。"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ARCH = os.path.join(ROOT, 'tenn_mvp', 'runs', 'boundary_archive.json')

with open(ARCH, 'r', encoding='utf-8-sig') as f:
    arch = json.load(f)

key = '#629_COMMERCIAL_FULLCHAIN_SPEC'
arch[key] = {
    "date": "2026-12-11",
    "kind": "fullchain_design_spec_delivery (no_code_change)",
    "scope": "基于 LEDGER 条目 1–41 与 boundary_archive #606–#628 已验证机制，一次性输出商用级全链路脉冲类脑模型落地规格：多模态编码、三态 LIF 主链、量子囊泡释放、延迟信用+共现压实可塑性、WM/LTM、推理柱状态机+WTA、同源核对回路、元认知/八门/内生信用、part_of 两阶段修订、输出合规管控、异常降级、部署与成本、卡点对照表。",
    "ledger": "LEDGER.md 条目 42；V3 §8/§9 #629",
    "main_chain_change": "无代码改动。交付文档 TENN_COMMERCIAL_FULLCHAIN_SPEC.md（候选体目录）。",
    "artifact": "panda_roll/TENN_COMMERCIAL_FULLCHAIN_SPEC.md",
    "evidence": {
        "verified_mechanisms_reused": "三态 LIF 语义（E/I/S，静默态钳位不归零、保留迹与募集资格）；囊泡量子释放（能量只调可用量、p_floor 保底）；资格迹 e_inc0.2/e_max2.0/tau25；延迟信用 credit_gate_gain=0.8*(1+0.3*ic)；重放三条件 silence28/energy5.0/cooldown20、age[20,260]、replay_len12、w0.6/0.4；推理柱 idle-premise(3)-hyp(4)-verify-concluded-cooldown8、floor0.18/margin0.15；WTA conf_floor0.55/margin0.25/temperature0.8/bg_inh0.35；元认知 abstain 三条；八门连续增益与阈值表；内生信用四分量只作调度增益；M4 形状四特征与形状/颜色分通道；同源核对（后继集重叠 J≥0.4 + 迹持续≥0.3，有限弱探测 n_probe6/n_succ3，adapt_thr 0.35 自调）。",
        "design_values_marked": "LIF 时间常数、三态阈值、量子释放参数、生长/修剪率等标为【设计】，与【已验】参数分列，落码时按 §10 隔离对照后转正。",
        "performance_claims": "§9 延迟/吞吐为按运算量推导的量级估算（<1 MFLOP/拍），明确标注非实测、附标定方法，不得当实测对外引用。"
    },
    "compliance_boundary": [
        "深层仅同类 LIF；适配器/读出/推理件挂主链与主链派生账本，无旁路独立模型作主路径。",
        "标签/监督只存在于环境层（二元信用）与输出层（合规过滤），不改核心突触硬连接；无反传/全局损失/优化器。",
        "三态保留：静默态不归零、抑制态独立传递抑制信息；囊泡量子不确定性与能量不压制规则写入规格。",
        "同源归并只用后继脉冲事件共现，核心层不用统计聚类/向量距离；本地 decide 闸门裁决保留。"
    ],
    "open_blockers": [
        "卡点 1 核心簇纯度混绑位于核心区：规格给出两参数（L1 侧抑制增益、簇合并门槛）的合规方向，执行前需用户授权，未授权不合并。",
        "卡点 2–8 均为外围/课程调度切口，可独立推进；各自验证方法见规格 §10。",
        "§9 性能指标未经目标硬件实测，上线前必须标定。"
    ]
}

with open(ARCH, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(arch, f, ensure_ascii=False, indent=2)

print('已追加 %s，键数=%d' % (key, len(arch)))
