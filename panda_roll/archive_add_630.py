# -*- coding: utf-8 -*-
"""归档追加：#630 通用智能体级完整脉冲类脑模型设计 v2（9 卡点机制级解法，设计交付，无代码改动）。"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ARCH = os.path.join(ROOT, 'tenn_mvp', 'runs', 'boundary_archive.json')

with open(ARCH, 'r', encoding='utf-8-sig') as f:
    arch = json.load(f)

key = '#630_AGENT_FULLCHAIN_SPEC_V2'
arch[key] = {
    "date": "2026-12-11",
    "kind": "agent_level_fullchain_design_spec (no_code_change)",
    "scope": "在 #629 v1 基础上补全 9 项卡点的机制级解法：概念分裂（锚点+条件通路+桥接自生长）、对象恒常（L2 恒常池回环）、新奇失控（阈值自调+有限弱探测+归并优先+探测预算）、长程推理断层（目标栈+L4 自锁回环+每步重锚定）、静默态孤岛（弱侧漏+隐性关联 latent_link）、闸门精度（探测/决策双支路阈值）、自生长无边界（信用收敛+碎片化抑制+连接预算）、多模态时序错位（T_sync 对齐缓冲+迹对齐窗）、输出脱节（锚点输出连接+结构化动作+执行回环）。含全公式、参数表、稳态与死锁解除、性能部署估算、15 级验证方案。",
    "ledger": "LEDGER.md 条目 43；V3 §8/§9 #630",
    "main_chain_change": "无代码改动。交付文档 TENN_AGENT_FULLCHAIN_SPEC_V2.md（候选体目录）。",
    "artifact": "panda_roll/TENN_AGENT_FULLCHAIN_SPEC_V2.md",
    "evidence": {
        "anchor_design": "Concept 改为 anchor_id + pathways（条件通路）；同源归并 J≥0.4 且 τ_p≥0.3；active_concepts 按 anchor_id 去重，消除并列误连与混绑。",
        "object_permanence": "L2 划出 1/3 为恒常池（同类 LIF），h_g 充电/τ_h=40 衰减/h_exit=0.1 退出，容量 4 对象；输入消失后表征维持约 90 拍量级。",
        "novelty_bounded": "adapt_thr 0.35 自调 [0.20,0.60]；n_probe=6/n_succ=3；归并优先（未核对不得新建锚点）；在途会话 ≤2；100 拍新建 >8 触发抑制。",
        "long_chain": "目标栈深度 ≤3，L4 自锁 w_lock=0.7，τ_plan=60，每步重锚定，跑偏 6 拍判定。",
        "silent_leak": "S 态弱侧漏 leak_w=0.02（上限 0.05 防退化）；latent_link 预激活 latent_w=0.05、τ_latent=20，真实共现后转正式 bridge。",
        "dual_branch_gate": "conf_decide 0.55/margin_decide 0.25；conf_explore 0.30/margin_explore 0.10；高 conf 低 margin 只探测不决策。",
        "growth_bounds": "信用收敛 ε_conv=0.005 → protect 停止增权；每拍新增连接 ≤8、锚点 ≤1；连接预算 conn_cap 与入出度 ≤24。",
        "time_sync": "T_sync=4 对齐窗，t_inject=ceil(t_emit/4)*4；lag=4 与迹窗一致；迟到 >8 拍打 late 不参与绑定。",
        "output_grounding": "output_links 以 anchor_id 挂接，与概念连接同套迹-固化-信用规则；Action={verb,target_anchor,params,preconditions}，前置条件不足不发动作。"
    },
    "compliance_boundary": [
        "深层仅同类 LIF；恒常池、规划回环、静默侧漏全部挂在主链同类神经元上，无旁路独立模型。",
        "标签只在环境层与输出层（动作动词表由环境给出）；无反传/全局损失/优化器；同源归并只用脉冲后继事件共现。",
        "静默态不归零且参与弱信息互通；侧漏 w 上限 0.05 防退化为固定电路；囊泡量子不确定性与 p_floor 保底沿用。",
        "本地分级闸门终裁；远端意见仅兜底参考。"
    ],
    "open_blockers": [
        "【设计】参数尚未隔离验证，须按 §10 V1–V15 逐级验证后转正，不得当作已验结论。",
        "§9 性能数字为运算量估算非实测，须标定后方可对外引用。",
        "锚点判定依赖前端编码质量，编码丢事件会导致同源误判；恒常容量 4、目标深度 3、对齐延迟 ≤3 拍为明示取舍。"
    ]
}

with open(ARCH, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(arch, f, ensure_ascii=False, indent=2)

print('已追加 %s，键数=%d' % (key, len(arch)))
