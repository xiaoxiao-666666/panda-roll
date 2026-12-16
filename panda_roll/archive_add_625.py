# -*- coding: utf-8 -*-
"""归档追加：#625 推理柱 premise 卡点只读诊断（结论写不出根因压实，不擅改深层状态机）。"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ARCH = os.path.join(ROOT, 'tenn_mvp', 'runs', 'boundary_archive.json')

with open(ARCH, 'r', encoding='utf-8-sig') as f:
    arch = json.load(f)

key = '#625_REASONING_PREMISE_DIAG'
arch[key] = {
    "date": "2026-12-11",
    "kind": "read_only_root_cause_diagnosis + layer_consistency_finding",
    "scope": "承接 #624 末拍 conclusion 未写出、abstain 残留。逐拍跟踪 model/reasoning 两层结论字段，压实是否为推理柱状态机卡死。",
    "ledger": "LEDGER.md 条目 39；V3 §8/§9 #625",
    "main_chain_change": "无主链改动（只读诊断）。定位到候选 reasoning_core 回滚分支（reasoning_core.py:155-159）在 credit=-1 时清 model.last_conclusion、question_active=True、eng.stage=idle、subgoal_attempts=0；但 reasoning.last_conclusion 未同步清，形成两层残留。",
    "evidence": {
        "chain_conclude_history": "probe_concl_sync_625.py：chain 尾部含 3 次 conclude（t=409 winner=0、t=426 winner=0、t=443 winner=2），推理柱状态机本身可正常推进出结论，并非卡死在 premise。",
        "rollback_trigger": "t=505（S11 复查段）credit=-1 触发回滚：stage=idle、model.last_conclusion=None；reasoning.last_conclusion 残留 t=443。末拍 t=507 stage=premise、stage_since=506（新周期刚进 1 拍），evidence A=0.786/B=0 已满足 verify 判据，但 premise→hypothesize 需 3 拍、hyp→verify 需 4 拍，新结论尚未产生。",
        "abstain_attribution": "末拍 abstain 直接原因：505 负信用回滚清掉已有结论，506-507 新推理周期落在 premise 起点段、未及新 conclude，model.last=None → 元认知第②条 question_active 且无结论超 30 拍 abstain。属回滚后推理重启节奏，非机制失效。"
    },
    "compliance_boundary": [
        "负信用回滚（撤销结论驱动、回假设阶段）属框架内合法动作：不产生逐样本标签、不走梯度回传、不预置判别规则；落权事件源唯一来自外部二元信用。",
        "未擅改基座推理柱状态机（idle/premise/hypothesize/verify/concluded）；深层同类 LIF 与中心动力学规则不变。",
        "回滚两层残留（reasoning.last_conclusion 未同步清）记录为已知实现瑕疵；在 _processed 守卫下旧结论不会被重放，对判别无直接增益，本轮不做整洁性硬改。"
    ],
    "negative_findings": [
        "根因仍在候选证据区分度/混绑（核心簇纯度，既定红线禁区）：S11 模型把三角（winner=2）当结论给出，环境判定复查蓝圆失败 → -1 回滚；混绑根治不在本轮权限内。",
        "回滚后推理周期重启节奏偏慢（premise 3 拍 + hyp 4 拍），课程阶段末尾负信用会打断进行中推理；节奏调优未在本轮定参。",
        "part_of 临时边 0、s=0.000、novelty 归零、弱侧竞争分离不足、xlarge 概念/part_of/fam_trace 偏弱，仍为未决卡点。"
    ],
    "probes": ["probe_abstain_src_624.py", "probe_concl_sync_625.py"]
}

with open(ARCH, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(arch, f, ensure_ascii=False, indent=2)

print('已追加 %s，键数=%d' % (key, len(arch)))
