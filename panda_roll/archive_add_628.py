# -*- coding: utf-8 -*-
"""归档追加：#628 弱侧竞争分离/八门阻断只读诊断。"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ARCH = os.path.join(ROOT, 'tenn_mvp', 'runs', 'boundary_archive.json')

with open(ARCH, 'r', encoding='utf-8-sig') as f:
    arch = json.load(f)

key = '#628_WEAKSIDE_GATE_DIAG'
arch[key] = {
    "date": "2026-12-11",
    "kind": "read_only_weakside_competition_diagnosis",
    "scope": "承接 pending 提问 gap=1 平衡门仍阻断、弱侧竞争分离不足。压实弱侧候选证据、八门增益、abstain 阻断路径，判定外围调度内可修点。",
    "ledger": "LEDGER.md 条目 41；V3 §8/§9 #628",
    "main_chain_change": "无主链改动（只读探针）。探针 probe_weakside_628.py。",
    "evidence": {
        "final_shot_candidates": "probe_weakside_628.py：末拍 queried_audio_tags=['low']。cid0 蓝圆 low audio_ev=0.786（known）；cid1 红方 high ev=0.0；cid2 三角 mid ev=0.0；cid3 remembered ev=0.729（age=4 新候选，身份 attrs 空）；cid4/5 uncertain ev=0.0。WTA winner=0、margin=1.0608、conf=0.653、decision=None。",
        "gate_gains": "八门增益：input 0.004、bind 0.0、mem_write 0.0、mem_read 0.0、goal 0.0、reason 1.0、explore 1.0、replay 0.516、output 0.0。output 闸断 g=0 是 abstain 真实拒答；reason/explore 1.0；bind/mem/goal 0.0 因末拍静默段绑定/记忆无信号。",
        "weakside_attribution": "末拍音频档位未混绑：查询 low 档，仅 cid0 有证据 0.786，三角 mid/红方 high 音频证据 0.0，强侧候选干净。弱侧三角 cid2 音频证据 0.0 未被激活，弱侧巩固 weak_replays=0、短窗=2。",
        "abstain_path": "question_active=True、question_since=493、last_conclusion=None，abstain 由 metacognition 第②条（问题在途且无结论超 30 拍）触发，与 #625 归因一致：负信用回滚后新周期落在 premise 段、未及新结论。"
    },
    "compliance_boundary": [
        "八门只缩放信号增益，不改写中心表征与突触；外围门控/共现计数不进深层同类 LIF 硬连接、不作标签直连判别通路。",
        "abstain 闸断是真实拒答动作，未放宽 confidence_floor=0.55；未引入逐样本标签/梯度回传/强制权重更新。",
        "弱侧分离不足根因在弱侧证据供给/核心簇纯度（既定红线禁区），外围调度无可合规根治切口，本轮不越界动核心簇。"
    ],
    "negative_findings": [
        "弱侧三角 cid2 音频证据 0.0：WEAK 650Hz 线索未累积到三角概念；弱侧巩固回路 weak_replays=0，定向巩固未触发。",
        "cid3 新候选 ev=0.729 却身份 attrs 空、age=4，属新生/混绑候选待观察；其证据来源未在本轮拆解。",
        "bind/mem_read/goal 门增益 0.0：末拍静默段无绑定/回忆/目标信号，非门控缺陷；推理门 reason=1.0 但结论未写出（#625 节奏卡点）。",
        "part_of 同框误连、s=0.000、novelty=0.000、xlarge 偏弱，仍为未决卡点。"
    ],
    "probes": ["probe_weakside_628.py"]
}

with open(ARCH, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(arch, f, ensure_ascii=False, indent=2)

print('已追加 %s，键数=%d' % (key, len(arch)))
