# -*- coding: utf-8 -*-
"""归档追加：#624 课程静默巩固窗激活核心重放归档（延迟信用+共现压实框架内）。"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ARCH = os.path.join(ROOT, 'tenn_mvp', 'runs', 'boundary_archive.json')

with open(ARCH, 'r', encoding='utf-8-sig') as f:
    arch = json.load(f)

key = '#624_SILENCE_REPLAY_WINDOW'
arch[key] = {
    "date": "2026-12-11",
    "kind": "training_schedule_fix + replay_archive_activation + isolation_probe",
    "scope": "商用闭环卡点盘点：三规模核心重放片段全 0，s 爬坡卡住、临时边 0。只读诊断压实触发卡点——energy/cooldown 满足，唯 silence<min_silence（课程连续喂输入，静默 0/1 步 < 28），核心重放一次未触发。合规切口：课程阶段间插入静默巩固窗，让核心三条件满足、片段归档；不喂输入/不给信用/不写权重。",
    "ledger": "LEDGER.md 条目 38；V3 §8/§9 #624",
    "main_chain_change": "train_curriculum.py：__init__ 读 course_silence_steps（默认 28）；新增 _silence_window() 无输入步；run_round 阶段间（最后阶段除外）插入静默窗。未改中心 LIF/STDP/资格迹/信用规则；静默步不喂素材、不给二元信用，核心巩固仍走既有门控/迹通路。",
    "evidence": {
        "trigger_diagnosis": "probe_replay_trigger_624.py：三规模 energy_recent 29.8–175.5（远超阈 5.0）、cooldown_ok=True；silence 0/1 < min_silence 28，trigger=False，segments=0。卡点唯一在静默门槛。",
        "silence_isolation": "probe_silence_replay_624.py：入门段后插 30 步静默，三规模 trigger=True、seg 0→1、replay_count=1、replay_active=True。验证静默窗可激活核心重放归档。",
        "closed_loop_after": "probe_status_624.py：加静默窗后三规模片段 0→1。末拍置信 small 0.653 / large 0.653 / xlarge 0.500；large 末拍 cid0 low 证据 36.68 干净、次候选 audio_ev 0，混绑减轻，margin 1.061。离线 64/64、形状 M4 PASS。"
    },
    "compliance_boundary": [
        "静默窗属训练调度：无输入步不产生逐样本标签、不走梯度回传、不预置判别规则；核心巩固由既有静默+能量+冷却三条件触发，落权事件源唯一来自外部二元信用。",
        "内生信用/外围调度增益不反灌核心判别硬连接；统计仅在前端编码/输出执行/只读账本层。",
        "未放宽 abstain 闸门：本轮不处理结论写出，abstain 残留如实记为独立卡点。"
    ],
    "negative_findings": [
        "基座推理柱 stage 卡在 premise（probe_abstain_src_624：evidence A=0.786/B=0 已满足 verify 判据，但 stage=premise、last_conclusion=None、question_since=493），conclusion 未写出、abstain 残留。此为既有卡点，非静默窗引入；属深层推理柱状态机，本轮不擅改。",
        "xlarge 末拍概念 2、part_of 0、fam_trace 0.0，偏弱；静默步数与有效学习节奏需进一步调优，未在本轮定参。",
        "part_of 临时边仍 0、s=0.000（segments 归档后 s 才具备爬坡基数）；novelty 熟悉课程下归零；弱侧竞争分离不足，仍属未决卡点。"
    ],
    "probes": ["probe_status_624.py", "probe_replay_trigger_624.py",
               "probe_silence_replay_624.py", "probe_abstain_src_624.py"]
}

with open(ARCH, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(arch, f, ensure_ascii=False, indent=2)

print('已追加 %s，键数=%d' % (key, len(arch)))
