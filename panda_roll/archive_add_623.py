# -*- coding: utf-8 -*-
"""归档追加：#623 推理侧外围 WTA 校准拉置信过 0.5（延迟二元信用+共现压实框架内）。"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ARCH = os.path.join(ROOT, 'tenn_mvp', 'runs', 'boundary_archive.json')

with open(ARCH, 'r', encoding='utf-8-sig') as f:
    arch = json.load(f)

key = '#623_REASONING_WTA_CALIB'
arch[key] = {
    "date": "2026-12-11",
    "kind": "peripheral_calibration + params_passthrough + offline_assertion",
    "scope": "用户要求置信 >0.5。先压实外围校准边界：纯调 WTA 背景抑制/温度，离线复算 conf 最高 0.384、margin 0.219；真实闭环对照后定位 large/xlarge 高 margin 候选被温度 2.0 压平，small 混绑。在延迟二元信用+共现压实框架内打通 ReasoningCore 参数透传并固化校准默认值。",
    "ledger": "LEDGER.md 条目 37；V3 §8/§9 #623",
    "main_chain_change": "model.py 装配时把 core_overrides 透传给 ReasoningCore（此前硬编码 {}）；reasoning_core.py 默认 temperature 2.0→0.8、bg_inhibition 0.15→0.35。仅推理侧外围读数校准，不写权重、不直连判别通路、无反传/梯度/逐样本标签/硬连注入/预置规则。",
    "evidence": {
        "offline_boundary_probe": "probe_conf_calib_623.py：扫 bg_inh∈{0.15,0.25,0.35,0.5}×temp∈{2.0,1.2,0.8}，conf 最高 0.384、margin 最高 0.219，纯外围校准救不了候选证据混绑。",
        "closed_loop_isolate_probe": "probe_rc_calib_623.py：三规模真实闭环对照。基线 t2.0/b0.15：small 0.294/0.168、large 0.337/0.635、xlarge 0.337/0.841。固化 t0.8/b0.35：small 0.372/0.197（仍 abstain，混绑）、large 0.530/0.746（conf 过 0.5）、xlarge 0.534/0.987（conf 过 0.5）。",
        "offline_assertion": "tests_offline.py test_rc_wta_calib_623：高 margin 证据 {0:0.8,1:0.1} 校准后 conf 0.765>0.5、margin 0.945>0.25；对照旧参数 t2.0/b0.15 conf 0.599 被压平，校准方向为还原已有差距而非虚抬。离线 64/64 PASS，形状 M4 PASS。"
    },
    "compliance_boundary": [
        "校准只作用于推理侧 WTA 温度/背景抑制读数，不改突触权重、不生成逐样本标签、不走梯度回传。",
        "内生信用/外围调度增益不反灌核心判别硬连接；统计仅在前端编码/输出执行/只读账本层。",
        "未放宽 abstain 闸门 conf_floor=0.55：large/xlarge conf 0.530/0.534 仍 <0.55 故 abstain=True，未为取消拒答而放低闸门。"
    ],
    "negative_findings": [
        "small 混绑根因在 L1 核心簇纯度（representation 同步/募集，深层红线禁区），外围校准 conf 仅 0.372，过不了 0.5；概念层窗口收紧/档位隔离空间有限，硬收紧会再压证据供给。",
        "迹偏薄（large fam_trace≈0.0083）未在本轮加厚；迹改善的是通路归属，不直接拉候选证据差距。",
        "part_of 临时边转正/s 爬坡、novelty 新奇供给缺口、弱侧竞争分离不足，仍属未决卡点，与本切口分属不同问题。"
    ],
    "probes": ["probe_conf_calib_623.py", "probe_rc_calib_623.py"]
}

with open(ARCH, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(arch, f, ensure_ascii=False, indent=2)

print('已追加 %s，键数=%d' % (key, len(arch)))
