# -*- coding: utf-8 -*-
"""归档追加：#621 音频 unknown 供给纳入 novel 判定。只读既有 JSON，追加一键写回。"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ARCH = os.path.join(ROOT, 'tenn_mvp', 'runs', 'boundary_archive.json')

with open(ARCH, 'r', encoding='utf-8-sig') as f:
    arch = json.load(f)

key = '#621_AUDIO_UNKNOWN_NOVEL_SUPPLY'
arch[key] = {
    "date": "2026-12-11",
    "kind": "frontend_audio_unknown_channel + ic_novel_modality_coverage",
    "scope": "#620 残留缺口：open_perception unknown 只遍历视觉 region_evs，音频事件不进未知判定，前端新奇供给缺口；ic novel 分量恒 0，弱侧平衡门缺正性供给。闸门定锤 A（排序 A>B>C>D，abstain=false）。",
    "ledger": "LEDGER.md 条目 35；V3 §8/§9 #621",
    "main_chain_change": "open_perception 遍历 audio 事件，抽 pitch 档构造 audio|{pitch} 签名，按观测次数累计 sig_counts，达 known_min 注册 known_sigs，未达阈打 unknown(audio)；前端集合判定，不读标签、不用统计嵌入距离、不写权重、不直连判别通路。internal_credit novel 遍历所有 modality unknown，无需改 ic 即覆盖音频；ic 仍只作外围调度增益。深层同类 LIF/STDP/资格迹/信用规则零改动；无旁路 MLP/统计头/反传/梯度/硬连注入。",
    "negative_findings": [
        "课程三档在当前素材内反复出现，熟悉后终值 novel=0 属正常行为；切口补齐的是新模态/新音档出现时前端能产生 unknown 这条链路，不在课程内硬造未知标签。",
        "置信仍 <0.55、abstain 仍触发：迹偏薄、长尾证据弱，延迟二元信用天然慢，非本轮可顶满。",
        "part_of 临时边转正/s 爬坡、probe 收口 0、音频档位混绑（同概念三档共存）未突破。"
    ],
    "probe_evidence": {
        "offline": "tests_offline 60/60 PASS（新增 test_audio_unknown_supply：新音档首拍打音频 unknown、达阈转已知后无音频 unknown、audio|low 入已知签名、新档 mid 再打 unknown）。",
        "shape": "verify_shape_607 PASS 9/9。",
        "main_regression": "main.py 340 步七病变全差异无回退（保护 0.0006 vs 0.0033、重放 17 vs 10、输出门 16 vs 2、输入移除有差异、模板 0 vs 2、命名通路有/无）。",
        "curriculum": "small 概念4 命名3 part_of6 弱侧1 短窗10 置信0.294 保留；large 概念4 命名2 part_of4 弱侧3 短窗10 置信0.337 保留；xlarge 概念4 命名2 part_of3 弱侧2 短窗10 置信0.337 保留。",
        "probe": "probe_audio_novel_621.py 取证：音频签名计数 low48/high31/mid25 三档均转已知；ic novel 首拍 0.55（新音档段供给），达阈后归零，末拍音频 unknown 空。",
        "components": {
            "audio_unknown": "open_perception.py 音频签名未知判定块：抽 low/mid/high，audio|{pitch} 键，sig_counts 累计达 known_min 注册 known_sigs，未达阈追加 unknown(audio) 标签。",
            "novel_coverage": "internal_credit._components novel 遍历 open_tags 全部 kind=unknown（不限 modality）；音频 unknown 自动进入新奇供给，不写权重、不作标签直连判别通路。"
        }
    }
}

with open(ARCH, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(arch, f, ensure_ascii=False, indent=2)

print('已追加 %s，键数=%d' % (key, len(arch)))
