# -*- coding: utf-8 -*-
"""归档追加：#620 音高逐拍刷新 + 迹账本引用对齐。只读既有 JSON，追加一键写回。"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ARCH = os.path.join(ROOT, 'tenn_mvp', 'runs', 'boundary_archive.json')

with open(ARCH, 'r', encoding='utf-8-sig') as f:
    arch = json.load(f)

key = '#620_PITCH_REFRESH_TRACE_LEDGER'
arch[key] = {
    "date": "2026-12-11",
    "kind": "frontend_pitch_refresh + plasticity_ledger_alignment",
    "scope": "#619 只读诊断压实两处错位：音频音高仅 onset 跳变拍重估，连续发声段切频残留上一档位，800/650 误标 low；迹持续度误挂基座 core.plasticity（无 concept_links），真实概念迹账本在 model.plasticity（FullPlasticity），fam_trace 恒 0。",
    "ledger": "LEDGER.md 条目 34；V3 §8/§9 #620",
    "main_chain_change": "前端音高逐拍刷新（发声拍 _estimate_pitch 重估 current_pitch）；迹账本 bind_plasticity 注入后优先读取 .concept_links，未注入回落 core.plasticity。只读编码/账本引用对齐，不写权重、不反灌结构。深层同类 LIF/STDP/资格迹/信用规则零改动；无旁路 MLP/统计头/反传/梯度/硬连注入。",
    "negative_findings": [
        "novelty 恒 0 未解：open_perception unknown 仍只遍历视觉事件，音频新模态不计新奇；前端 unknown 供给缺口另案。",
        "置信仍 <0.55、abstain 仍触发：迹偏薄、长尾证据弱，延迟二元信用天然慢，非一轮课程可顶满。",
        "part_of 临时边转正/s 爬坡、probe 收口 0、音频档位混绑（同概念三档共存）未突破。"
    ],
    "probe_evidence": {
        "offline": "tests_offline 56/56 PASS（新增 test_pitch_switch_refresh：800 段 high、650 段 mid 不残留 low；迹账本注入路径 >0 断言）。",
        "shape": "verify_shape_607 PASS 9/9。",
        "main_regression": "main.py 340 步七病变全差异无回退（保护 0.0006 vs 0.0034、重放 17 vs 10、输出门 16 vs 2、输入移除有差异、模板 0 vs 2、命名通路有/无）。",
        "curriculum": "small 概念4 命名3 part_of6 弱侧2 置信0.294 fam_trace0.104 保留；large 概念4 命名2 part_of4 弱侧3 置信0.337 保留；xlarge 概念4 命名2 part_of3 弱侧2 置信0.337 保留。verify 两侧证据由全 0 升到 A≈0.78/B≈0.30~0.62。",
        "components": {
            "pitch_refresh": "perception.py _estimate_pitch 抽过零估频；发声拍落在 onset 窗口内逐拍刷新 current_pitch；onset 标签仍仅静默跳变首拍。",
            "trace_ledger": "concept.py bind_plasticity 注入 FullPlasticity；_trace_persistence 优先注入账本 .concept_links，回落 core.plasticity（离线替身口径）；model.py 装配后注入。"
        }
    }
}

with open(ARCH, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(arch, f, ensure_ascii=False, indent=2)

print('已追加 %s，键数=%d' % (key, len(arch)))
