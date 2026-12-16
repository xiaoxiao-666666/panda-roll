# -*- coding: utf-8 -*-
"""归档追加：#622 音频档位混绑只读诊断与边界压实（闸门 abstain，不强落切口）。"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ARCH = os.path.join(ROOT, 'tenn_mvp', 'runs', 'boundary_archive.json')

with open(ARCH, 'r', encoding='utf-8-sig') as f:
    arch = json.load(f)

key = '#622_AUDIO_BAND_MIX_DIAG'
arch[key] = {
    "date": "2026-12-11",
    "kind": "readonly_diagnosis + root_cause_layering + gate_abstain",
    "scope": "#621 后压实音频档位混绑卡点。两段只读探针：课程流混绑量化 + 分段隔离对照。闸门复裁 abstain=true（winner=null，margin 0.0985<0.25，排序 D>A>C>B），证据不足以支撑强切口，本轮不做表面隔离。",
    "ledger": "LEDGER.md 条目 36；V3 §8/§9 #622",
    "main_chain_change": "本轮未改任何中心/概念/前端代码；两个探针仅只读取证留档。",
    "evidence": {
        "course_mix_probe": "probe_audio_band_mix_622.py：课程流 cid0(蓝圆) low56.11/high56.11 high占比0.433；cid1(红方) low23.66/high33.67 high0.587；cid25(三角) mid42.66/high7.96 较净；cid87 low15.54/high38.00 high0.710。",
        "segment_isolate_probe": "probe_band_isolate_622.py：纯 LOW 段 cid0 raw low46.77/mid0/high0（前端音档标签正确，无前端误标）；纯 HIGH 段新簇 cid1 raw 全 0；纯 WEAK 段新簇 cid12 raw 全 0（新簇音频证据累积时序偏薄）。"
    },
    "root_cause_layering": [
        "① 前端音档标签正确：分段纯 LOW 段不挂 high/mid，#620 音高逐拍刷新后无残留误标，混绑非前端编码问题。",
        "② 混绑归集在概念签名共现窗口：_signature_of 成员近窗 ±lag 内事件按时间窗全局归集，交替段邻簇事件被记进本簇，导致蓝圆挂 high、红方挂 low。",
        "③ 新簇音频证据累积偏薄：分段对照新簇 raw 全 0，证据供给时序不足，延迟二元信用天然慢。",
        "④ 根因核心是 L1 集群共发放重合度达阈后跨对象并簇（representation 同步/募集规则），属深层结构，红线禁区本轮不碰。"
    ],
    "negative_findings": [
        "概念层可做的窗口收紧/档位隔离空间有限，分段探针提示证据已偏薄，硬收紧可能进一步压供给；闸门 abstain 未授权落该切口。",
        "置信仍 <0.55、abstain 仍触发：候选证据拉不开，margin≈0.168<0.25。",
        "part_of 临时边转正/s 爬坡、probe 收口 0、音频档位混绑未解，与本诊断分属不同问题。"
    ],
    "probes": ["probe_audio_band_mix_622.py", "probe_band_isolate_622.py"]
}

with open(ARCH, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(arch, f, ensure_ascii=False, indent=2)

print('已追加 %s，键数=%d' % (key, len(arch)))
