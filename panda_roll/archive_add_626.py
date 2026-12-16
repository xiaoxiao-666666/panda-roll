# -*- coding: utf-8 -*-
"""归档追加：#626 多轮课程复现爬坡观察 + #627 part_of 误连口径只读判定。"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ARCH = os.path.join(ROOT, 'tenn_mvp', 'runs', 'boundary_archive.json')

with open(ARCH, 'r', encoding='utf-8-sig') as f:
    arch = json.load(f)

key = '#626_MULTIRUN_PARTOF_DIAG'
arch[key] = {
    "date": "2026-12-11",
    "kind": "multirun_observe + part_of_provenance_readonly_diagnosis",
    "scope": "#624 静默窗激活重放后 segments 已有基数。合规多轮课程复现（延迟信用+共现压实，不违规提速），采集各轮末拍 part_of 正式/临时边、s、fam_trace、概念、置信，看爬坡趋势；压实 part_of 误连口径与临时边路径。",
    "ledger": "LEDGER.md 条目 40；V3 §8/§9 #626",
    "main_chain_change": "无主链改动（只读探针 + 课程复现观察）。探针 probe_multirun_626.py（多轮爬坡表）、probe_partof_626.py（part_of 链路/combo_evidence/combos 标签）。",
    "evidence": {
        "multirun_large_3round": "probe_multirun_626.py：轮1 概念3 part_of3 prov0 s0.000 fam_trace0.0031 片段1 置信0.653 margin1.061；轮2 概念3 part_of3 prov0 s0.000 fam_trace0.0196 片段1 置信0.622 margin0.951；轮3 概念4 part_of4 prov0 s0.000 fam_trace0.4380 片段2 置信0.429 margin0.424。弱侧重放 0→1→3；novel=0.000；ic=-0.365。",
        "trace_climb_direction": "fam_trace 随轮次 0.0031→0.0196→0.4380 明显加厚，符合共现压实方向：重复共现让资格迹累积。迹改善通路归属，不直接拉候选证据差距。",
        "partof_provenance": "probe_partof_626.py：combo_evidence 0|2=12.0、1|2=12.0（远超 ev≥1.0 直转阈值）；part_of 正式边 0↔2、2↔1（蓝圆↔三角、红方↔三角）；prov=0、过期=0；末拍 combos 标签=0（末拍静默/单对象）。三概念 cid0 蓝圆 low、cid1 红方 high、cid2 三角 mid。",
        "prov_zero_attribution": "临时边通道在位（#606 M5 落地，历史 t=90 prov2→t=91 formal3 先临时后转正）。当前 prov=0 非机制失效：combo_evidence 每拍 +0.5，2 拍即达 ev≥1.0 直转，临时边存活 1 拍即转正被 pop，末拍快照自然无临时边。",
        "mislink_root_cause": "part_of 把同框空间邻近并列对象（FRAME_TRIO 三对象同框）误当部件-整体所属。边纯度受概念簇纯度拖累（既定红线禁区）：同框对象被绑到相近概念，组合边误连。part_of 边仅作外围账本记录，未直接喂入判别通路/核心权重，不反灌核心判别。"
    },
    "compliance_boundary": [
        "多轮复现属框架内延迟信用+共现压实：靠重复共现慢慢压实，未引入逐样本误差/梯度回传/强制权重更新；未硬写连接、未注入知识、未预置判别规则。",
        "part_of 属外围概念关系账本，其边不进深层同类 LIF 硬连接、不作标签直连判别通路；统计/共现计数只在外围调度层。",
        "未越界动核心簇纯度（既有禁区）；收紧 part_of 转正口径收益有限且可能触碰禁区判断，本轮不做整洁性硬改，留为观察项。"
    ],
    "negative_findings": [
        "置信多轮反降 0.653→0.622→0.429、margin 收窄 1.061→0.424：多轮堆现有素材未拉判别力（印证既有死路），概念 3→4 反而出现新候选混绑；根治在簇纯度（禁区）。",
        "s=0.000 恒定：seg_n=1（<seg_n0=4），s_raw=(seg_n-4)/10<0 压到 0；片段归档慢，s 需片段数达门槛才爬坡。长素材回归原阈未在本课程验证。",
        "novelty=0.000：熟悉课程下视觉/音频签名全部已知，unknown 标签不产出，新奇供给饱和。",
        "part_of 同框并列误连、临时边直转跳过复核压实；xlarge 概念/part_of/fam_trace 偏弱，仍为未决卡点。"
    ],
    "probes": ["probe_multirun_626.py", "probe_partof_626.py"]
}

with open(ARCH, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(arch, f, ensure_ascii=False, indent=2)

print('已追加 %s，键数=%d' % (key, len(arch)))
