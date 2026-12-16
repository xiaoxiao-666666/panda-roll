# -*- coding: utf-8 -*-
"""归档追加：#632 判别闭环根因修复——S11 段长不足 + weak_ask 文本判定失效。"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ARCH = os.path.join(ROOT, 'tenn_mvp', 'runs', 'boundary_archive.json')

with open(ARCH, 'r', encoding='utf-8-sig') as f:
    arch = json.load(f)

key = '#632_DISCRIMINATION_LOOP_FIX'
arch[key] = {
    "date": "2026-12-11",
    "kind": "root_cause_diagnosis_and_curriculum_fix",
    "scope": "攻克 #619-#628 遗留的判别闭环老卡点（S11 弃权 + 旧任务保留退化）。逐拍根因定位：S11 蓝圆复查段 winner 长期残留 S10 的三角结论（last_conclusion concl_t=443），末拍负信用回滚转弃权。证据层 verify ev_a=0.787（蓝圆证据充足）但推理柱卡 idle/premise 无法 conclude——S11 段仅 16 拍，而推理柱从静默恢复+完整判别周期需约 22 拍，来不及结论。延长验证证实旧任务表征完好（继续喂蓝圆 t=514 conclude 蓝圆）。",
    "ledger": "LEDGER.md 条目 45；V3 §8/§9 #632",
    "main_chain_change": "train_curriculum.py 两处评测修正：①S11 复查段 16→24 拍（≥一次完整推理周期）；②_credit_weak_ask 误指判定由形状文本 'triangle' 改为颜色身份 color_3（绿）。冻结闭环/核心动力学/新机制件零改动。",
    "artifact": "panda_roll/train_curriculum.py, probe_632_s11_diag.py, probe_632_concl_residue.py, probe_632_ab.py, probe_632_premise.py, probe_632_extend.py, probe_632_verify.py, probe_632_large.py",
    "evidence": {
        "ab_control": "new_mechanisms True/False 的 S11 逐拍完全一致——S11 失效非 #631 新机制件引入，是既有评测段长不足；新件在此场景零副作用。",
        "root_cause": "S11 段 16 拍 < 推理柱判别周期 ~22 拍（premise3+hypothesize4+静默恢复启动延迟），推理柱 t=503 才进 premise，段末仍在 premise，last_conclusion 残留 S10 三角结论。",
        "extend_proof": "标准课程末继续喂蓝圆，t=513 verify、t=514 concluded winner=0(circle,color_1)——旧任务表征完好，给足时间即可正确结论。",
        "weak_ask_bug": "课程 _make_frame 的 'triangle' 用曼哈顿距离 abs(x-cx)+abs(y-cy)<=size 渲染，画的是菱形非三角形，前端实测 vision_shape=quad；原 weak_ask 硬编码 'triangle' 文本判定永不命中，弱侧误指逃过负信用。改为颜色 color_3 判定后误指被识别并负信用纠正。",
        "small_result": "S9=蓝圆、S10=weak_ask_abstained(弱侧正确拒答)、S11=蓝圆、retained=True、conf=0.667、abstain=False、named=3。",
        "large_result": "与 small 一致：S9=蓝圆、S10=拒答、S11=蓝圆、retained=True、conf=0.667、abstain=False、named=3、part_of=3。",
        "regression": "离线 PASS 64/64；形状验证 M4 PASS，基线未破。"
    },
    "compliance_boundary": [
        "仅修正课程评测段长与弱侧信用判定逻辑，未改冻结闭环推理柱/核心学习规则/新机制件。",
        "弱侧负信用仍走既有延迟信用回滚通路（清结论、重开提问），不硬写权重、不注入知识、不用统计判别头。",
        "未通过反传/梯度/逐样本标签/统计聚类制造效果；旧任务保留与弱侧拒答均为脉冲推理柱真实判别结果。"
    ],
    "open_blockers": [
        "课程 'triangle' 帧渲染为菱形是真 bug（verify_shape 已用 wedge 表真三角，课程 _make_frame 未同步）；本轮用颜色判定绕过文本失配，渲染修正牵连 FRAME_TRIO 顶点出界/重训/verify_shape 同步，留待后续处理。",
        "推理柱从静默恢复到结论需 ~22 拍，判别延迟偏长；商用实时场景需评估该延迟或优化启动速度（未在本轮改动）。",
        "修复在 small/large 单轮验证稳健，多种子/多轮长期稳定性与 xlarge 规模未覆盖。"
    ]
}

with open(ARCH, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(arch, f, ensure_ascii=False, indent=2)

print('已追加 %s，键数=%d' % (key, len(arch)))
