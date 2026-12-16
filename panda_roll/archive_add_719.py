# -*- coding: utf-8 -*-
"""归档 #719：词-对象时序对齐闸（规模语料下词通路退化的修复）。"""
import io
import json
import os

A = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 'tenn_mvp', 'runs', 'boundary_archive.json')

ENTRY = {
    "round": "#719",
    "focus": "规模语料下'看词说形状'退化（192 词 91%、320 词 55%）的根因定位与修复："
             "词-对象时序对齐闸（资格迹对齐的账本实现）。",
    "root_causes": [
        "词每 3 拍才给一次，概念形成周期 5 拍；`_signature_of` 的回看窗按 L1 发放拍取"
        "±lag 内的事件，词与视觉对象的绑定靠'近窗共现'而不是'同拍共现'，词会被绑到"
        "时间上相邻的另一个对象的概念上。",
        "身份数一大，相邻对象变多，错绑概率上升：192 词 91%、320 词 55%，而同期"
        "概念形成 94~97%、串扰 1~2% —— 退化的只有词的归属，不是对象身份。",
        "两条先试的改法都不对路：①扩 TXT 槽 20→32 + 词改两槽组合码（C(32,2)=496 码字）"
        "——192 词 88%，比不改（91%）更好不了，因为 sig['text'] 用词字符串直接作标签、"
        "根本不走 L0 槽；②词归属裁决（同词只留 raw 最高概念）——192 词 85%，更差，"
        "等于把'证据不足但正确'的那一份剔给了错概念。"
    ],
    "changes": [
        "concept.py `_signature_of`：新增第三个返回值 `anchor`（词标签 → 该词出现那一拍"
        "同场的视觉身份标签集合）。这是同拍共现的事实记录，不含统计相似度。",
        "concept.py form_concepts：新增词-对象时序对齐闸（`text_align`，默认开）。"
        "词出现那一拍的视觉标签里若不含本簇主导形状/主导颜色，本周期该词不进本簇签名。"
        "只动事件账本 raw/sig，不写权重、不动 LIF/STDP/闸门。",
        "文本归属裁决 `_arbitrate_text_ownership` 保留但默认关（实测有害，作对照开关）。",
        "model.py：ConceptFormation 参数来源从空 dict 改为 `_pp`（原来 cr_* 概念参数"
        "根本传不进概念层，写 core_overrides 会被静默丢弃），白名单补 cr_text_align/"
        "cr_text_arbitrate。",
        "probe_708_open_world.py：make_model 支持 TEXT_ALIGN 环境变量（诊断用）。"
    ],
    "validation": [
        "192 词（L1=512、banks=2、需求 192）开闸后：概念 186/唯一 186/重复 0/复现 96%/串 1%，"
        "词 186(97%)；关闸基线为 概念 186/复现 96%/串 1%/词 175(91%)。即词 +6pt，其他不动。",
        "320 词（L1=512、banks=3、需求 320）开闸后：概念 305/复现 302(94%)/串扰 8(2%) 与关闸相同，词仅从 176/320(55%) 升至 186/320(58%)；该规模未修复。",
        "回归：tests_offline 74/74 全绿；probe_708 A~E 全 PASS（默认开闸状态下）。"
    ],
    "negative_results": [
        "扩 TXT 槽 + 组合码改法（wide_txt）实测无效：192 词 概念 92%/串 3%/词 88%，"
        "全面劣于不改，已保留为开关（默认关）、不当主路径。",
        "词归属裁决实测有害（192 词 85% vs 91%），已改默认关。",
        "闸门的适用范围有边界：只处理'词与视觉同拍可对齐'的情形。若词晚于对象出现、"
        "或以纯文本形式独立给出（无视觉同拍证据），`anchor` 为空 → 该闸直接放行（不剔除），"
        "词仍按旧路径归属，错绑风险未消除。",
        "闸门依赖'本簇主导视觉身份'：视觉证据未确立的早期簇（sh_d/co_d 为 None）不触发剔除。"
    ],
    "residual_blockers": [
        "纯文本/延迟词（无同拍视觉）仍无对齐依据，需要文本自身的时间-对象指针（当前没有）。",
        "320 身份规模仍有 134 个词未命中（186/320=58%），时序对齐在该规模只是局部改善，未根治。"
    ],
    "main_chain_change": "否。改动在概念事件账本（sig/raw）的归属判据，不动任何突触权重、"
                         "不动 LIF/三态/生长规则/闸门裁决。",
    "next": "按 320 诊断的 NONE/WRONG/TIE 分档修词归属；纯文本路径另补对象指针。",
    "data": {
        "n192_off": {"concepts": 186, "hit": 96, "xtalk": 1, "word": 91},
        "n192_on": {"concepts": 186, "hit": 96, "xtalk": 1, "word": 97},
        "n320_off": {"concepts": 305, "hit": 94, "xtalk": 2, "word": 55},
        "n320_on": {"concepts": 305, "hit": 94, "xtalk": 2, "word": 58, "fixed": False},
    },
}

with io.open(A, encoding='utf-8') as f:
    arc = json.load(f)
arc['#719_TEXT_ALIGN'] = ENTRY
with io.open(A, 'w', encoding='utf-8') as f:
    json.dump(arc, f, ensure_ascii=False, indent=1)
print('归档 #719 写入，现', len(arc), '键')
