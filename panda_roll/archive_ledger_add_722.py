# -*- coding: utf-8 -*-
"""归档与台账 #722：320 词退化的真根因（长期名衰减）与端到端复测。

必须在 outputs/scale_ltm_320.log 出现最终 [结果] 后执行；脚本直接读取实测值，
不接受手工填一个“预期通过”的数字。
"""
import io
import json
import os
import re

BASE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(BASE, 'outputs', 'scale_ltm_320.log')
DIAG = os.path.join(BASE, 'outputs', 'diag_word_320_b3_a1.json')
text = io.open(LOG, encoding='utf-8').read()
line = next((x for x in text.splitlines() if x.startswith('[结果]')), None)
if not line:
    raise RuntimeError('320 最终复测尚未完成，拒绝归档占位结果')
pat = (r'概念=(\d+) 唯一=(\d+) 重复=(\d+) 簇=(\d+) \| '
       r'复现命中=(\d+)\((\d+)%\) 串=(\d+)\((\d+)%\) '
       r'词=(\d+)\((\d+)%\).*总 ([\d.]+)s')
m = re.search(pat, line)
if not m:
    raise RuntimeError('无法解析最终结果行：' + line)
formed, unique, dup, clusters, hit, hit_pct, xtalk, xtalk_pct, word, word_pct, secs = m.groups()
formed, unique, dup, clusters, hit, xtalk, word = map(
    int, (formed, unique, dup, clusters, hit, xtalk, word))
hit_pct, xtalk_pct, word_pct, secs = int(hit_pct), int(xtalk_pct), int(word_pct), float(secs)
with io.open(DIAG, encoding='utf-8') as f:
    diag = json.load(f)
buckets = diag['buckets']
fixed = (word == formed and hit >= 302 and xtalk <= 8)

A = os.path.join(os.path.dirname(BASE), 'tenn_mvp', 'runs', 'boundary_archive.json')
ENTRY = {
    'round': '#722',
    'focus': '320 身份规模词命中退化的分档诊断与长期名巩固；区分词错绑、未形成概念和长期遗忘。',
    'root_cause': {
        'diagnostic': buckets,
        'wrong_binding_count': buckets.get('WRONG', 0),
        'immediate_right': buckets.get('RIGHT', 0),
        'subthreshold_none': buckets.get('TIE', 0),
        'missing_word_none': buckets.get('NONE', 0),
        'formed_concepts_baseline': 305,
        'interpretation': 'WRONG=0；305 个仍带词的概念各只有一个候选。NONE=15 恰好等于 320-305 个未形成身份；TIE=27 全是旧词 sig 低于 0.05 后返回 None。前64词有26个低证据，后64仅1个，且最终评测前还有960拍视觉复现，证明主瓶颈是长期名随课程衰减，不是大规模错绑。',
    },
    'changes': [
        '同拍视觉对齐的新词可进入异名纠正通道；未对齐异名仍被保护规则拒绝。',
        '文本主导名与文本召回优先读原始同拍共现 raw，避免归一化旧签名压住后来的正确证据。',
        '名字达到 raw_new_min 后写入长期 attrs/text_consolidated；短期 sig/raw 可衰减，长期名不随之擦除。',
        '同源概念回并/唯一身份合并时按巩固强度继承长期名，防止删除被并概念时丢名。',
        '所有改动位于概念事件账本与只读召回，不改 LIF、突触、信用、核心生长或本地闸门。',
    ],
    'validation': {
        'baseline_full_course': {'concepts': 305, 'reproduction_hit': 302,
                                 'xtalk': 8, 'word_hit': 186, 'word_percent': 58},
        'new_full_course': {'concepts': formed, 'unique': unique, 'duplicates': dup,
                            'clusters': clusters, 'reproduction_hit': hit,
                            'reproduction_percent': hit_pct, 'xtalk': xtalk,
                            'xtalk_percent': xtalk_pct, 'word_hit': word,
                            'word_percent': word_pct, 'seconds': secs},
        'word_equals_formed_concepts': word == formed,
        'regression': 'tests_offline 81/81；probe_708 A~E 全 PASS。',
        'status': 'PASS' if fixed else 'PARTIAL',
        'logs': ['outputs/diag_word_320_indexed.log', 'outputs/diag_word_320_b3_a1.json',
                 'outputs/scale_ltm_320.log'],
        'snapshot': 'outputs/scale_512_320_b3_final.pkl',
    },
    'residual_boundaries': [
        '15 个未形成身份仍是概念容量/形成问题，不能用长期名机制冒充已解决。',
        '纯文本或延迟词没有同拍视觉锚时，异名纠正通道不触发；长期名保持不等于开放域语义理解。',
        '长期名也可能巩固早期错误，因此改名仍要求新的同拍对齐证据达到 raw_new_min，未对齐证据不得翻名。',
        '320 点通过也不能外推到 512/上千身份；更大规模仍需独立实测。',
    ],
}
if not fixed:
    ENTRY['residual_boundaries'].insert(0, '本次最终指标未满足 word==formed 且复现/串扰不退化，故只记 PARTIAL，不宣称完全修复。')
with io.open(A, encoding='utf-8') as f:
    arc = json.load(f)
arc['#722_TEXT_LTM'] = ENTRY
with io.open(A, 'w', encoding='utf-8') as f:
    json.dump(arc, f, ensure_ascii=False, indent=1)

P = os.path.join(BASE, 'LEDGER.md')
TXT = f'''

## 条目 80 —— #722 320 词退化定锤：不是错绑，是长期名衰减

320 基线逐词诊断：RIGHT={buckets.get('RIGHT', 0)}、TIE={buckets.get('TIE', 0)}、
NONE={buckets.get('NONE', 0)}、**WRONG={buckets.get('WRONG', 0)}**。TIE 全是旧词 sig 低于
0.05 后弃权；NONE=15 正好是没立起来的 15 个身份。前 64 个词有 26 个低证据，后 64 个只有
1 个；最终词评测前还插了 960 拍视觉复现，所以旧词继续衰减。此前“主要是词挂错对象”的推断
被这份数据推翻，真正的主瓶颈是**名字没有长期巩固读出**。

修复链：同拍对齐词允许纠正早期错名；文本主导名与召回读原始共现 raw；达到 raw_new_min
的名字写入长期 attrs/text_consolidated；短期证据归零后仍可按长期名召回；概念归并时继承
长期名。未对齐异名仍挡住，没有用降低全局阈值或统计匹配凑分。

最终 320 全课程＋960 拍复现：概念 {formed}、唯一 {unique}、重复 {dup}、复现 {hit}/320
（{hit_pct}%）、串 {xtalk}（{xtalk_pct}%）、**词 {word}/320（{word_pct}%）**；基线为概念 305、
复现 302、串 8、词 186（58%）。判定：**{'PASS' if fixed else 'PARTIAL'}**。单元回归 81/81，
开放世界 A～E 全绿。日志 outputs/scale_ltm_320.log，归档键 #722_TEXT_LTM。

边界：未形成的身份不会因名字机制自动出现；纯文本/延迟词没有视觉同拍锚时不能走纠正通道；
本点结果不外推到更大规模。
'''
with io.open(P, 'a', encoding='utf-8') as f:
    f.write(TXT)
print('归档 #722', ENTRY['validation']['status'], '，现', len(arc), '键；LEDGER',
      len(io.open(P, encoding='utf-8').readlines()), '行')
