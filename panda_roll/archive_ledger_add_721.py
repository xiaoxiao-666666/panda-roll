# -*- coding: utf-8 -*-
"""归档与台账 #721：簇候选索引、活跃募集与概念归属缓存的等价优化。"""
import io
import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(os.path.dirname(BASE), 'tenn_mvp', 'runs', 'boundary_archive.json')
ENTRY = {
    'round': '#721',
    'focus': '规模簇追踪与概念归属的纯工程优化：减少无效候选与重复计算，不改事件判定。',
    'changes': [
        'representation.py：成员→所属簇倒排索引，只检查与新簇确有共同成员的旧簇；cid 升序保持并列裁决一致，遗忘时同步移除索引。',
        'representation.py：募集候选从整层 L1 空扫改为 sorted(counts) 的真实近窗活跃候选；原候选顺序与跳过逻辑等价。',
        'concept.py：单次 _assign_concept 内复用身份/主导音高标签，best/consistent/target/audio 不再重复计算。',
        'concept.py：后继集缓存命中直接返回只读 frozenset；调用方只做交集/长度读取，不再每次复制。',
    ],
    'equivalence': {
        'unit': '索引与活跃募集分别做 240 拍逐拍 labeled/members/last_seen/birth 对照，均 PASS。',
        'regression': 'tests_offline 81/81；probe_708 A~E 全 PASS。',
        'real_course': '128 身份旧/新最终概念身份、突触数、簇数完全一致。',
    },
    'performance_128': {
        'old': {'seconds': 261.1, 'ms_per_tick': 204.0, 'concepts': 123,
                'clusters': 194, 'label_candidate_checks': 40871},
        'new': {'seconds': 250.5, 'ms_per_tick': 195.7, 'concepts': 123,
                'clusters': 194, 'label_candidate_checks': 3350},
        'speedup': 1.04, 'candidate_check_percent': 8.2,
        'log': 'panda_roll/outputs/idx_perf_128.log',
    },
    'negative_boundary': [
        '候选计算降到 8.2% 只换来 1.04x 端到端加速；不能把局部计数下降包装成规模瓶颈消失。',
        'profile 显示核心 forward、eligibility_trace_step、silent_leak 与概念归属仍占主要耗时；当前仍非实时，也未据此宣称 GPU/更大规模已验证。',
        '优化只改候选枚举与缓存，不解决身份容量本身；L0 可区分编码槽仍是已实测的主要容量维度。',
    ],
    'red_line': '未改 LIF、三态、突触生长/修剪公式、信用或闸门；只做等价候选索引和只读缓存。',
}
with io.open(A, encoding='utf-8') as f:
    arc = json.load(f)
arc['#721_CLUSTER_INDEX'] = ENTRY
with io.open(A, 'w', encoding='utf-8') as f:
    json.dump(arc, f, ensure_ascii=False, indent=1)

P = os.path.join(BASE, 'LEDGER.md')
TXT = '''

## 条目 79 —— #721 簇候选索引：局部少算 91.8%，端到端只快 4%

`form_object_cluster` 原来每形成新簇都扫描全部旧簇；募集也先扫整层 L1 再把未发放者跳过。
本轮改为成员→簇倒排候选、只扫近窗活跃募集候选，并在单次概念归属内复用标签与只读后继集。
这些改动不改合并阈、并列顺序、LIF、突触或信用。

两项机制分别做 240 拍逐拍等价对照，labeled 与簇成员/时间字段完全一致；128 身份真实课程
旧/新最终概念身份、突触、簇也一致。默认回归 81/81，开放世界 A～E 全 PASS。

实测 128 身份：旧 261.1s / 204.0ms/拍，新 250.5s / 195.7ms/拍，**仅 1.04×**；
重叠候选计算 40871→3350（8.2%）。结论必须分开写：索引确实减少了无效计算，但核心 forward、
资格迹和静默侧漏仍是主耗时，**超线性规模病没有因此被根治**。日志 outputs/idx_perf_128.log，
归档键 #721_CLUSTER_INDEX。
'''
with io.open(P, 'a', encoding='utf-8') as f:
    f.write(TXT)
print('归档 #721，现', len(arc), '键；LEDGER', len(io.open(P, encoding='utf-8').readlines()), '行')
