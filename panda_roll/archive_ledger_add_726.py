# -*- coding: utf-8 -*-
"""归档 #726：锚点同源必要条件候选索引。"""
import io
import json
import os
import pickle
BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, 'outputs', 'anchor_old_128.pkl'), 'rb') as f:
    old = pickle.load(f)
with open(os.path.join(BASE, 'outputs', 'anchor_new_128.pkl'), 'rb') as f:
    new = pickle.load(f)
with open(os.path.join(BASE, 'outputs', 'trace_old_128.pkl'), 'rb') as f:
    before = pickle.load(f)
keys = ('anchors', 'concepts', 'links', 'syn', 'clusters')
assert all(old[k] == new[k] for k in keys)
ENTRY = {
    'round': '#726',
    'focus': 'AnchorGraph 每拍 O(C^2) 同源预检的必要条件候选索引。',
    'root_cause': '原双重循环对所有概念对调用 _sibling_match_pre；多数对既不同码、主导标签也不一致，进入函数后必然否决。',
    'candidate_rule': [
        'code 非空且相等；或',
        '形状/颜色/音高三项主导标签全部非空且逐项相等；或',
        '视觉形状字符串与颜色相等；或',
        '视觉几何桶凸度、闭合、颜色相等且角点档差≤1。',
        '以上只是原同源判据的必要条件超集；每个候选仍执行原 _sibling_match_pre、身份否决和互斥判定。',
    ],
    'ordering': '候选按原 (i,j) 顺序进入外层冷却与归并循环；anchor_of_cid、members/pathways、merge_log 顺序不变。',
    'validation': {
        'unit': '24 身份全课程逐拍 anchor_of/anchors/pathways/merge_log 完全一致。',
        '128': {
            'old_seconds': old['secs'], 'new_seconds': new['secs'],
            'speedup': old['secs'] / new['secs'],
            'old_ms_per_tick': old['ms'], 'new_ms_per_tick': new['ms'],
            'old_candidates': old['pair_candidates'], 'new_candidates': new['pair_candidates'],
            'all_equal': {k: old[k] == new[k] for k in keys},
            'synapses': old['syn'], 'clusters': old['clusters'],
        },
        'cumulative_from_pre_trace_config': {
            'seconds_before': before['secs'], 'seconds_after': new['secs'],
            'speedup': before['secs'] / new['secs'],
            'note': '同一 128 课程，先 #724 后 #726 两次独立端到端实测。',
        },
        'regression': '81/81 PASS；开放世界 A~E 全 PASS。',
        'status': 'PASS',
    },
    'boundary': [
        '64 身份为 0.99×，小规模建索引成本抵消收益；128 身份为 1.10×，收益随无效配对增多才显出来。',
        '若真实同源候选本身高度密集，候选索引不能消除必要判定成本。',
        '本项不证明实时性，也不改变概念容量与未形成身份数。',
    ],
    'artifacts': ['panda_roll/anchor_graph.py',
                  'panda_roll/probe_726_anchor_index.py',
                  'outputs/anchor_old_128.pkl', 'outputs/anchor_new_128.pkl',
                  'outputs/tests_after_anchor_index.log', 'outputs/openworld_after_anchor_index.log'],
}
A = os.path.join(os.path.dirname(BASE), 'tenn_mvp', 'runs', 'boundary_archive.json')
with io.open(A, encoding='utf-8') as f:
    arc = json.load(f)
arc['#726_ANCHOR_CANDIDATES'] = ENTRY
with io.open(A, 'w', encoding='utf-8') as f:
    json.dump(arc, f, ensure_ascii=False, indent=1)
P = os.path.join(BASE, 'LEDGER.md')
with io.open(P, 'a', encoding='utf-8') as f:
    f.write(f'''

## 条目 84 —— #726 锚点同源必要条件索引：128 再加速 1.10×

AnchorGraph 原每拍所有概念两两进 _sibling_match_pre。新候选只保留同码、三项主导
全同、视觉精确同标签或几何桶相容（角点差≤1）的严格超集；候选仍走原互斥/身份否决，
并按原 (i,j) 顺序归并。24 身份逐拍 anchor_of/members/pathways/merge_log 完全一致。

128 课程末拍候选 {old['pair_candidates']}→{new['pair_candidates']}，全课程
{old['secs']:.2f}s→{new['secs']:.2f}s（**{old['secs']/new['secs']:.2f}×**），全部锚点、
概念、连接迹、突触与簇一致。与 #724 前配置实测 {before['secs']:.2f}s 比，累计到
{new['secs']:.2f}s（{before['secs']/new['secs']:.2f}×）。64 点只有 0.99×，边界如实保留；
81/81 与开放世界 A～E 全绿。归档 #726_ANCHOR_CANDIDATES。
''')
print('归档 #726，现', len(arc), '键；LEDGER', len(io.open(P, encoding='utf-8').readlines()), '行')
