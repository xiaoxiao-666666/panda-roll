# -*- coding: utf-8 -*-
"""归档 #727：共享成员的单神经元后继集缓存。"""
import io
import json
import os
import pickle
BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, 'outputs', 'succ_old_128.pkl'), 'rb') as f:
    old = pickle.load(f)
with open(os.path.join(BASE, 'outputs', 'succ_new_128.pkl'), 'rb') as f:
    new = pickle.load(f)
with open(os.path.join(BASE, 'outputs', 'succ_old_64.pkl'), 'rb') as f:
    old64 = pickle.load(f)
with open(os.path.join(BASE, 'outputs', 'succ_new_64.pkl'), 'rb') as f:
    new64 = pickle.load(f)
with open(os.path.join(BASE, 'outputs', 'trace_old_128.pkl'), 'rb') as f:
    before = pickle.load(f)
for k in ('concepts', 'links', 'syn', 'clusters'):
    assert old[k] == new[k], k
assert all(old64[k] == new64[k] for k in ('concepts', 'links', 'syn', 'clusters'))
ENTRY = {
    'round': '#727',
    'focus': '累计优化后重新 profile，修复不同概念簇共享成员却重复扫描同一神经元出边的问题。',
    'profile_before_fix': '当前默认 64 cProfile 总 130.46s；核心 forward 47.26s、静默侧漏 17.50s、核心资格迹推进 14.00s、_successor_set 13.37s（自身 10.45s）、完整模型资格迹 11.55s。',
    'root_cause': '原 _successor_set 只按 frozenset(整簇成员) 缓存。多个概念共享大量成员但整簇组合不同，仍会反复遍历同一 nid 的 out_conns。',
    'implementation': [
        '拓扑 conn_epoch 不变时，除原整簇结果缓存外，新增 nid→frozenset(后继神经元) 缓存。',
        '整簇缓存未命中时，按原成员顺序读取/建立每个单点后继，再求并集。',
        '单点后继仍按 post∈succ_layer_ids、to_layer 兜底的旧规则；结果仍是不可变 frozenset。',
        '拓扑版本变化同时清空整簇和单点缓存；cr_successor_node_index=False 可回放旧路径。',
    ],
    'validation': {
        'snapshot_320': '305 概念簇+共享子组合共 358 组，旧新后继集完全一致；单点实际计算 338 个 nid。',
        '128': {
            'old_seconds': old['secs'], 'new_seconds': new['secs'],
            'speedup': old['secs'] / new['secs'],
            'old_ms_per_tick': old['ms'], 'new_ms_per_tick': new['ms'],
            'single_node_computes': new['node_computes'],
            'all_equal': {k: old[k] == new[k] for k in ('concepts', 'links', 'syn', 'clusters')},
        },
        '64': {'old_seconds': old64['secs'], 'new_seconds': new64['secs'],
               'speedup': old64['secs'] / new64['secs'], 'state_equal': True},
        'cumulative_from_pre_trace_config': {
            'seconds_before': before['secs'], 'seconds_after': new['secs'],
            'speedup': before['secs'] / new['secs'],
            'note': '同一 128 课程，#724→#726→#727 的逐轮端到端实测；非实时性证明。',
        },
        'regression': '81/81 PASS；开放世界 A~E 全 PASS。',
        'status': 'PASS',
    },
    'boundary': [
        '核心 forward、静默侧漏、资格迹推进仍是主要耗时；本轮只消除后继集的重复出边扫描。',
        '缓存按拓扑版本失效；单点集合会占额外内存，但避免整簇组合数膨胀，通常远小于按簇缓存组合。',
        '109ms/拍仍是本机 128 课程 Python 实测均值，不等于 512/千身份或实时部署性能。',
    ],
    'artifacts': ['tenn_complete_model/concept.py', 'tenn_complete_model/model.py',
                  'panda_roll/probe_727_successor_node.py',
                  'outputs/profile_current.log', 'outputs/succ_old_128.pkl', 'outputs/succ_new_128.pkl',
                  'outputs/succ_old_64.pkl', 'outputs/succ_new_64.pkl',
                  'outputs/tests_after_succ_node.log', 'outputs/openworld_after_succ_node.log'],
}
A = os.path.join(os.path.dirname(BASE), 'tenn_mvp', 'runs', 'boundary_archive.json')
with io.open(A, encoding='utf-8') as f:
    arc = json.load(f)
arc['#727_SUCCESSOR_NODE_CACHE'] = ENTRY
with io.open(A, 'w', encoding='utf-8') as f:
    json.dump(arc, f, ensure_ascii=False, indent=1)
P = os.path.join(BASE, 'LEDGER.md')
with io.open(P, 'a', encoding='utf-8') as f:
    f.write(f'''

## 条目 85 —— #727 单神经元后继缓存：128 再加速 1.13×，累计约 1.44×

#724/#726 后重新 profile，_successor_set 仍以 13.37s 居前列。根因是不同概念簇共享大量
成员，却只按整簇组合缓存，导致同一 nid 出边反复扫描。新增拓扑版本内的 nid→后继集缓存，
整簇未命中时只做单点集合并；原整簇缓存、post/to_layer 判据、返回 frozenset 均不变。

320 快照 358 组整簇/共享子组合旧新完全一致。128 全课程 {old['secs']:.2f}s→
{new['secs']:.2f}s（**{old['secs']/new['secs']:.2f}×**），123 概念、全部连接迹、突触和簇一致；
64 也加速 {old64['secs']/new64['secs']:.2f}×。相对 #724 前 {before['secs']:.2f}s，当前
{new['secs']:.2f}s，累计 **{before['secs']/new['secs']:.2f}×**。81/81 与开放世界 A～E 全绿。
核心 forward、静默侧漏和资格迹仍是独立热点，未宣称实时。归档 #727_SUCCESSOR_NODE_CACHE。
''')
print('归档 #727，现', len(arc), '键；LEDGER', len(io.open(P, encoding='utf-8').readlines()), '行')
