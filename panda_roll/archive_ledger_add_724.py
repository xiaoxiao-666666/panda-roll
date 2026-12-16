# -*- coding: utf-8 -*-
"""归档 #724：concept_links 按 cid 倒排，资格迹读取去全表扫。"""
import io
import json
import os
import pickle

BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, 'outputs', 'trace_old_128.pkl'), 'rb') as f:
    old = pickle.load(f)
with open(os.path.join(BASE, 'outputs', 'trace_new_128.pkl'), 'rb') as f:
    new = pickle.load(f)
keys = ('state', 'links', 'syn', 'clusters', 'adapt')
assert all(old[k] == new[k] for k in keys)

ENTRY = {
    'round': '#724',
    'focus': '资格迹持续度读取的 concept_links 全表扫描。',
    'profile': {
        'course': '96 身份，cProfile 后旧路径',
        'trace_persistence_cum_seconds': 74.654,
        'trace_listcomp_cum_seconds': 74.253,
        'core_forward_cum_seconds': 67.740,
        'log': 'outputs/profile_after_723.log',
        'note': 'cProfile 会放大 Python 调用开销，只用于定位，不直接当端到端加速比。',
    },
    'root_cause': '_trace_persistence 对每个 cid 都遍历整本 concept_links；_concept_familiarity 每形成周期请求所有概念，连接数与概念数相乘放大。',
    'changes': [
        'FullPlasticity 维护 concept_links_rev：_get/grow_concept_link/prune 的新增或删除使结构版本递增。',
        'ConceptManager 每拍或结构版本变化时建立一次 cid→连接键倒排；键顺序保持原 links 插入顺序。',
        '每个 cid 的迹值仍在其首次调用时从当前 rec 读取；同拍后续迹更新不被提前冻结。',
        'cr_trace_link_index=False 可回放旧全扫；只改读取索引，不改迹公式、权重、LIF、STDP 或闸门。',
    ],
    'validation': {
        'same_tick_mutation': '先建索引后修改已有迹、添加连接、删除连接，旧新读取完全一致。',
        'offline': '81/81 PASS；开放世界 A~E 全 PASS。',
        '128': {
            'old_seconds': old['secs'], 'new_seconds': new['secs'],
            'speedup': old['secs'] / new['secs'],
            'old_ms_per_tick': old['ms'], 'new_ms_per_tick': new['ms'],
            'concept_count': len(old['state']), 'concept_links': len(old['links']),
            'all_equal': {k: old[k] == new[k] for k in keys},
            'synapses': old['syn'], 'clusters': old['clusters'],
            'index_builds': new['index_builds'], 'indexed_key_reads': new['key_reads'],
        },
        'status': 'PASS',
    },
    'boundary': [
        '128 端到端 1.20×是真实课程结果，不外推为所有规模固定加速。',
        '资格迹倒排不减少 eligibility_step 对全部连接做指数衰减的成本；核心 forward、静默侧漏、归属和持续生长仍是热点。',
        '旧 pickle 若无 concept_links_rev 会以 len(links) 兼容；新运行代码的新增/删除均由版本号精确失效。',
    ],
    'artifacts': ['tenn_complete_model/concept.py', 'tenn_complete_model/plasticity.py',
                  'panda_roll/probe_724_trace_index.py',
                  'outputs/trace_old_128.pkl', 'outputs/trace_new_128.pkl',
                  'outputs/tests_after_trace_index.log', 'outputs/openworld_after_trace_index.log'],
}
A = os.path.join(os.path.dirname(BASE), 'tenn_mvp', 'runs', 'boundary_archive.json')
with io.open(A, encoding='utf-8') as f:
    arc = json.load(f)
arc['#724_TRACE_CID_INDEX'] = ENTRY
with io.open(A, 'w', encoding='utf-8') as f:
    json.dump(arc, f, ensure_ascii=False, indent=1)

P = os.path.join(BASE, 'LEDGER.md')
TXT = f'''

## 条目 82 —— #724 资格迹按 cid 倒排：128 端到端 1.20×

旧 `_trace_persistence` 每个概念都扫整本 concept_links；96 身份 cProfile 中该函数
累计 74.65s，成为第一热点。新路径每拍/结构版本变化时建一次 cid→连接键目录，新增和
删除由 concept_links_rev 精确失效；各概念的迹仍在自己的首次调用时现取，不冻结同拍
后续变化。专项“建目录后改迹/增键/删键”旧新一致。

128 真实课程：{old['secs']:.2f}s→{new['secs']:.2f}s，{old['ms']:.2f}→{new['ms']:.2f}ms/拍，
**{old['secs']/new['secs']:.2f}×**；123 个概念的全部状态、{len(old['links'])} 条连接的
w/trace/last_active、自适应阈、核心突触 {old['syn']}、簇 {old['clusters']} 完全一致。
81/81 离线回归和开放世界 A～E 全 PASS。边界：eligibility_step 的全连接衰减、核心
forward、静默侧漏与归属尚未因此消失。归档 #724_TRACE_CID_INDEX。
'''
with io.open(P, 'a', encoding='utf-8') as f:
    f.write(TXT)
print('归档 #724，现', len(arc), '键；LEDGER', len(io.open(P, encoding='utf-8').readlines()), '行')
