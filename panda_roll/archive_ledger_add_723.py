# -*- coding: utf-8 -*-
"""归档 #723：概念维护全表扫描与冗余关系写入的真实优化边界。"""
import io
import json
import os
import pickle

BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, 'outputs', 'maint_snapshot_bench.json'), encoding='utf-8') as f:
    bench = json.load(f)
with open(os.path.join(BASE, 'outputs', 'maint_old_128_isolated.pkl'), 'rb') as f:
    old = pickle.load(f)
with open(os.path.join(BASE, 'outputs', 'maint_new_128_isolated.pkl'), 'rb') as f:
    new = pickle.load(f)
assert old['state'] == new['state']
assert old['syn'] == new['syn'] and old['clusters'] == new['clusters']
assert all(x['same'] for x in bench)

ENTRY = {
    'round': '#723',
    'focus': '记忆/概念维护全表扫描：同码冲突倒排、空间关系最后有效写入化简。',
    'root_cause': [
        '_classify_all 每形成周期先执行 C×C 概念双重循环，再用 code 过滤，绝大多数候选是空调用。',
        '_extract_relations_all 对视觉概念两两写 left_of/right_of；同位置密集课程中大量赋值随后即被覆盖。',
        'CrossModalRecall.recall_by 也有全表扫，但本点 profile/对照显示它不是训练段主要耗时，未拿它冒充主瓶颈。',
    ],
    'changes': [
        '按 code 建立概念倒排，无 code 概念直接进入空候选；组内保持原插入顺序，原互斥/距离公式不变。',
        '相同 cluster_ids 的 neuron_activity 在单次分类内复用。',
        '空间关系按嵌套循环的覆盖顺序推导每个概念最后一次有效 left_of/right_of 写入；prefix/suffix 通道索引只计算最终值，不执行中间被覆盖的赋值。',
        'cr_maintenance_index=False 保留完整旧路径；只改事件账本维护的计算方式，不改 LIF、突触、可塑性、标签语义或本地闸门。',
    ],
    'validation': {
        'offline': '81/81 PASS；开放世界 A~E 全 PASS。',
        'random_relation': '80 组随机通道、同位置、缺位对照逐概念 relations 完全一致。',
        'real_128': {
            'state_equal': True, 'synapses': old['syn'], 'clusters': old['clusters'],
            'old_seconds': old['secs'], 'new_seconds': new['secs'],
            'speedup': old['secs'] / new['secs'],
            'old_conflict_candidates': old['conflict_candidates'],
            'new_conflict_candidates': new['conflict_candidates'],
            'old_relation_candidates': old['relation_candidates'],
            'new_relation_candidates': new['relation_candidates'],
        },
        'same_snapshot_maintenance': bench,
        'status': 'PASS_EQUIVALENT_SMALL_E2E_GAIN',
    },
    'negative_and_boundary': [
        '128 无大规模后台任务复测为 197.37s→194.86s，仅 1.01×；此前有 320 后台任务时计时方向不稳定，不拿来包装收益。',
        '维护函数在 313 概念快照上加速 5.67×不等于整机加速 5.67×；核心 forward、资格迹、静默侧漏和归属仍占主要耗时。',
        '空间关系化简只保证方法返回后的最终关系一致；如果未来有代码依赖双重循环中间态，则不能直接套用此化简。当前无此读取路径。',
        '本项解决无效扫描，不解决 15 个未形成身份，也不证明更大规模实时性。',
    ],
    'artifacts': [
        'tenn_complete_model/concept.py',
        'panda_roll/probe_722_maintenance_index.py',
        'panda_roll/bench_722_maintenance_snapshot.py',
        'outputs/maint_snapshot_bench.json',
        'outputs/maint_old_128_isolated.pkl', 'outputs/maint_new_128_isolated.pkl',
        'outputs/tests_after_maintenance.log', 'outputs/openworld_after_maintenance.log',
    ],
}
A = os.path.join(os.path.dirname(BASE), 'tenn_mvp', 'runs', 'boundary_archive.json')
with io.open(A, encoding='utf-8') as f:
    arc = json.load(f)
arc['#723_MAINTENANCE_INDEX'] = ENTRY
with io.open(A, 'w', encoding='utf-8') as f:
    json.dump(arc, f, ensure_ascii=False, indent=1)

P = os.path.join(BASE, 'LEDGER.md')
curve = '、'.join('%d:%.2f×' % (x['n'], x['speedup']) for x in bench)
TXT = f'''

## 条目 81 —— #723 概念维护索引与关系冗余写入化简

定位：概念冲突维护原来每周期先 C×C 全扫再用 code 过滤；空间关系两两写入，
同位置密集时大量赋值马上又被覆盖。修复：同码倒排只保留原判据真正会检查的候选；
空间关系按覆盖次序只计算每个概念最后的有效写入。所有原判定公式不变，旧路径可用
cr_maintenance_index=False 回放。

等价证据：真实末态逐概念 status/active/relations 一致；80 组随机通道/同位置/缺位
对照一致；128 全课程概念身份、属性、长期名、关系、活跃、突触 21579、簇 194 全一致；
81/81 离线回归与开放世界 A～E 全 PASS。

同一 320 末态快照上，维护函数规模曲线为 {curve}。但 128 无后台干扰端到端仅
{old['secs']:.2f}s→{new['secs']:.2f}s（{old['secs']/new['secs']:.2f}×）。
结论：**全表扫已修，维护函数随规模加速明确；整机主要瓶颈仍在核心逐拍计算，不能
把维护函数 5.67×说成整机 5.67×。** 归档 #723_MAINTENANCE_INDEX。
'''
with io.open(P, 'a', encoding='utf-8') as f:
    f.write(TXT)
print('归档 #723，现', len(arc), '键；LEDGER', len(io.open(P, encoding='utf-8').readlines()), '行')
