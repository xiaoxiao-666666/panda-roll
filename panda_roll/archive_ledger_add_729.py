# -*- coding: utf-8 -*-
"""归档 #729：静默后继直接属性读取等价但负收益，默认回退。"""
import io
import json
import os
import pickle
BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, 'outputs', 'silent_direct_old_128.pkl'), 'rb') as f:
    old = pickle.load(f)
with open(os.path.join(BASE, 'outputs', 'silent_direct_new_128.pkl'), 'rb') as f:
    new = pickle.load(f)
keys = ('concepts', 'links', 'records', 'neurons', 'synapses', 'clusters', 'latent')
assert all(old[k] == new[k] for k in keys)
ENTRY = {
    'round': '#729',
    'focus': '静默侧漏 _quiet_members 真实 LIF 直接属性读取试验。',
    'root_cause_tested': '假设每项 getattr/float 是主要开销；改为列表索引+n.state/n.trace。',
    'result': {
        'old_seconds': old['secs'], 'new_seconds': new['secs'],
        'speedup': old['secs'] / new['secs'],
        'old_ms_per_tick': old['ms'], 'new_ms_per_tick': new['ms'],
        'all_equal': {k: old[k] == new[k] for k in keys},
        'latent_pairs': old['latent']['n_latent'],
        'status': 'NEGATIVE_REVERTED',
    },
    'decision': '逐拍与末态完全等价，但 128 端到端约 0.99×，未形成正收益；恢复 #728 默认 silent_leak.py，不保留直接读取分支。',
    'interpretation': '属性语法微优化不能减少后继集构造/神经元状态扫描/概念对集合交集的真实工作量；在真实解释器上 getattr/float 也不是可独立收获的瓶颈。',
    'remaining': '静默侧漏继续作为算法量级热点；此前事件索引 0.55×、静默全集 0.99×、凑够即停 0.97×及本轮直接读取 0.99×均已否决，不能反复换 Python 写法冒充解决。',
    'artifacts': ['panda_roll/silent_leak.py.bak_direct_read',
                  'panda_roll/probe_729_silent_direct.py',
                  'outputs/silent_direct_old_128.pkl', 'outputs/silent_direct_new_128.pkl',
                  'outputs/tests_after_silent_direct.log'],
}
A = os.path.join(os.path.dirname(BASE), 'tenn_mvp', 'runs', 'boundary_archive.json')
with io.open(A, encoding='utf-8') as f:
    arc = json.load(f)
arc['#729_SILENT_DIRECT_NEGATIVE'] = ENTRY
with io.open(A, 'w', encoding='utf-8') as f:
    json.dump(arc, f, ensure_ascii=False, indent=1)
P = os.path.join(BASE, 'LEDGER.md')
with io.open(P, 'a', encoding='utf-8') as f:
    f.write(f'''

## 条目 87 —— #729 静默直接属性读取：等价但 0.99×，回退

真实 LIF 列表把 getattr/float 改为 n.state/n.trace 后，24 身份逐拍、128 全课程概念、
连接、神经元、突触、latent 均一致；但 128 为 {old['secs']:.2f}s→{new['secs']:.2f}s
（{old['secs']/new['secs']:.2f}×），没有正收益，默认已恢复原 silent_leak.py。
这连同 #725 三条负路说明：静默侧漏瓶颈不是换一种属性/集合 Python 写法就能消除，
后续必须减少真实概念对或状态扫描工作量，且不能把语义近似当等价优化。
归档 #729_SILENT_DIRECT_NEGATIVE。
''')
print('归档 #729，现', len(arc), '键；LEDGER', len(io.open(P, encoding='utf-8').readlines()), '行')
