# -*- coding: utf-8 -*-
"""归档 #728：核心覆盖层未用兴奋缓冲跳过；局部切片负收益回退。"""
import io
import json
import os
import pickle
BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, 'outputs', 'unused_buffer_old_128.pkl'), 'rb') as f:
    old = pickle.load(f)
with open(os.path.join(BASE, 'outputs', 'unused_buffer_new_128.pkl'), 'rb') as f:
    new = pickle.load(f)
with open(os.path.join(BASE, 'outputs', 'trace_old_128.pkl'), 'rb') as f:
    before = pickle.load(f)
keys = ('concepts', 'links', 'records', 'neurons', 'synapses', 'clusters')
assert all(old[k] == new[k] for k in keys)
ENTRY = {
    'round': '#728',
    'focus': '核心 _step_layer 全网络缓冲转换的等价裁剪。',
    'negative_route': {
        'attempt': '每层 pend_exc[ids]/pend_inh[ids] 转局部 list，随后改连续 start:stop 视图。',
        'result': '128 连续视图 154.55s 对旧路径约 140s，64 仅约 1.02×；端到端不稳定负收益。',
        'decision': '完整回退局部切片与逐神经元分支，不作为默认实现。',
    },
    'root_cause': 'L0/L3/L4/L5 有 exc_override，循环只读 ov[i]，从不读 pend_exc 转换出的 pe；旧代码仍每拍为这四层各转换整张 N 项数组。',
    'implementation': [
        'ov is None 的 L1/L2 仍按原路径 pend_exc.tolist()。',
        'ov 非空且 sf_skip_unused_exc_buffer=True 时 pe=None；循环该分支只读 ov，不访问 pe。',
        'pend_inh、神经元 step_fast、_emit、发放顺序、随机数调用及缓冲清零完全不动。',
        'sf_skip_unused_exc_buffer=False 可回放旧路径。',
    ],
    'validation': {
        'unit': '24 身份 240 拍，每拍六层发放数与全部神经元三态/电位/迹/阈值/历史完全一致；末态记录与全部突触一致。',
        '128': {
            'old_seconds': old['secs'], 'new_seconds': new['secs'],
            'speedup': old['secs'] / new['secs'],
            'old_ms_per_tick': old['ms'], 'new_ms_per_tick': new['ms'],
            'all_equal': {k: old[k] == new[k] for k in keys},
            'synapses': len(old['synapses']), 'neurons': len(old['neurons']),
        },
        'cumulative_from_pre_trace_config': {
            'seconds_before': before['secs'], 'seconds_after': new['secs'],
            'speedup': before['secs'] / new['secs'],
        },
        'regression': '81/81 PASS；开放世界 A~E 全 PASS。',
        'status': 'PASS',
    },
    'boundary': [
        '本项只省覆盖层未读取的 Python list 转换，不减少 LIF 运算与事件驱动突触释放。',
        '105.6ms/拍是本机 128 课程均值，仍非实时；核心 forward、静默侧漏和资格迹仍是大头。',
        '局部切片负收益说明函数理论操作数减少不保证 Python/NumPy 整机更快，必须以端到端实测裁决。',
    ],
    'artifacts': ['tenn_core_v2/signal_flow.py', 'panda_roll/probe_728_unused_buffer.py',
                  'outputs/unused_buffer_old_128.pkl', 'outputs/unused_buffer_new_128.pkl',
                  'outputs/layer_slice_old_128.pkl', 'outputs/layer_slice_new_128.pkl',
                  'outputs/tests_after_unused_buffer.log', 'outputs/openworld_after_unused_buffer.log'],
}
A = os.path.join(os.path.dirname(BASE), 'tenn_mvp', 'runs', 'boundary_archive.json')
with io.open(A, encoding='utf-8') as f:
    arc = json.load(f)
arc['#728_UNUSED_BUFFER'] = ENTRY
with io.open(A, 'w', encoding='utf-8') as f:
    json.dump(arc, f, ensure_ascii=False, indent=1)
P = os.path.join(BASE, 'LEDGER.md')
with io.open(P, 'a', encoding='utf-8') as f:
    f.write(f'''

## 条目 86 —— #728 核心覆盖层未用缓冲跳过：128 再加速 1.04×，累计约 1.49×

先尝试逐层局部 list 切片，128 负收益、64 仅约 1.02×，已完整回退。最终保留更严格的
无效工作裁剪：L0/L3/L4/L5 有 exc_override 时，循环从不读取 pend_exc 的 list；仅这四层
跳过全表转换，L1/L2 及 pend_inh、LIF 更新、发放和清零路径原样保留。

24 身份逐拍三态神经元状态、六层发放、末态突触与记录完全等价。128 全课程
{old['secs']:.2f}s→{new['secs']:.2f}s（**{old['secs']/new['secs']:.2f}×**），全部概念、连接、
{len(old['neurons'])} 个神经元、{len(old['synapses'])} 条突触及记录一致。相对 #724 前
{before['secs']:.2f}s 累计 **{before['secs']/new['secs']:.2f}×**。81/81 与开放世界 A～E 全绿。
105.6ms/拍仍不宣称实时。归档 #728_UNUSED_BUFFER。
''')
print('归档 #728，现', len(arc), '键；LEDGER', len(io.open(P, encoding='utf-8').readlines()), '行')
