# -*- coding: utf-8 -*-
"""归档 #730：本机 GTX1650 上 30 万原生三态 LIF 事件核心实测。"""
import io
import json
import os
BASE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(BASE, 'outputs')

def load(name):
    with io.open(os.path.join(O, name), encoding='utf-8') as f:
        return json.load(f)

eq = load('native_730_equiv_cuda.json')
s30 = load('native_730_scale_30000.json')
s100 = load('native_730_scale_100000.json')
s300 = load('native_730_scale_300000.json')
h100 = load('native_730_scale_300000_f64_d0.02_p1.json')
h5 = load('native_730_scale_300000_f64_d0.1_p1.json')
assert eq['pass'] and all(x['pass_core_stress'] for x in (s30, s100, s300, h100, h5))
assert h100['ticks_completed'] == 100 and h5['ticks_completed'] == 20
alive300 = (300000 - h100['layer_sizes'][5]) * 64
ENTRY = {
    'round': '#730',
    'focus': '用户指定本机扩到 30 万核心神经元；建立原生 SoA/GPU 固定拓扑事件核心并实测。',
    'hardware': 'ASUS FX505DT；Ryzen 7 3750H 4C8T；RAM 8GB；GTX1650 4GB。',
    'implementation': [
        '不实例化 30 万 Python 神经元/1920 万 Python 突触；状态、连接与事件队列全部 SoA 张量驻留 GPU。',
        '六层规模按 88/512/96/24/32/12 比例分配；L0→L1、L1 侧向/下游、L2 回传、L3→L5、L4 回传方向保留；L5 无出边。',
        '三态 LIF、每神经元异参阈值/时间常数、E/I、1~2 拍延迟、通路与囊泡两次随机释放。',
        '突触资格迹和 STDP 按 8192 神经元块计算，避免 1920 万边的临时数组一次铺开；阈值稳态使用 100 拍真实发放环。',
        '无 nn/optim/反传/梯度/统计聚类；量子自由度保留。',
    ],
    'equivalence': eq,
    'scale_results': {
        '30000': {'allocated_edges': s30['synapses_allocated'], 'ticks': s30['ticks_completed'],
                  'mean_ms': s30['mean_ms_per_tick'], 'peak_GB': s30['peak_allocated_GB']},
        '100000': {'allocated_edges': s100['synapses_allocated'], 'ticks': s100['ticks_completed'],
                   'mean_ms': s100['mean_ms_per_tick'], 'peak_GB': s100['peak_allocated_GB']},
        '300000_low_drive': {'allocated_edges': s300['synapses_allocated'], 'ticks': s300['ticks_completed'],
                             'mean_ms': s300['mean_ms_per_tick'], 'fired': s300['total_fired'],
                             'released': s300['total_released'], 'stdp': s300['rows'][-1]['stdp_changed']},
        '300000_high_100_ticks': {
            'allocated_edge_slots': h100['synapses_allocated'], 'alive_edges': alive300,
            'ticks': h100['ticks_completed'], 'drive_rate': h100['drive_rate'],
            'mean_fire_rate': h100['total_fired'] / (300000 * h100['ticks_completed']),
            'mean_ms': h100['mean_ms_per_tick'], 'p95_ms': h100['p95_ms_per_tick'],
            'fired': h100['total_fired'], 'released': h100['total_released'],
            'stdp': h100['rows'][-1]['stdp_changed'],
            'effective_events_per_second_whole_core': h100['total_released'] / (h100['mean_ms_per_tick'] * h100['ticks_completed'] / 1000),
            'state_counts': h100['state_counts_quiet_exc_inh'], 'finite': h100['finite'],
        },
        '300000_high_20_ticks': {
            'ticks': h5['ticks_completed'], 'drive_rate': h5['drive_rate'],
            'mean_fire_rate': h5['total_fired'] / (300000 * h5['ticks_completed']),
            'mean_ms': h5['mean_ms_per_tick'], 'p95_ms': h5['p95_ms_per_tick'],
            'fired': h5['total_fired'], 'released': h5['total_released'],
            'stdp': h5['rows'][-1]['stdp_changed'],
            'effective_events_per_second_whole_core': h5['total_released'] / (h5['mean_ms_per_tick'] * h5['ticks_completed'] / 1000),
            'state_counts': h5['state_counts_quiet_exc_inh'], 'finite': h5['finite'],
        },
        'memory': {'persistent_GB': h100['persistent_GB'], 'peak_allocated_GB': h100['peak_allocated_GB'],
                   'peak_reserved_GB': h100['peak_reserved_GB'], 'free_after_GB': h100['free_after_GB']},
    },
    'regression': '原 81/81 离线判据 PASS。',
    'status': 'PASS_NATIVE_FIXED_TOPOLOGY_CORE_300K',
    'hard_boundaries': [
        '这是 30 万同类 LIF 原生核心的真实运行，不是完整 TENNGeneralModel 已扩到 30 万。高层概念、记忆、推理、语言与智能体课程尚未接入该后端。',
        '固定拓扑：生长/修剪、突触稳态缩放未实现；已有阈值稳态、突触迹和 STDP。',
        'GPU 并行随机流与 CPU 顺序 RNG 不承诺逐边同序；64 神经元确定性 LIF 的脉冲/状态/电位/迹已零差异，事件整链不宣称逐位等价。',
        '约 1% 发放率 100 拍为 186.46ms/拍，约 4.59% 发放率 20 拍为 234.75ms/拍，未达 50ms/拍目标。',
        '本结果证明本机可承载并运行 30 万核心，不证明概念能力随规模提高，也不证明长期课程稳定。',
    ],
    'artifacts': ['panda_roll/native_event_core.py',
                  'panda_roll/probe_730_native_scale.py',
                  'outputs/native_730_equiv_cuda.json', 'outputs/native_730_scale_30000.json',
                  'outputs/native_730_scale_100000.json', 'outputs/native_730_scale_300000.json',
                  'outputs/native_730_scale_300000_f64_d0.02_p1.json',
                  'outputs/native_730_scale_300000_f64_d0.1_p1.json',
                  'outputs/native_730_300k_high_100.log', 'outputs/native_730_300k_drive01.log',
                  'outputs/tests_after_native_730.log'],
}
A = os.path.join(os.path.dirname(BASE), 'tenn_mvp', 'runs', 'boundary_archive.json')
with io.open(A, encoding='utf-8') as f:
    arc = json.load(f)
arc['#730_NATIVE_300K'] = ENTRY
with io.open(A, 'w', encoding='utf-8') as f:
    json.dump(arc, f, ensure_ascii=False, indent=1)
P = os.path.join(BASE, 'LEDGER.md')
with io.open(P, 'a', encoding='utf-8') as f:
    f.write(f'''

## 条目 88 —— #730 本机 30 万原生核心跑通：1920 万连接槽、高活动 100 拍

新增 native_event_core.py：30 万三态 LIF、六层方向、E/I、延迟、通路与囊泡随机释放、
突触迹/STDP（8192 块）和阈值稳态全部 SoA 驻留 GPU；不使用 Python 对象大海，也不使用
nn/optim/梯度。64 神经元 100 拍标量对照 spike/state/v/trace **全零差异**。

3万/10万/30万均真实运行。30 万分配 1920 万边槽（有效 {alive300}，L5 无出边），持久状态
{h100['persistent_GB']:.4f}GB、峰值分配 {h100['peak_allocated_GB']:.4f}GB。低驱动 40 拍
178.04ms/拍；约 1.064% 发放率 **100 拍**均值 {h100['mean_ms_per_tick']:.2f}ms，
发放 {h100['total_fired']}、释放 {h100['total_released']}、STDP {h100['rows'][-1]['stdp_changed']}；
约 4.588% 发放率 20 拍均值 {h5['mean_ms_per_tick']:.2f}ms，均无 NaN/Inf。原 81/81 PASS。

硬边界：固定拓扑核心，不含生长/修剪、突触稳态缩放和完整高层概念/记忆/智能体课程；
GPU 事件随机流不承诺与 CPU 逐边同序；未达 50ms/拍。不能写成完整 TENN 已 30 万。
归档 #730_NATIVE_300K。
''')
print('归档 #730，现', len(arc), '键；LEDGER', len(io.open(P, encoding='utf-8').readlines()), '行')
