# -*- coding: utf-8 -*-
"""归档 #681：CPU 热点缓存与向量化优化（数值不变，2.4 倍提速）。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)

ar['#681_CPU_HOTSPOT_CACHE_VECTORIZE'] = {
    'round': 681,
    'focus': 'GPU 迁移前先定位热点并做数值不变的 CPU 优化：把 Python 集合/重复后继通路计算'
             '移出内循环，让真正适合张量/GPU 的神经元/突触计算浮出。',
    'changes': [
        'concept.py::_successor_set：后继层 ID 计算提出内层循环；以 len(topo.registry) 为连接版本、'
        '成员 frozenset 为键缓存后继集合；层成员运行期静态缓存到 _sl_ids。',
        'concept.py::_concept_familiarity：用 Counter 计数替代逐概念 O(n^2) 并集。',
        'silent_leak.py::_quiet_members：容器类型判断提出逐神经元循环。',
        '新增 probe_700_profile.py：cProfile 热点画像探针。',
    ],
    'validation': [
        '数值一致性：离线 74/74 PASS（优化后）。',
        '行为一致：500 拍静默 seed=1/3 双 PASS，异常段=[]、总身份 12、t=1076。',
        '性能：同参数 small profile 76.391s → 31.777s（约 2.4 倍）；函数调用 6336 万 → 3456 万。',
        '热点变化：_successor_set(43.2s)/_succ_layer_ids/topology.layer_ids/silent_leak(23.1s) '
        '从热点榜消失；concept.update 20.75s → 1.25s。',
        '新热点：signal_flow.forward_step 27.6s（占 87%），内含 plasticity.apply_stdp 7.2s、'
        'pathway.step 7.0s、eligibility_trace_step 4.9s、_step_layer 2.6s、neuron.step 1.8s。',
    ],
    'negative_results': [
        '优化前“神经元只占约 2%”说明盲目把神经元公式搬 GPU 收益有限；优化后 forward_step 占 87%，'
        '才构成合理的张量/GPU 评估目标。',
    ],
    'residual_blockers': [
        'forward_step 仍是逐层 Python 调度 + 逐对象突触循环；_emit 的量子释放/通路放行按序消耗 RNG，'
        'GPU 化须保持 RNG 序列才能保同 seed 一致。',
        '单模型规模小（300-690 神经元），GPU 单实例加速未必划算，真实收益预期在批量并行。',
    ],
    'main_chain_change': '仅计算复用与数据结构优化，无数值规则改动；主链行为与 #679/#680 一致。',
    'next': '#682 GPU 后端：确定性 LIF 积分向量化（GPU）+ 随机发射/调度留 CPU，'
            '等价性对照 + 单实例/批量实测。',
}
with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
