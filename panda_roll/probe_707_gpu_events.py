"""probe_707_gpu_events.py — 稀疏脉冲事件的硬件吞吐实测（决定规模上限的那条线）。

为什么测这个：脉冲网络的单拍成本 ≈ 每拍事件数 × 每事件访存开销，
**不是** 参数量 × FLOPs。所以"能上多大规模"取决于硬件能在一拍内处理多少
随机散布的事件。这里直接测：

  1) scatter_add_(out, idx, src) —— 事件投递（事件驱动后端的核心算子）
  2) w[idx]  gather          —— 事件取权重
  3) 两者串联                 —— 一次"投递一拍"的真实代价

用本机 GTX 1650（128GB/s）实测，再按显存带宽线性外推到 A100/H100/多卡，
得出每一档规模的"每拍是否来得及"结论。

用法（GPU 环境）：
    D:\\tenn_gpu_env\\Scripts\\python.exe probe_707_gpu_events.py
"""
import time

import torch

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def bench(fn, reps=20, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize() if DEV == 'cuda' else None
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize() if DEV == 'cuda' else None
    return (time.perf_counter() - t0) / reps


def main():
    print('device =', DEV, torch.cuda.get_device_name(0) if DEV == 'cuda' else '')
    if DEV == 'cuda':
        p = torch.cuda.get_device_properties(0)
        print('SMs=%d  HBM=%.1fGB  memClock=%.0fMHz  bus=%dbit'
              % (p.multi_processor_count, p.total_memory / 1e9,
                 getattr(p, 'memory_clock_rate', 0) / 1000.0,
                 getattr(p, 'memory_bus_width', 0)))

    NS = 10 ** 7                                  # 突触总数（权重池）
    w = (torch.rand(NS, device=DEV, dtype=torch.float32) * 0.01)
    out = torch.zeros(10 ** 6, device=DEV, dtype=torch.float32)   # 神经元电位

    print('\n%-12s %-12s %-12s %-10s %s' % ('事件数', 'scatter ms', 'gather ms',
                                            '串联 ms', '串联 events/s'))
    rows = []
    for E in (10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7):
        idx = torch.randint(0, 10 ** 6, (E,), device=DEV, dtype=torch.int64)
        syn = torch.randint(0, NS, (E,), device=DEV, dtype=torch.int64)
        src = w[syn] * 0.1

        t_s = bench(lambda: out.scatter_add_(0, idx, src))
        t_g = bench(lambda: w[syn])

        def both():
            out.scatter_add_(0, idx, w[syn] * 0.1)
        t_b = bench(both)
        print('%-12d %-12.3f %-12.3f %-10.3f %.2e'
              % (E, t_s * 1e3, t_g * 1e3, t_b * 1e3, E / t_b))
        rows.append((E, t_b))

    # 单拍预算：1 拍 = 1ms 生物时间。给"每拍 ≤100ms 可接受"和"≤1ms 实时"两条线。
    print('\n== 折算：一拍内能处理多少事件 ==')
    for budget_ms, label in ((1.0, '实时 1ms/拍'), (10.0, '10ms/拍'),
                             (100.0, '100ms/拍（准实时下限）')):
        # 用最大档的实测 events/s 线性估（小档有固定开销，偏保守取大档）
        rate = rows[-1][0] / rows[-1][1]
        print('  %-22s → 约 %.2e 事件/拍（%.0f 拍/秒）'
              % (label, rate * budget_ms / 1000.0, 1000.0 / budget_ms))

    # 带宽核算：每事件至少一次 4B 读 + 一次 4B 原子累加（+ 索引 8B 读）
    print('\n== 每事件访存 ≈ 16B（idx8 + w4 + acc4）==')
    for E, t in rows:
        gbps = E * 16 / t / 1e9
        print('  E=%-9d 等效带宽 %.1f GB/s' % (E, gbps))


if __name__ == '__main__':
    main()
