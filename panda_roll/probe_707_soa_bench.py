"""probe_707_soa_bench.py — SoA 张量化 LIF 的规模-耗时（纯神经元层，不含突触投递）。

目的：给出"每神经元每拍"的成本曲线，判断张量化在 10⁴~10⁶ 是否成立。
对比对象是标量实现（逐神经元 step_fast），在同规模下测同样的拍数。

用法： python probe_707_soa_bench.py
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'tenn_core_v2'))

from neuron import LIFNeuron  # noqa: E402
from soa_backend import SoaLIF  # noqa: E402

PN = {'tau_m': 20.0, 'v_thr0': -50.0, 'v_leak': -70.0, 'v_reset': -65.0,
      'refrac_dur': 1, 'theta_min': -60.0, 'theta_max': -40.0, 'e_inh': -75.0}


def make_neurons(n, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        p = dict(PN)
        p['tau_m'] = 20.0 * float(rng.uniform(0.8, 1.2))
        p['v_thr0'] = -50.0 + float(rng.uniform(-2, 2))
        nb = LIFNeuron(i, 1, 'E', p)
        nb.refresh_constants()
        out.append(nb)
    return out


def main():
    rng = np.random.default_rng(3)
    print('%-9s %-14s %-14s %-10s' % ('神经元', 'SoA ms/拍', '标量 ms/拍', '加速比'))
    for n in (300, 1000, 3000, 10000, 50000):
        neurons = make_neurons(n)
        lif = SoaLIF.from_neurons(neurons)
        exc = rng.uniform(0, 12, size=n) * 0.1
        inh = np.zeros(n)

        T = 60
        # SoA
        t0 = time.perf_counter()
        for t in range(T):
            lif.step(exc, inh, now=t)
        soa_ms = (time.perf_counter() - t0) / T * 1e3

        # 标量（大 N 只跑少拍，避免过慢）
        Ts = T if n <= 3000 else max(5, T // 10)
        for nb in neurons:
            nb.now = 0
        t0 = time.perf_counter()
        for t in range(Ts):
            for i, nb in enumerate(neurons):
                nb.now = t
                nb.step_fast(float(exc[i]), float(inh[i]))
        sc_ms = (time.perf_counter() - t0) / Ts * 1e3

        print('%-9d %-14.3f %-14.3f %-10.1fx'
              % (n, soa_ms, sc_ms, sc_ms / max(1e-9, soa_ms)))


if __name__ == '__main__':
    main()
