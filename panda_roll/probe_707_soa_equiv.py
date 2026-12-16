"""probe_707_soa_equiv.py — SoA 张量化 LIF 与标量 LIF 的逐拍等价验证。

判据（严）：同一网络参数、同一随机输入序列，跑 N 拍后
    ① 逐拍发放集合完全一致（diff_ticks = 0）
    ② v_exc / g_inh / v_quiet / theta / state / refrac 的 max|Δ| = 0.0（float64 位级）
只要有一拍不一致，就打印首个分歧拍、分歧神经元与全部状态值，便于定位。

用法： python probe_707_soa_equiv.py [ticks] [scale]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from train_curriculum import Curriculum, SCALES  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'tenn_core_v2'))
from soa_backend import SoaLIF              # noqa: E402


def main():
    ticks = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    scale = sys.argv[2] if len(sys.argv) > 2 else 'small'
    ov = dict(SCALES[scale].get('core_overrides') or {})
    ov['ts_enabled'] = False
    cur = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'soa_equiv'),
                     scale_name=scale, seed=1, core_overrides=ov)
    neurons = cur.model.contract.model.core.neurons
    n = len(neurons)
    print('网络：%s，%d 神经元' % (scale, n))

    lif = SoaLIF.from_neurons(neurons)
    rng = np.random.default_rng(7)

    # 输入：大部分静默，少数神经元收到中等强度的外部驱动（更接近真实稀疏发放）
    exc = np.zeros((ticks, n))
    inh = np.zeros((ticks, n))
    for t in range(ticks):
        k = rng.integers(3, max(4, n // 20))
        idx = rng.choice(n, size=k, replace=False)
        exc[t, idx] = rng.uniform(6.0, 22.0, size=k)
        if rng.random() < 0.25:
            j = rng.choice(n, size=max(1, k // 2), replace=False)
            inh[t, j] = rng.uniform(0.05, 0.5, size=len(j))

    diff_ticks = 0
    first_bad = None
    max_dv = 0.0
    for t in range(ticks):
        for nb in neurons:
            nb.now = t
        # 标量路径
        sc_fired = np.array([nb.step_fast(float(exc[t, i]), float(inh[t, i]))
                             for i, nb in enumerate(neurons)], dtype=np.int8)
        # 张量路径
        pr_fired = lif.step(exc[t], inh[t], now=t)

        bad = np.flatnonzero(sc_fired != pr_fired)
        # 状态比对
        sv = dict(v_exc=np.array([nb.v_exc for nb in neurons]),
                  g_inh=np.array([nb.g_inh for nb in neurons]),
                  v_quiet=np.array([nb.v_quiet for nb in neurons]),
                  theta=np.array([nb.theta for nb in neurons]),
                  state=np.array([nb.state for nb in neurons], dtype=np.float64),
                  refrac=np.array([nb.refrac for nb in neurons], dtype=np.float64))
        pv = dict(v_exc=lif.v_exc, g_inh=lif.g_inh, v_quiet=lif.v_quiet,
                  theta=lif.theta, state=lif.state.astype(np.float64),
                  refrac=lif.refrac.astype(np.float64))
        worst = 0.0
        for k in sv:
            d = float(np.max(np.abs(sv[k] - pv[k])))
            worst = max(worst, d)
            if d > 0 and first_bad is None:
                i = int(np.argmax(np.abs(sv[k] - pv[k])))
                first_bad = (t, k, i, sv[k][i], pv[k][i])
        max_dv = max(max_dv, worst)
        if len(bad) or worst > 0:
            diff_ticks += 1
            if diff_ticks <= 3:
                print('  t=%d 发放差异 %d 个，状态 max|Δ|=%.3e' % (t, len(bad), worst))

    print('\n== 结果 ==')
    print('  拍数=%d  不一致拍数=%d  状态 max|Δ|=%.3e' % (ticks, diff_ticks, max_dv))
    if first_bad:
        print('  首个分歧：t=%d 字段=%s 神经元=%d 标量=%.17g 张量=%.17g' % first_bad)
    ok = (diff_ticks == 0 and max_dv == 0.0)
    print('  [%s] SoA 张量化与标量实现逐拍等价' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
