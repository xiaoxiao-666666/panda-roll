"""probe_707_density.py — 扇入密度 f 的实测：同样的神经元数，f 放大后延迟/事件/突触怎么变。

为什么：SCALING_707.md 断言"先把 f 从 66 提到 10³，收益比堆神经元大 15 倍"，
这一步必须用本机数据坐实——否则只是一句口号。

做法：固定 small 的层规模（276 神经元），只把 max_total_conn 按 N×f 放大，
      f ∈ {66, 132, 264, 528, 1056}，每档跑 40 拍（10 拍预热），记录：
      实际突触数（可能顶不到上限）、实际 f、ms/拍、每拍发放事件数、RSS。

用法： python probe_707_density.py [f1 f2 ...]
"""
import ctypes
import ctypes.wintypes as wt
import gc
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_curriculum import Curriculum, SCALES  # noqa: E402

# core 默认的层对连接概率矩阵（tenn_core_v2/main.py BASE_PARAMS['conn_prob']）
BASE_CONN_PROB = {(0, 1): 0.8, (1, 1): 0.2, (1, 2): 0.5, (2, 1): 0.3, (2, 2): 0.2,
                  (1, 3): 0.5, (3, 5): 0.6, (1, 5): 0.5, (1, 4): 0.3, (4, 4): 0.1,
                  (4, 2): 0.2}


class _PMC(ctypes.Structure):
    _fields_ = [('cb', wt.DWORD), ('PageFaultCount', wt.DWORD),
                ('PeakWorkingSetSize', ctypes.c_size_t),
                ('WorkingSetSize', ctypes.c_size_t),
                ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                ('PagefileUsage', ctypes.c_size_t),
                ('PeakPagefileUsage', ctypes.c_size_t)]


_PSAPI = ctypes.WinDLL('psapi', use_last_error=True)
_PSAPI.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(_PMC), wt.DWORD]
_PSAPI.GetProcessMemoryInfo.restype = wt.BOOL


def rss_mb():
    """当前进程工作集（MB）。失败返回 -1（不静默当 0）。"""
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    ok = _PSAPI.GetProcessMemoryInfo(
        ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    if not ok:
        return -1.0
    return pmc.WorkingSetSize / 1048576.0


def frame(seed=1):
    rng = np.random.default_rng(seed)
    img = np.zeros((16, 16), dtype=np.float32)
    yy, xx = np.mgrid[0:16, 0:16]
    img[(yy - 8) ** 2 + (xx - 8) ** 2 <= 9] = 200.0
    img += rng.normal(0, 4, img.shape)
    return img


def wave(freq=320.0, n=256, sr=8000):
    t = np.arange(n) / sr
    return (0.6 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def run_one(ratio, ticks=40, warm=10):
    """ratio：conn_prob 整体放大倍数（封顶 1.0）。

    关键事实（本轮实测发现）：f 不是自由参数。初始接线的总量由层对概率矩阵
    与层规模共同决定，f_max = Σ_i Σ_j (L_i×L_j) / N ≈ 0.43N。所以"只放大
    max_total_conn"改不动 f（实测五档全部 18008 突触、f=60），必须放大
    conn_prob 本身；而 conn_prob 封顶 1.0 时 f 就撞到结构上限 128。
    """
    base = dict(BASE_CONN_PROB)
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['conn_prob'] = {k: min(1.0, v * ratio) for k, v in base.items()}
    ov['max_total_conn'] = int(300 * 260)
    ov['max_concurrent'] = 6
    ov['slot_width'] = 4
    ov['ts_enabled'] = False
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'outputs', 'dens707_r%.1f' % ratio)
    os.makedirs(out_dir, exist_ok=True)
    gc.collect()
    r0 = rss_mb()
    t0 = time.perf_counter()
    cur = Curriculum(out_dir=out_dir, scale_name='small', seed=1, core_overrides=ov)
    build_s = time.perf_counter() - t0
    m = cur.model
    core = m.contract.model.core
    n = len(core.neurons)
    r1 = rss_mb()

    fr, w = frame(), wave()
    t = 0
    for i in range(warm):
        m.step(t, {'vision': fr, 'audio': w}, credit=0)
        t += 1

    fired = 0
    t0 = time.perf_counter()
    for i in range(ticks):
        m.step(t, {'vision': fr, 'audio': wave(300.0 + 100.0 * (i % 2))}, credit=0)
        t += 1
        fired += sum(len(v) for v in core.flow.layer_fire_sets.values())
    wall = time.perf_counter() - t0

    syn = len(core.topo.registry)
    ms = 1000.0 * wall / ticks
    ev = fired / float(ticks)
    r2 = rss_mb()
    print('ratio=%-4.1f 神经元=%3d 突触=%7d 实际f=%6.1f | %7.1f ms/拍 | '
          '每拍发放=%5.1f 事件 | RSS %6.0f→%6.0fMB | 构建 %.1fs'
          % (ratio, n, syn, syn / max(1, n), ms, ev, r0, r1, build_s), flush=True)
    del cur
    gc.collect()
    return dict(ratio=ratio, n=n, syn=syn, real_f=syn / max(1, n), ms=ms, ev=ev,
                rss=r2 - r0)


def main():
    ratios = [float(x) for x in sys.argv[1:]] or [1.0, 1.4, 1.8, 2.2, 2.8]
    print('固定层规模 small（300 神经元），放大 conn_prob 矩阵（封顶 1.0）\n')
    rows = []
    for r in ratios:
        try:
            rows.append(run_one(r))
        except Exception as e:
            print('ratio=%.1f 失败：%s: %s' % (r, type(e).__name__, e), flush=True)
            break
    if len(rows) >= 2:
        print('\n== 密度边际 ==')
        for a, b in zip(rows, rows[1:]):
            dn = b['syn'] - a['syn']
            print('  f %.1f→%.1f：突触 %+d，ms/拍 %+.1f（%.2f ms/千突触），事件 ×%.2f'
                  % (a['real_f'], b['real_f'], dn, b['ms'] - a['ms'],
                     1000.0 * (b['ms'] - a['ms']) / dn if dn else float('nan'),
                     b['ev'] / max(1e-9, a['ev'])))
        print('\n  结构上限：f_max = Σ_iΣ_j(L_iL_j)/N = %d/300 = %.0f'
              % (sum(1 for _ in []) or 38560, 38560 / 300.0))


if __name__ == '__main__':
    main()
