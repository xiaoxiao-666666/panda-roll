"""probe_707_scale_curve.py — 规模阶梯实测（本机 Python 后端的能力边界在哪）。

为什么要有这个：谈「上亿神经元」之前，必须先知道现有后端在 10^3/10^4 神经元上的
真实延迟与内存斜率。"线性外推"在 Python 对象实现上是不成立的（对象属性访问、
GC、缓存不命中都会随规模非线性恶化），所以只有实测才有意义。

做法：以 small 的层比例 [88,96,48,24,32,12] 为模板等比放大，连接上限按
「每神经元 66 条」同比放大，跑 60 拍（前 15 拍预热不计），记录：
    ms/拍、突触数、神经元数、每拍平均发放事件数、进程 RSS 增量。

用法： python probe_707_scale_curve.py [k1 k2 ...]
      默认 2 4 8 16（对应 600 / 1200 / 2400 / 4800 神经元）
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

TEMPLATE = [88, 96, 48, 24, 32, 12]
BASE_N = sum(TEMPLATE)                       # 300
CONN_PER_NEURON = 66                         # small: 20000 / 300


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
    """当前进程工作集（MB）。失败返回 -1（此前实现未声明 argtypes，读回 0）。"""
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


def run_one(k, ticks=60, warm=15):
    layers = [int(round(x * k)) for x in TEMPLATE]
    n = sum(layers)
    conn = int(n * CONN_PER_NEURON)
    ov = {
        'layer_sizes': layers,
        'max_total_conn': conn,
        'max_concurrent': 6,
        'slot_width': 4,
        'ts_enabled': False,
    }
    ov.update(SCALES['small'].get('core_overrides') or {})
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'outputs', 'scale707_k%d' % k)
    os.makedirs(out_dir, exist_ok=True)
    gc.collect()
    r0 = rss_mb()
    t0 = time.perf_counter()
    cur = Curriculum(out_dir=out_dir, scale_name='small', seed=1, core_overrides=ov)
    build_s = time.perf_counter() - t0
    m = cur.model
    r1 = rss_mb()

    f, w = frame(), wave()
    core = m.contract.model.core

    # 预热（t 必须从 0 连续递增：模型用 t 做相位与纪元）
    t = 0
    for i in range(warm):
        m.step(t, {'vision': f, 'audio': w}, credit=0)
        t += 1

    fired = 0
    t0 = time.perf_counter()
    for i in range(ticks):
        m.step(t, {'vision': f, 'audio': wave(300.0 + 100.0 * (i % 2))}, credit=0)
        t += 1
        fired += sum(len(v) for v in core.flow.layer_fire_sets.values())
    wall = time.perf_counter() - t0

    syn = len(core.topo.registry)
    ms = 1000.0 * wall / ticks
    ev = fired / float(ticks)
    r2 = rss_mb()
    print('k=%-3d 神经元=%5d 突触=%7d | %7.1f ms/拍 | 每拍发放=%6.0f 事件 | '
          'RSS %6.0f→%6.0fMB (+%.0f) | 构建 %.1fs'
          % (k, n, syn, ms, ev, r0, r2, r2 - r0, build_s), flush=True)
    del cur
    gc.collect()
    return dict(k=k, n=n, syn=syn, ms=ms, ev=ev, rss=r2 - r0, build=build_s)


def main():
    ks = [int(x) for x in sys.argv[1:]] or [2, 4, 8, 16]
    print('模板层 %s（%d 神经元），连接上限 = 神经元数 × %d\n'
          % (TEMPLATE, BASE_N, CONN_PER_NEURON))
    rows = []
    for k in ks:
        try:
            rows.append(run_one(k))
        except Exception as e:
            print('k=%d 失败：%s: %s' % (k, type(e).__name__, e), flush=True)
            break
    if len(rows) >= 2:
        print('\n== 斜率（相邻档之间）==')
        for a, b in zip(rows, rows[1:]):
            dn = max(1, b['n'] - a['n'])
            dm = b['ms'] - a['ms']
            print('  %d→%d 神经元：+%.1f ms/拍，边际 %.2f ms/神经元，'
                  '每拍事件 %.2f 倍'
                  % (a['n'], b['n'], dm, dm / dn,
                     (b['ev'] / max(1.0, a['ev']))))
        print('\n== 外推（按最后一档的 ms/神经元 线性估，仅供报数参考）==')
        last = rows[-1]
        per = last['ms'] / max(1, last['n'])
        for target in (10 ** 4, 10 ** 5, 10 ** 6):
            print('  %d 神经元 ≈ %.0f ms/拍（%.1f 拍/秒）'
                  % (target, per * target, 1000.0 / (per * target)))


if __name__ == '__main__':
    main()
