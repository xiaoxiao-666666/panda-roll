"""probe_706_heap_tail.py — 长期稳态「堆是否有界」的证据探针。

目的：C 段只跑 2000 拍看到 +17.4MB，不足以证明「有界」还是「线性泄漏」。
本探针跑 4000 拍，每 500 拍记一次 tracemalloc 当前值，比较后半段与前半段的
增速（growth ratio）。判据：
    - 后半段（第 2000~4000 拍）净增 ≤ 前半段净增 × 0.5 → 收敛（账本饱和）
    - 且 4000 拍总净增 < 60MB（工程可接受上限）

用法： python probe_706_heap_tail.py [total_ticks]
"""
import sys, os, time, tracemalloc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tenn_runtime import TENNRuntime
import numpy as np


def frame(seed=1):
    rng = np.random.default_rng(seed)
    img = np.zeros((16, 16), dtype=np.float32)
    cy, cx, r = 8, 8, 3
    yy, xx = np.mgrid[0:16, 0:16]
    img[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = 200.0
    img += rng.normal(0, 4, img.shape)
    return img


def wave(freq=320.0, n=256, sr=8000):
    t = np.arange(n) / sr
    return (0.6 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def main():
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    rt = TENNRuntime(scale='small', seed=1)
    f, w = frame(), wave()
    tracemalloc.start()
    base = None
    samples = []
    t0 = time.time()
    for t in range(total):
        on = (t % 5) < 3
        rt.step(vision=f if on else None, audio=w if on else None)
        if t % 500 == 499:
            cur = tracemalloc.get_traced_memory()[0] / 1e6
            if base is None:
                base = cur
            samples.append((t + 1, cur))
            print("t=%5d  heap=%.1fMB  syn=%d  concept=%d  clusters=%d  forgot=%d  %.0fs" %
                  (t + 1, cur, rt.stats()['synapses'], rt.stats()['concepts'],
                   len(rt.inner.core.repr.clusters),
                   getattr(rt.inner.core.repr, 'forgotten_clusters', 0),
                   time.time() - t0),
                  flush=True)

    half = total // 2
    first = [s for s in samples if s[0] <= half]
    second = [s for s in samples if s[0] > half]
    g1 = first[-1][1] - samples[0][1]
    g2 = second[-1][1] - second[0][1]
    total_g = samples[-1][1] - samples[0][1]
    print("\n前半段(%d~%d) 净增 %.1fMB；后半段(%d~%d) 净增 %.1fMB；总净增 %.1fMB" %
          (samples[0][0], half, g1, half, total, g2, total_g))
    ok_ratio = g2 <= max(0.5, g1 * 0.5)
    ok_abs = total_g < 60.0
    print("[%s] 增速收敛（后半段 ≤ 前半段×0.5） g2=%.1f g1=%.1f" %
          ("PASS" if ok_ratio else "FAIL", g2, g1))
    print("[%s] 4000 拍总净增 < 60MB  total=%.1fMB" %
          ("PASS" if ok_abs else "FAIL", total_g))


if __name__ == '__main__':
    main()
