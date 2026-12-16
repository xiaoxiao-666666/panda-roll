"""probe_706_ledger_scan.py — 直接枚举全部容器账本，找长期稳态的残余增长源。

不依赖 tracemalloc（它对 3500 拍太慢），而是遍历模型对象图（深度 2）里所有
list / dict / set / deque 属性，在两个时间点各记一次 len，输出长度增长最多的容器。
这样「是哪张表在长」是一句话的结论，不需要猜。

用法： python probe_706_ledger_scan.py [t1] [t2]   默认 1500 3000
"""
import sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tenn_runtime import TENNRuntime
import numpy as np

SKIP_TYPES = (str, bytes)
CONTAINERS = (list, dict, set, frozenset)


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


def walk(root, max_depth=2):
    """→ {path: len} 收集所有容器长度。"""
    out = {}
    seen = set()

    def rec(obj, path, depth):
        if depth > max_depth or id(obj) in seen:
            return
        seen.add(id(obj))
        d = getattr(obj, '__dict__', None)
        if not d:
            return
        for k, v in list(d.items()):
            if isinstance(v, CONTAINERS):
                out[path + '.' + k] = len(v)
                if depth < max_depth:
                    rec(v, path + '.' + k, depth + 1)
            elif not isinstance(v, SKIP_TYPES) and hasattr(v, '__dict__'):
                rec(v, path + '.' + k, depth + 1)

    rec(root, type(root).__name__, 0)
    return out


def main():
    t1 = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    t2 = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    rt = TENNRuntime(scale='small', seed=1)
    f, w = frame(), wave()
    t0 = time.time()
    for t in range(t2):
        on = (t % 5) < 3
        rt.step(vision=f if on else None, audio=w if on else None)
        if t + 1 == t1:
            a = walk(rt.inner)
            print("snapshot@%d  %.0fs" % (t1, time.time() - t0), flush=True)
    b = walk(rt.inner)

    rows = []
    for k in set(a) | set(b):
        da = a.get(k, 0)
        db = b.get(k, 0)
        if db != da:
            rows.append((db - da, k, da, db))
    rows.sort(reverse=True)
    print("\n== 增长最多的容器（%d → %d 拍）==" % (t1, t2))
    for d, k, x, y in rows[:20]:
        print("%+7d   %-70s  %d → %d" % (d, k, x, y))
    print("\n容器总数 %d，净增元素合计 %+d" %
          (len(b), sum(r[0] for r in rows)))
    print("用时 %.0fs" % (time.time() - t0))


if __name__ == '__main__':
    main()
