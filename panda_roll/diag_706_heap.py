"""diag_706_heap.py — 定位长期稳态堆增长来源（只读诊断，不改模型）。

做法：tracemalloc 起两个快照（第 N1 拍 / 第 N2 拍），compare_to 后按行号归因，
打印增长最多的 15 个分配点。这是把 #706 C 段「堆单调 +22MB/2000 拍」钉到具体行。

用法：
    $env:PYTHONIOENCODING='utf-8'
    python diag_706_heap.py [ticks_a] [ticks_b]
默认 400 / 900（small，混合课程：3 拍有输入 2 拍静默）。
"""
import sys, os, tracemalloc, linecache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tenn_runtime import TENNRuntime


def frame(seed=1):
    import numpy as np
    rng = np.random.default_rng(seed)
    img = np.zeros((16, 16), dtype=np.float32)
    cy, cx, r = 8, 8, 3
    for y in range(16):
        for x in range(16):
            if (y - cy) ** 2 + (x - cx) ** 2 <= r * r:
                img[y, x] = 200.0
    img += rng.normal(0, 4, img.shape)
    return img


def wave(freq=320.0, n=256, sr=8000):
    import numpy as np
    t = np.arange(n) / sr
    return (0.6 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def main():
    a = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    b = int(sys.argv[2]) if len(sys.argv) > 2 else 900
    rt = TENNRuntime(scale='small', seed=1)
    f, w = frame(), wave()

    tracemalloc.start(12)
    for t in range(a):
        on = (t % 5) < 3
        rt.step(vision=f if on else None, audio=w if on else None)
    s1 = tracemalloc.take_snapshot()

    for t in range(a, b):
        on = (t % 5) < 3
        rt.step(vision=f if on else None, audio=w if on else None)
    s2 = tracemalloc.take_snapshot()

    cur, peak = tracemalloc.get_traced_memory()
    print("ticks %d -> %d   current=%.1fMB peak=%.1fMB" % (a, b, cur / 1e6, peak / 1e6))

    stats = s2.compare_to(s1, 'lineno')
    print("\n== top 15 by growth (net) ==")
    for st in stats[:15]:
        fr = st.traceback[0]
        fn = os.path.basename(fr.filename)
        src = (linecache.getline(fr.filename, fr.lineno) or '').strip()[:90]
        print("%+9.2fKB  +%-6d  %s:%d  %s" % (st.size_diff / 1024.0,
                                              st.count_diff, fn, fr.lineno, src))

    # 按模块聚合
    print("\n== by file ==")
    agg = {}
    for st in stats:
        fn = os.path.basename(st.traceback[0].filename)
        agg[fn] = agg.get(fn, 0) + st.size_diff
    for fn, d in sorted(agg.items(), key=lambda x: -x[1])[:10]:
        print("%+10.2fKB  %s" % (d / 1024.0, fn))

    # 直接体检几个可疑账本
    flow = rt.inner.core.flow
    con = rt.concept
    print("\n== ledger sizes ==")
    for name in ('records',):
        v = getattr(flow, name, None)
        if v is not None:
            print("flow.%s = %d" % (name, len(v)))
    for name in ('raw', 'sig', 'concepts', 'replay', '_pitch_hist', 'activity'):
        v = getattr(con, name, None)
        if v is not None and hasattr(v, '__len__'):
            print("concept.%s = %d" % (name, len(v)))
    try:
        print("flow.delayed =", sum(len(q) for q in flow.delayed.values())
              if isinstance(flow.delayed, dict) else len(flow.delayed))
    except Exception as e:
        print("flow.delayed ?", e)


if __name__ == '__main__':
    main()
