# -*- coding: utf-8 -*-
"""诊断 709c：L1 发放模式是否真的区分形状/颜色。"""
import sys
import itertools

sys.path.insert(0, r'..')
import probe_709_concept_capacity as P  # noqa: E402

P.LATERAL_K = 10.0
m = P.make(96, 'diag_rep')
shapes = P.pick_shapes(8, lambda fr: P.geo_of_shape(m, fr))
print('形状桶', [s[2] for s in shapes])

t = 0


def train(frames, ticks=10):
    global t
    for fr in frames:
        for _ in range(ticks):
            m.step(t, {'vision': fr}, credit=0)
            t += 1


def pat(fr, ticks=3):
    global t
    acc = {}
    for _ in range(ticks):
        m.step(t, {'vision': fr}, credit=0)
        t += 1
        for n in m.model.core.l1_fired_last():
            acc[n] = acc.get(n, 0) + 1
    return frozenset(acc)


def jac(a, b):
    return len(a & b) / float(max(1, len(a | b)))


# 第一组：同色不同形
A = [(n, d, c) for (n, d, g), c in [((s[0], s[1], s[2]), 3) for s in shapes]]
frames_a = [P.poly_frame(n, d, c) for n, d, c in A]
train(frames_a)
pa = [pat(P.poly_frame(n, d, c)) for n, d, c in A]
print('同色不同形 fireset 大小', [len(x) for x in pa])
print('  两两 Jaccard 均值 %.2f 最大 %.2f'
      % (sum(jac(x, y) for x, y in itertools.combinations(pa, 2)) /
         max(1, len(list(itertools.combinations(pa, 2)))),
         max(jac(x, y) for x, y in itertools.combinations(pa, 2))))

# 第二组：同形不同色
frames_b = [P.poly_frame(shapes[0][0], shapes[0][1], c) for c in range(1, 13)]
train(frames_b)
pb = [pat(P.poly_frame(shapes[0][0], shapes[0][1], c)) for c in range(1, 13)]
print('同形不同色 fireset 大小', [len(x) for x in pb])
print('  两两 Jaccard 均值 %.2f 最大 %.2f  不同fireset数 %d/12'
      % (sum(jac(x, y) for x, y in itertools.combinations(pb, 2)) /
         max(1, len(list(itertools.combinations(pb, 2)))),
         max(jac(x, y) for x, y in itertools.combinations(pb, 2)),
         len({tuple(sorted(x)) for x in pb})))
print('簇数', len(m.model.core.clusters()), '概念', len(m.contract.concepts()))
