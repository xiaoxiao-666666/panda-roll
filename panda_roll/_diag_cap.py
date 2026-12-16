# -*- coding: utf-8 -*-
"""诊断 709：侧向扇入与逐段耗时（demand 可调）。"""
import sys
import time

sys.path.insert(0, r'..')
import probe_709_concept_capacity as P  # noqa: E402


def main():
    lat = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    l1 = int(sys.argv[2]) if len(sys.argv) > 2 else 96
    demand = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    P.LATERAL_K = lat
    t0 = time.time()
    m = P.make(l1, 'diag_lat%d_l1%d' % (int(lat), l1))
    shapes = P.pick_shapes(8, lambda fr: P.geo_of_shape(m, fr))
    objs = [(sh, col) for sh in shapes for col in range(1, 16)][:demand]
    print('--- lateral=%.1f l1=%d 突触=%d 形状桶=%d init=%.1fs'
          % (lat, l1, m.model.core.synapse_count(),
             len({s[2] for s in shapes}), time.time() - t0))
    t = 0
    last = time.time()
    for i, ((n, d, g), col) in enumerate(objs):
        fr = P.poly_frame(n, d, col)
        for _ in range(P.T_TRAIN):
            m.step(t, {'vision': fr}, credit=0)
            t += 1
        if (i + 1) % 10 == 0:
            now = time.time()
            print('   obj %3d t=%4d 概念=%3d 簇=%3d %.1fms/拍'
                  % (i + 1, t, len(m.contract.concepts()),
                     len(m.model.core.clusters()),
                     1000.0 * (now - last) / (10 * P.T_TRAIN)))
            last = now
    hit = 0
    for (n, d, g), col in objs[:10]:
        fr = P.poly_frame(n, d, col)
        for _ in range(P.T_PROBE):
            m.step(t, {'vision': fr}, credit=0)
            t += 1
        live = sorted(((c, o.get('active', 0.0)) for c, o in m.contract.concepts().items()
                       if o.get('active', 0.0) > 0.05), key=lambda kv: -kv[1])
        if live and P.identity_of(m.contract.concepts()[live[0][0]]) == (g, 'color_%d' % col):
            hit += 1
    print('   复现命中 %d/10 突触=%d 总耗时 %.1fs'
          % (hit, m.model.core.synapse_count(), time.time() - t0))


if __name__ == '__main__':
    main()
