# -*- coding: utf-8 -*-
"""诊断 709b：找逐拍耗时热点。"""
import sys
import cProfile
import pstats

sys.path.insert(0, r'..')
import probe_709_concept_capacity as P  # noqa: E402

P.LATERAL_K = 10.0
m = P.make(96, 'diag_prof')
shapes = P.pick_shapes(8, lambda fr: P.geo_of_shape(m, fr))
objs = [(sh, col) for sh in shapes for col in range(1, 16)][:60]
frames = [P.poly_frame(n, d, c) for (n, d, g), c in objs]
t = 0
for fr in frames:
    for _ in range(P.T_TRAIN):
        m.step(t, {'vision': fr}, credit=0)
        t += 1

pr = cProfile.Profile()
pr.enable()
for fr in frames[:10]:
    for _ in range(P.T_TRAIN):
        m.step(t, {'vision': fr}, credit=0)
        t += 1
pr.disable()
st = pstats.Stats(pr)
st.sort_stats('cumulative').print_stats(18)
