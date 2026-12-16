# -*- coding: utf-8 -*-
"""诊断 709d：2048 宽度的逐拍热点。"""
import sys
import cProfile
import pstats

sys.path.insert(0, r'..')
import probe_709_concept_capacity as P  # noqa: E402

l1 = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
m = P.make(l1, 'diag_prof%d' % l1)
objs = P.build_objects(m, 24)
t = 0
for ob in objs:
    fr = P.shape_frame(ob['shape'], ob['color'])
    for _ in range(6):
        m.step(t, {'vision': fr, 'text': ob['word']} if t % 3 == 0 else {'vision': fr},
               credit=0)
        t += 1
pr = cProfile.Profile()
pr.enable()
for ob in objs[:6]:
    fr = P.shape_frame(ob['shape'], ob['color'])
    for _ in range(6):
        m.step(t, {'vision': fr}, credit=0)
        t += 1
pr.disable()
pstats.Stats(pr).sort_stats('tottime').print_stats(14)
