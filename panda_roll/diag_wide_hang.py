# -*- coding: utf-8 -*-
"""宽色域空转诊断：小需求最小复现 + 分阶段计时（看是训练慢还是 probe 卡）。"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import probe_709_concept_capacity as P

m = P.make(128, 'diag_w', 1, True, 2)
print('模型起好', flush=True)
objs = P.build_objects(m, 24)
print('对象 24 个，颜色 1..%d' % max(o['color'] for o in objs), flush=True)
print('color_degraded=%d' % m.model.color_degraded, flush=True)

t = 0
t0 = time.time()
for i, ob in enumerate(objs):
    fr = P.shape_frame(ob['shape'], ob['color'])
    for k in range(P.T_TRAIN):
        ext = {'vision': fr}
        if k % 3 == 0:
            ext['text'] = ob['word']
        m.step(t, ext, credit=0)
        t += 1
    if i % 4 == 3:
        print('  %d/%d 个对象 %.1fs' % (i + 1, len(objs), time.time() - t0), flush=True)
print('训练完 %.1fs' % (time.time() - t0), flush=True)

t1 = time.time()
cs = m.contract.concepts()
print('concepts() %.2fs -> %d 个概念' % (time.time() - t1, len(cs)), flush=True)
print('degraded=%d 簇=%d' % (m.model.color_degraded, len(m.model.core.clusters())), flush=True)
