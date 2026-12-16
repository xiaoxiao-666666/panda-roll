# -*- coding: utf-8 -*-
"""扩需求点：带进度与分阶段计时的容量采集（解决 709 无中间输出看不见卡在哪）。

用法：python diag_wide_scale.py <l1> <n> <banks>
每 32 个对象打印一次：已喂对象 / 累计突触 / 簇数 / 当前每拍耗时（近 32 拍均值）。
训练完先打 concepts() 耗时，再跑复现检测（每个身份 3 拍，统计新增概念 = 串）。
"""
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import probe_709_concept_capacity as P

l1 = int(sys.argv[1]) if len(sys.argv) > 1 else 512
n = int(sys.argv[2]) if len(sys.argv) > 2 else 192
banks = int(sys.argv[3]) if len(sys.argv) > 3 else 2
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
wtxt = len(sys.argv) > 5 and sys.argv[5] == '1'
talign = len(sys.argv) > 6 and sys.argv[6] == '1'

t0 = time.time()
m = P.make(l1, 'diag_s_%d_%d_b%d%s%s' % (l1, n, banks, '_t' if wtxt else '',
                                          '_a' if talign else ''),
           seed, banks > 1, banks, wtxt)
if talign:
    m.model.concept.text_align = True
objs = P.build_objects(m, n)
syn0 = m.model.core.synapse_count()
print('[起] L1=%d N=%d banks=%d 神经元=%d 突触0=%d init %.1fs'
      % (l1, n, banks, m.model.core.topo.total_neurons, syn0, time.time() - t0), flush=True)

t = 0
last = time.time()
for i, ob in enumerate(objs):
    fr = P.shape_frame(ob['shape'], ob['color'])
    for k in range(P.T_TRAIN):
        ext = {'vision': fr}
        if k % 3 == 0:
            ext['text'] = ob['word']
        m.step(t, ext, credit=0)
        t += 1
    if (i + 1) % 32 == 0:
        el = time.time() - last
        last = time.time()
        print('  %3d/%d  obj %.1fs  syn=%d  clu=%d  %.1fms/拍  deg=%d'
              % (i + 1, n, el, m.model.core.synapse_count(),
                 len(m.model.core.clusters()), 1000.0 * el / (32 * P.T_TRAIN),
                 m.model.color_degraded), flush=True)

train_s = time.time() - t0
print('[训练完] %.1fs 突触=%d 簇=%d deg=%d'
      % (train_s, m.model.core.synapse_count(), len(m.model.core.clusters()),
         m.model.color_degraded), flush=True)

t1 = time.time()
cs = m.contract.concepts()
print('[concepts] %.2fs -> %d' % (time.time() - t1, len(cs)), flush=True)

idmap = {}
for cid, oc in cs.items():
    idmap.setdefault(P.identity_of(oc), []).append(cid)
formed = sum(1 for oc in cs.values() if P.identity_of(oc)[0] is not None)
uniq = len([k for k in idmap if k[0] is not None and k[1] is not None])
dup = sum(max(0, len(v) - 1) for k, v in idmap.items()
          if k[0] is not None and k[1] is not None)
print('[身份] 概念=%d 唯一=%d 重复=%d 簇=%d (%.1f簇/概念)'
      % (formed, uniq, dup, len(m.model.core.clusters()),
         len(m.model.core.clusters()) / float(max(1, formed))), flush=True)

hit = xtalk = 0
t2 = time.time()
for j, ob in enumerate(objs):
    fr = P.shape_frame(ob['shape'], ob['color'])
    before = set(m.contract.concepts().keys())
    for _ in range(P.T_PROBE):
        m.step(t, {'vision': fr}, credit=0)
        t += 1
    after = m.contract.concepts()
    born = [c for c in after if c not in before]
    want = (ob['geo'], 'color_%d' % ob['color'])
    keep = any(P.identity_of(after[c]) == want for c in after)
    if not born and keep:
        hit += 1
    if born:
        xtalk += 1
    if (j + 1) % 32 == 0:
        print('  复现 %3d/%d  命中=%d 串=%d %.1fs'
              % (j + 1, n, hit, xtalk, time.time() - t2), flush=True)

w_hit = 0
for ob in objs:
    v, cid, sc = m.xm.translate('text', ob['word'], 'shape')
    if v == ob['geo']:
        w_hit += 1

print('\n[结果] L1=%d N=%d banks=%d | 概念=%d 唯一=%d 重复=%d 簇=%d | '
      '复现命中=%d(%.0f%%) 串=%d(%.0f%%) 词=%d(%.0f%%) | 总 %.1fs'
      % (l1, n, banks, formed, uniq, dup, len(m.model.core.clusters()),
         hit, 100.0 * hit / n, xtalk, 100.0 * xtalk / n,
         w_hit, 100.0 * w_hit / n, time.time() - t0), flush=True)

snap = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs',
                    'scale_%d_%d_b%d_final.pkl' % (l1, n, banks))
with open(snap, 'wb') as f:
    pickle.dump({'model': m, 'objects': objs, 'tick': t,
                 'metrics': {'concepts': formed, 'unique': uniq, 'duplicate': dup,
                             'reproduction_hit': hit, 'xtalk': xtalk,
                             'word_hit': w_hit}}, f,
                protocol=pickle.HIGHEST_PROTOCOL)
print('[快照] %s' % snap, flush=True)
