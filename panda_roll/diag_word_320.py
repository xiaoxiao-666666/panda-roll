# -*- coding: utf-8 -*-
"""diag_word_320.py —— 320 词规模"看词说形状"为何掉到 58%：只读分档压实。

对每个词，列出所有含该词（sig 或 raw）的概念及其身份、sig 值、raw 值，
再对比 translate 的结果，把失败分成：
  NONE   词在所有概念的 sig 里都没有 → 词被闸剔除/从未绑上
  WRONG  只有错身份概念含该词
  TIE    对身份与错身份都含该词，translate 选了错的（排序/证据量问题）
  RIGHT  正确
同时统计每个词被多少个概念含（污染度）与 sig 值相对大小。

用法：python diag_word_320.py <n> <banks> [seed] [l1] [align]
"""
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import probe_709_concept_capacity as P

n = int(sys.argv[1]) if len(sys.argv) > 1 else 320
banks = int(sys.argv[2]) if len(sys.argv) > 2 else 3
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
l1 = int(sys.argv[4]) if len(sys.argv) > 4 else 512
align = (len(sys.argv) <= 5) or (sys.argv[5] == '1')

t0 = time.time()
m = P.make(l1, 'diagw_%d_b%d_s%d_a%d' % (n, banks, seed, 1 if align else 0),
           seed, banks > 1, banks)
m.model.concept.text_align = align
objs = P.build_objects(m, n)
print('[起] n=%d banks=%d l1=%d align=%s 神经元=%d'
      % (n, banks, l1, align, m.model.core.topo.total_neurons), flush=True)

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
        print('  %3d/%d obj %.1fs 簇=%d  %.1fms/拍'
              % (i + 1, n, el, len(m.model.core.clusters()),
                 1000.0 * el / (32 * P.T_TRAIN)), flush=True)

cs = m.contract.concepts()
print('[训练完] %.1fs 概念=%d 簇=%d' % (time.time() - t0, len(cs),
                                      len(m.model.core.clusters())), flush=True)
# 保留训练后的真实事件/突触状态；后续只读诊断或修复对照可从此快照继续，
# 不必每改一处账本判据就重跑整段课程。快照不是统计表征导出。
snap = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs',
                    'diag_word_%d_b%d_a%d.pkl' % (n, banks, 1 if align else 0))
with open(snap, 'wb') as f:
    pickle.dump({'model': m, 'objects': objs, 'n': n, 'banks': banks,
                 'l1': l1, 'align': align, 'tick': t}, f,
                protocol=pickle.HIGHEST_PROTOCOL)
print('[快照] %s' % snap, flush=True)

rows = []
for ob in objs:
    word = ob['word']
    want = (ob['geo'], 'color_%d' % ob['color'])
    cands = []
    for cid, oc in cs.items():
        s = (oc.get('sig') or {}).get('text', {}).get(word, 0.0)
        r = (oc.get('raw') or {}).get('text', {}).get(word, 0.0)
        if s > 0 or r > 0:
            cands.append({'cid': cid, 'id': list(P.identity_of(oc)),
                          'sig': round(float(s), 4), 'raw': round(float(r), 4)})
    v, cid, sc = m.xm.translate('text', word, 'shape')
    right = [c for c in cands if tuple(c['id']) == (want[0], want[1])]
    if v == ob['geo']:
        bucket = 'RIGHT'
    elif not cands:
        bucket = 'NONE'
    elif not right:
        bucket = 'WRONG'
    else:
        bucket = 'TIE'
    rows.append({'w': word, 'want': [want[0], want[1]], 'pred': v,
                 'pred_cid': cid, 'pred_sc': round(float(sc), 4),
                 'n_cands': len(cands), 'bucket': bucket, 'cands': cands[:5]})

from collections import Counter  # noqa: E402
cnt = Counter(r['bucket'] for r in rows)
print('\n[分档]', dict(cnt), flush=True)
print('[污染] 每词候选数分布:',
      dict(Counter(min(r['n_cands'], 6) for r in rows)), flush=True)

# 失败样本细看
for b in ('NONE', 'WRONG', 'TIE'):
    samp = [r for r in rows if r['bucket'] == b][:5]
    if not samp:
        continue
    print('\n== %s 样本 ==' % b, flush=True)
    for r in samp:
        print('  %s want=%s pred=%s n=%d' % (r['w'], r['want'], r['pred'],
                                            r['n_cands']), flush=True)
        for c in r['cands']:
            print('     cid=%s id=%s sig=%.4f raw=%.4f'
                  % (c['cid'], c['id'], c['sig'], c['raw']), flush=True)

n_words = sum(1 for oc in cs.values() if (oc.get('sig') or {}).get('text'))
print('\n[概念] 带 text 签名的概念=%d / %d' % (n_words, len(cs)), flush=True)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs',
                   'diag_word_%d_b%d_a%d.json' % (n, banks, 1 if align else 0))
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, 'w', encoding='utf-8') as f:
    json.dump({'n': n, 'banks': banks, 'l1': l1, 'align': align,
               'buckets': dict(cnt), 'rows': rows}, f, ensure_ascii=False)
print('[存] %s  总 %.1fs' % (out, time.time() - t0), flush=True)