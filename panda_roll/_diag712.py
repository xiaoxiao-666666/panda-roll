# -*- coding: utf-8 -*-
import os, sys, time
sys.path.insert(0, r'..')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import probe_712_chain as P

m = P.make('diag', 1)
t = 0
for idx in range(8):
    t = P.feed_obj(m, t, idx, 12)
print('concepts after establish:', len(m.contract.concepts()))
for _ in range(3):
    for idx in range(8):
        t = P.feed_obj(m, t, idx, 8)
mgr = m.contract.concept_mgr()
cids = [P.cid_of(m, *P.OBJS[i]) for i in range(8)]
print('cids:', cids)
print('live:', sorted(mgr.concepts))
succ = mgr.succ
tot = sum(1 for a, r in succ.items() for b, w in r.items() if w >= P.W)
print('edges>=W:', tot, 'rows:', len(succ))
for a, r in sorted(succ.items()):
    print(' ', a, {b: round(w, 2) for b, w in sorted(r.items()) if w >= 0.05})
print('path from first:', P.walk(succ, cids[0], steps=8))
print('attrs sample:', [mgr.concepts.get(c, {}).get('attrs') for c in cids[:3]])
