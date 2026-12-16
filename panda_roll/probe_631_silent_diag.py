# -*- coding: utf-8 -*-
"""probe_631_silent_diag.py —— 静默侧漏未触发根因：后继集/QUIET 迹分布只读核查。"""
import sys, os, io, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_631'),
               scale_name='small', core_overrides={'ts_enabled': False})
with contextlib.redirect_stdout(io.StringIO()):
    c.run(rounds=1)
m = c.model
core = m.contract.core()
cm = m.contract.concept_mgr()
concepts = m.contract.concepts()

print('core.neurons type:', type(core.neurons).__name__, 'len=', len(core.neurons))
# QUIET 神经元 trace 分布
try:
    from neuron import STATE_QUIET
except Exception:
    STATE_QUIET = 0
quiet_traces = []
_neurons = core.neurons
_iter = _neurons.items() if isinstance(_neurons, dict) else list(enumerate(_neurons))
for nid, n in _iter:
    if getattr(n, 'state', None) == STATE_QUIET:
        quiet_traces.append(float(getattr(n, 'trace', 0.0)))
print('QUIET neurons:', len(quiet_traces),
      'trace>=0.3:', sum(1 for x in quiet_traces if x >= 0.3),
      'max_trace:', round(max(quiet_traces), 3) if quiet_traces else None)

# 各概念后继集与重叠
succs = {}
for cid, oc in concepts.items():
    try:
        s = cm._successor_set(set(oc['cluster_ids']))
    except Exception as ex:
        s = set()
        print('successor err', cid, ex)
    succs[cid] = s
    print(f'cid={cid} members={len(oc["cluster_ids"])} successor={len(s)}')
cids = list(succs)
for i in range(len(cids)):
    for j in range(i + 1, len(cids)):
        inter = succs[cids[i]] & succs[cids[j]]
        print(f'  succ overlap {cids[i]}&{cids[j]} = {len(inter)}')
