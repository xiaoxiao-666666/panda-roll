# -*- coding: utf-8 -*-
"""dbg_identity_test.py —— 只读调试：身份唯一性离线判据为何未命中。"""
import os, sys
from collections import deque
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import base_contract as bc
from base_contract import BaseContract

core = BaseContract(out_dir='outputs/tests').model.core
members = core.topo.layer_ids(1)[:5]
core.repr.l1_window = deque([set(members) for _ in range(4)], maxlen=20)
core.clusters = lambda: {0: {'members': set(members)}}
cm = bc.concept.ConceptFormation(core)
cm.t = 100
cm.step_events = [{'t': 100, 'modality': 'vision', 'intensity': 1.0,
                   'tags': ['circle', 'color_1']}]
sig, raw = cm._signature_of(set(members))
print('sig=', sig, 'raw=', raw)
print('labels=', cm._dominant_labels(sig))
cm.form_concepts()
print('concepts=', list(cm.concepts.keys()))
for cid, oc in cm.concepts.items():
    print(' cid', cid, cm._dominant_labels(oc['sig']), oc['attrs'], oc['raw'])
