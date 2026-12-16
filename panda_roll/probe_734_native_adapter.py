# -*- coding: utf-8 -*-
"""probe_734_native_adapter.py — 完整高层只由原生核心供态的端到端验真。"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import TENNGeneralModel
from train_curriculum import FRAME_CIRCLE, LOW, NAMING_BLUE


def run(n=1024, fused=False, silent=80, out_name='native_734_adapter.json', population=None):
    t0 = time.time()
    ov = {
        'native_backend': True, 'native_neurons': int(n),
        'native_fused': bool(fused), 'native_fused_structure': bool(fused),
        'native_structural': True, 'native_drive_rate': 0.0,
        'ts_enabled': False, 'open_color': True,
    }
    if population is not None:
        ov['native_input_population'] = int(population)
    m = TENNGeneralModel(
        out_dir=os.path.join(HERE, 'outputs', 'native_734'),
        seed=734, core_overrides=ov)
    core = m.contract.core()
    l1 = set(core.topo.layer_ids(1))
    rates = []
    for t in range(60):
        m.step(t, {'vision': FRAME_CIRCLE, 'audio': LOW[t % len(LOW)],
                   'text': NAMING_BLUE if t % 12 == 0 else ''}, credit=0)
        fired = core.l1_fired_last()
        assert fired <= l1, 'L1 集合不是原生层成员'
        rates.append(len(fired) / float(len(l1)))
        if t % 10 == 9:
            print('online', t + 1, 'l1', round(rates[-1], 5),
                  'clusters', len(core.clusters()), 'concepts', len(m.contract.concepts()),
                  'grown', core.native.total_grown, flush=True)
    concepts = m.contract.concepts()
    concept_rows = []
    successor_nonempty = 0
    for cid, rec in concepts.items():
        members = set(rec.get('cluster_ids', set()))
        assert members <= l1, '概念成员不是原生 L1 神经元'
        succ = m.model.concept._successor_set(members)
        successor_nonempty += int(bool(succ))
        concept_rows.append({'cid': int(cid), 'members': len(members),
                             'successors': len(succ), 'attrs': rec.get('attrs', {})})
    event_n = len(core.replay.event_buffer)
    for j in range(int(silent)):
        t = 60 + j
        m.step(t, {}, credit=0)
        if t % 20 == 19:
            print('silent', t + 1, 'clusters', len(core.clusters()),
                  'replay', core.replay.replay_count, 'segments', len(core.replay.segments),
                  flush=True)
    elapsed = time.time() - t0
    result = {
        'backend': type(core).__name__, 'n': int(n), 'fused': bool(fused),
        'input_population': int(core.input_population),
        'layer_sizes': core.native.sizes,
        'l1_rate_mean_online': float(np.mean(rates)),
        'l1_rate_max_online': float(np.max(rates)),
        'clusters': len(core.clusters()), 'bindings': len(core.bindings()),
        'concepts': len(concepts), 'concept_rows': concept_rows,
        'concepts_with_native_successors': successor_nonempty,
        'event_buffer': event_n, 'replay_count': int(core.replay.replay_count),
        'replay_segments': len(core.replay.segments),
        'replay_trace_writes': int(core.replay.replay_trace_writes),
        'replay_l4_fired': int(core.replay.replay_l4_fired),
        'replay_consolidated': int(core.replay.replay_consolidated),
        'grown': int(core.native.total_grown), 'pruned': int(core.native.total_pruned),
        'scaled': int(core.native.total_scaled),
        'elapsed_s': elapsed, 'mean_ms_per_step': elapsed * 1000.0 / (60 + silent),
    }
    result['pass_all'] = bool(
        result['backend'] == 'NativeBaseCore' and result['l1_rate_max_online'] > 0
        and result['clusters'] > 0 and result['concepts'] > 0
        and result['concepts_with_native_successors'] > 0 and event_n > 0)
    path = os.path.join(HERE, 'outputs', out_name)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1024)
    ap.add_argument('--fused', action='store_true')
    ap.add_argument('--silent', type=int, default=80)
    ap.add_argument('--out', default='native_734_adapter.json')
    ap.add_argument('--population', type=int, default=None)
    args = ap.parse_args()
    r = run(args.n, args.fused, args.silent, args.out, args.population)
    if not r['pass_all']:
        raise SystemExit(1)
