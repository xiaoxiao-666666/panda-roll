# -*- coding: utf-8 -*-
"""#728 跳过覆盖层的未用兴奋缓冲：逐拍等价与全课程性能。"""
import copy
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import probe_709_concept_capacity as P
BASE = os.path.dirname(os.path.abspath(__file__))


def make(n, flag, tag):
    m = P.make(512, 'unused_buffer_%s_%d' % (tag, n), 1, True, 2)
    m.model.core.repr.cluster_label_index = True
    m.model.core.repr.cluster_active_recruit = True
    m.model.concept.maintenance_index = True
    m.model.concept.trace_link_index = True
    m.model.concept.successor_node_index = True
    m.anchor_graph.candidate_index = True
    m.model.core.flow.skip_unused_exc_buffer = flag
    return m


def train(m, n, ticks=False):
    objs = P.build_objects(m, n)
    t = 0
    states = []
    t0 = time.time()
    for ob in objs:
        fr = P.shape_frame(ob['shape'], ob['color'])
        for k in range(P.T_TRAIN):
            ext = {'vision': fr}
            if k % 3 == 0:
                ext['text'] = ob['word']
            m.step(t, ext, credit=0)
            if ticks:
                states.append((tuple(m.model.core.flow.layer_fire_counts),
                               tuple((n.v_quiet, n.v_exc, n.g_inh, n.trace, n.theta,
                                      n.refrac, n.state, n.spike, n.last_spike_step)
                                     for n in m.model.core.neurons)))
            t += 1
    secs = time.time() - t0
    return t, secs, states


def snapshot(m):
    core = m.model.core
    return {
        'concepts': {cid: (P.identity_of(oc), oc.get('status'), oc.get('active'),
                           copy.deepcopy(oc.get('attrs')), tuple(sorted(oc.get('cluster_ids') or ())))
                     for cid, oc in m.contract.concepts().items()},
        'links': {k: (v['w'], v['trace'], v['last_active'])
                  for k, v in m.model.plasticity.concept_links.items()},
        'records': copy.deepcopy(core.flow.records),
        'neurons': tuple((n.v_quiet, n.v_exc, n.g_inh, n.trace, n.theta, n.refrac,
                          n.state, n.spike, n.v_at_spike, n.last_spike_step,
                          tuple(n.history), tuple(n.spike_times)) for n in core.neurons),
        'synapses': tuple((s.pre, s.post, s.w, s.delay, s.stype, s.born,
                           s.last_active, s.silent_count, tuple(s.queue))
                          for s in core.topo.registry),
        'clusters': len(core.clusters()),
    }


def unit():
    a, b = make(24, False, 'old'), make(24, True, 'new')
    ta, _, sa = train(a, 24, True)
    tb, _, sb = train(b, 24, True)
    if ta != tb or sa != sb:
        for i, (x, y) in enumerate(zip(sa, sb)):
            if x != y:
                raise AssertionError('逐拍分歧 tick=%d' % i)
        raise AssertionError('逐拍长度分歧')
    aa, bb = snapshot(a), snapshot(b)
    if aa != bb:
        raise AssertionError('末态分歧 %s' % [k for k in aa if aa[k] != bb[k]])
    print('[A] 24 身份 %d 拍：逐拍六层发放数+全部三态神经元状态及末态突触/记录完全等价 PASS' % ta, flush=True)


def one(n, flag):
    m = make(n, flag, 'new' if flag else 'old')
    t, secs, _ = train(m, n)
    r = snapshot(m)
    r.update(secs=secs, ms=1000 * secs / max(1, t), ticks=t)
    return r


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'unit'
    if mode == 'unit':
        unit()
    else:
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 128
        r = one(n, mode == 'new')
        with open(os.path.join(BASE, 'outputs', 'unused_buffer_%s_%d.pkl' % (mode, n)), 'wb') as f:
            pickle.dump(r, f)
        print({k: r[k] for k in ('secs', 'ms', 'ticks', 'clusters')},
              'concepts', len(r['concepts']), 'synapses', len(r['synapses']), flush=True)
