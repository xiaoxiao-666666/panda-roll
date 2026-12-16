# -*- coding: utf-8 -*-
"""#727 单神经元后继缓存：320 快照集合等价 + 128 全课程性能。"""
import copy
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import probe_709_concept_capacity as P
BASE = os.path.dirname(os.path.abspath(__file__))


def clone(cm, flag):
    x = copy.copy(cm)
    x.successor_node_index = flag
    x._succ_cache = {}
    x._succ_node_cache = {}
    x._succ_cache_ver = -1
    x._sl_ids = None
    x.successor_node_computes = 0
    return x


def unit():
    with open(os.path.join(BASE, 'outputs', 'scale_512_320_b3_final.pkl'), 'rb') as f:
        base = pickle.load(f)['model'].model.concept
    old, new = clone(base, False), clone(base, True)
    sets = [set(oc['cluster_ids']) for oc in base.concepts.values()]
    # 再加入成员组合，覆盖共享一部分而非整簇相同的情况。
    seeds = [s for s in sets if s]
    for i in range(0, len(seeds) - 1, 7):
        sets.append(set(list(seeds[i])[:12]) | set(list(seeds[i + 1])[-9:]))
    for i, members in enumerate(sets):
        a, b = old._successor_set(members), new._successor_set(members)
        if a != b:
            raise AssertionError('后继集分歧 i=%d' % i)
    print('[A] 320 快照全部概念簇+共享子组合后继集完全等价 PASS；组数=%d 单点计算=%d'
          % (len(sets), new.successor_node_computes), flush=True)


def one(n, flag):
    m = P.make(512, 'succ_node_%d_%s' % (n, 'new' if flag else 'old'), 1, True, 2)
    m.model.core.repr.cluster_label_index = True
    m.model.core.repr.cluster_active_recruit = True
    m.model.concept.maintenance_index = True
    m.model.concept.trace_link_index = True
    m.model.concept.successor_node_index = flag
    m.anchor_graph.candidate_index = True
    objs = P.build_objects(m, n)
    t = 0
    t0 = time.time()
    for ob in objs:
        fr = P.shape_frame(ob['shape'], ob['color'])
        for k in range(P.T_TRAIN):
            ext = {'vision': fr}
            if k % 3 == 0:
                ext['text'] = ob['word']
            m.step(t, ext, credit=0)
            t += 1
    secs = time.time() - t0
    concepts = {cid: (P.identity_of(oc), oc.get('status'), oc.get('active'),
                      copy.deepcopy(oc.get('attrs')), tuple(sorted(oc.get('cluster_ids') or ())))
                for cid, oc in m.contract.concepts().items()}
    links = {k: (v['w'], v['trace'], v['last_active'])
             for k, v in m.model.plasticity.concept_links.items()}
    return {'secs': secs, 'ms': 1000 * secs / max(1, t), 'concepts': concepts,
            'links': links, 'syn': m.model.core.synapse_count(),
            'clusters': len(m.model.core.clusters()),
            'node_computes': m.model.concept.successor_node_computes}


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'unit'
    if mode == 'unit':
        unit()
    else:
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 128
        r = one(n, mode == 'new')
        with open(os.path.join(BASE, 'outputs', 'succ_%s_%d.pkl' % (mode, n)), 'wb') as f:
            pickle.dump(r, f)
        print({k: v for k, v in r.items() if k not in ('concepts', 'links')},
              'concepts', len(r['concepts']), flush=True)
