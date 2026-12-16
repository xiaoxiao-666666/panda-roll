# -*- coding: utf-8 -*-
"""#726 锚点同源候选索引：逐拍归并等价与性能。"""
import copy
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import probe_709_concept_capacity as P


def make(n, tag, flag):
    m = P.make(512, 'anchor_idx_%s_%d' % (tag, n), 1, True, 2)
    m.model.core.repr.cluster_label_index = True
    m.model.core.repr.cluster_active_recruit = True
    m.model.concept.maintenance_index = True
    m.model.concept.trace_link_index = True
    m.anchor_graph.candidate_index = flag
    return m


def anchors(m):
    ag = m.anchor_graph
    return (copy.deepcopy(ag.anchor_of_cid), copy.deepcopy(ag.anchors),
            copy.deepcopy(ag.merge_log))


def unit():
    a = make(24, 'unit_old', False)
    b = make(24, 'unit_new', True)
    oa, ob = P.build_objects(a, 24), P.build_objects(b, 24)
    t = 0
    for xa, xb in zip(oa, ob):
        fa, fb = P.shape_frame(xa['shape'], xa['color']), P.shape_frame(xb['shape'], xb['color'])
        for k in range(P.T_TRAIN):
            ea, eb = {'vision': fa}, {'vision': fb}
            if k % 3 == 0:
                ea['text'], eb['text'] = xa['word'], xb['word']
            a.step(t, ea, credit=0)
            b.step(t, eb, credit=0)
            if anchors(a) != anchors(b):
                raise AssertionError('锚点逐拍分歧 t=%d' % t)
            t += 1
    print('[A] 24 身份逐拍 anchor_of/anchors/pathways/merge_log 完全等价 PASS；'
          '末拍候选 old/new=%d/%d' %
          (a.anchor_graph.last_pair_candidates, b.anchor_graph.last_pair_candidates), flush=True)


def one(n, flag):
    m = make(n, 'new' if flag else 'old', flag)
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
    return {'secs': secs, 'ms': 1000 * secs / max(1, t), 'anchors': anchors(m),
            'concepts': concepts, 'links': links, 'syn': m.model.core.synapse_count(),
            'clusters': len(m.model.core.clusters()),
            'pair_candidates': m.anchor_graph.last_pair_candidates}


def perf(n):
    old = one(n, False)
    print('[old] %.2fs %.2fms/拍 anchors=%d candidates=%d' %
          (old['secs'], old['ms'], len(old['anchors'][1]), old['pair_candidates']), flush=True)
    new = one(n, True)
    print('[new] %.2fs %.2fms/拍 anchors=%d candidates=%d' %
          (new['secs'], new['ms'], len(new['anchors'][1]), new['pair_candidates']), flush=True)
    keys = ('anchors', 'concepts', 'links', 'syn', 'clusters')
    same = all(old[k] == new[k] for k in keys)
    print('[B] 全状态等价=%s；端到端加速=%.2fx' % (same, old['secs'] / new['secs']), flush=True)
    if not same:
        for k in keys:
            if old[k] != new[k]:
                print('DIFF', k, flush=True)
        raise AssertionError('锚点候选索引改变模型状态')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'unit'
    if mode == 'unit':
        unit()
    elif mode in ('old', 'new'):
        import pickle
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 128
        r = one(n, mode == 'new')
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs',
                            'anchor_%s_%d.pkl' % (mode, n))
        with open(path, 'wb') as f:
            pickle.dump(r, f)
        print({k: v for k, v in r.items() if k not in ('anchors', 'concepts', 'links')}, flush=True)
    else:
        perf(int(sys.argv[2]) if len(sys.argv) > 2 else 64)
