# -*- coding: utf-8 -*-
"""#725 静默侧漏事件倒排：逐拍等价与真实课程性能。"""
import copy
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import probe_709_concept_capacity as P


def make(n, tag, flag):
    m = P.make(512, 'silent_idx_%s_%d' % (tag, n), 1, True, 2)
    m.model.core.repr.cluster_label_index = True
    m.model.core.repr.cluster_active_recruit = True
    m.model.concept.maintenance_index = True
    m.model.concept.trace_link_index = True
    m.silent_leak.event_index = flag
    return m


def latent(m):
    return {k: (v['strength'], v['last_pre']) for k, v in m.silent_leak.latent.items()}


def unit():
    a = make(24, 'unit_old', False)
    b = make(24, 'unit_new', True)
    objs_a = P.build_objects(a, 24)
    objs_b = P.build_objects(b, 24)
    assert [(x['shape'], x['color'], x['word']) for x in objs_a] == \
           [(x['shape'], x['color'], x['word']) for x in objs_b]
    t = 0
    for ob_a, ob_b in zip(objs_a, objs_b):
        fa = P.shape_frame(ob_a['shape'], ob_a['color'])
        fb = P.shape_frame(ob_b['shape'], ob_b['color'])
        for k in range(P.T_TRAIN):
            ea = {'vision': fa}
            eb = {'vision': fb}
            if k % 3 == 0:
                ea['text'] = ob_a['word']
                eb['text'] = ob_b['word']
            a.step(t, ea, credit=0)
            b.step(t, eb, credit=0)
            if latent(a) != latent(b) or a.silent_leak.promote_log != b.silent_leak.promote_log:
                raise AssertionError('静默侧漏逐拍分歧 t=%d old=%s new=%s' %
                                     (t, latent(a), latent(b)))
            t += 1
    print('[A] 24 身份全课程逐拍 latent/strength/last_pre/promote_log 等价 PASS；'
          '末拍候选 old/new=%d/%d' %
          (a.silent_leak.last_pair_candidates, b.silent_leak.last_pair_candidates), flush=True)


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
    return {'secs': secs, 'ms': 1000 * secs / max(1, t), 'latent': latent(m),
            'promoted': copy.deepcopy(m.silent_leak.promote_log),
            'concepts': concepts, 'links': links, 'syn': m.model.core.synapse_count(),
            'clusters': len(m.model.core.clusters()),
            'pair_candidates': m.silent_leak.last_pair_candidates}


def perf(n):
    old = one(n, False)
    print('[old] %.2fs %.2fms/拍 latent=%d candidates=%d' %
          (old['secs'], old['ms'], len(old['latent']), old['pair_candidates']), flush=True)
    new = one(n, True)
    print('[new] %.2fs %.2fms/拍 latent=%d candidates=%d' %
          (new['secs'], new['ms'], len(new['latent']), new['pair_candidates']), flush=True)
    keys = ('latent', 'promoted', 'concepts', 'links', 'syn', 'clusters')
    same = all(old[k] == new[k] for k in keys)
    print('[B] 全状态等价=%s；端到端加速=%.2fx' % (same, old['secs'] / new['secs']), flush=True)
    if not same:
        for k in keys:
            if old[k] != new[k]:
                print('DIFF', k, flush=True)
        raise AssertionError('静默侧漏索引改变模型状态')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'unit'
    if mode == 'unit':
        unit()
    elif mode in ('old', 'new'):
        import pickle
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 128
        r = one(n, mode == 'new')
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs',
                            'silent_%s_%d.pkl' % (mode, n))
        with open(path, 'wb') as f:
            pickle.dump(r, f)
        print({k: v for k, v in r.items() if k not in ('concepts', 'links', 'promoted')}, flush=True)
    else:
        perf(int(sys.argv[2]) if len(sys.argv) > 2 else 64)
