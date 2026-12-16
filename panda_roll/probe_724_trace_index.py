# -*- coding: utf-8 -*-
"""#724 资格迹连接键倒排：同拍语义、结构变更与真实课程等价/性能。"""
import copy
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import probe_709_concept_capacity as P


def one(n, flag):
    m = P.make(512, 'trace_idx_%d_%s' % (n, 'new' if flag else 'old'), 1, True, 2)
    m.model.core.repr.cluster_label_index = True
    m.model.core.repr.cluster_active_recruit = True
    m.model.concept.maintenance_index = True
    m.model.concept.trace_link_index = flag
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
    state = {cid: (P.identity_of(oc), oc.get('status'), oc.get('active'),
                   copy.deepcopy(oc.get('attrs')), copy.deepcopy(oc.get('relations')),
                   tuple(sorted(oc.get('cluster_ids') or ())))
             for cid, oc in m.contract.concepts().items()}
    links = {k: (v['w'], v['trace'], v['last_active'])
             for k, v in m.model.plasticity.concept_links.items()}
    return {'secs': secs, 'ms': 1000 * secs / max(1, t), 'state': state,
            'links': links, 'syn': m.model.core.synapse_count(),
            'clusters': len(m.model.core.clusters()),
            'adapt': (m.model.concept.adapt_thr, m.model.concept.fam_cov,
                      m.model.concept.fam_trace),
            'index_builds': m.model.concept.trace_index_builds,
            'key_reads': m.model.concept.trace_key_reads}


def unit():
    # 同拍内：先建目录 → 改已有连接的迹 → 新增另一个概念的连接。
    # 旧/新都必须读到修改后的迹和新增连接，防止缓存把事件时间冻结。
    m = P.make(64, 'trace_idx_unit', 1, False, 1)
    a = m.model.concept
    b = copy.copy(a)
    fp1 = copy.deepcopy(m.model.plasticity)
    fp2 = copy.deepcopy(m.model.plasticity)
    for fp in (fp1, fp2):
        fp.concept_links = {(0, 10): {'w': .2, 'trace': .2, 'last_active': 0},
                            (0, 11): {'w': .2, 'trace': .4, 'last_active': 0},
                            (1, 10): {'w': .2, 'trace': 1.2, 'last_active': 0},
                            (2, 10): {'w': .2, 'trace': .6, 'last_active': 0}}
        fp.concept_links_rev = 4
        fp.trace_max = 2.0
        fp.t = 7
    for cm, fp, flag in ((a, fp1, False), (b, fp2, True)):
        cm._fp = fp
        cm.t = 7
        cm.trace_link_index = flag
        cm._tr_cache = {}
        cm._tr_cache_t = -1
        cm._tr_key_cache = {}
        cm._tr_key_cache_t = -1
        cm._tr_key_cache_rev = -1
    assert a._trace_persistence(0) == b._trace_persistence(0)
    # 目录已经建立，但 cid=1 尚未首次读取；修改迹后两边须读同一个新值。
    fp1.concept_links[(1, 10)]['trace'] = 1.6
    fp2.concept_links[(1, 10)]['trace'] = 1.6
    assert a._trace_persistence(1) == b._trace_persistence(1) == 0.8
    # cid=2 也未首次读取；新增键后旧全扫和新版本索引都必须包含它。
    for fp in (fp1, fp2):
        fp.concept_links[(2, 11)] = {'w': .2, 'trace': 1.0, 'last_active': 7}
        fp.concept_links_rev += 1
    assert a._trace_persistence(2) == b._trace_persistence(2) == 0.4
    # 删除键也一样。
    for fp in (fp1, fp2):
        del fp.concept_links[(2, 10)]
        fp.concept_links_rev += 1
    # cid=3 没缓存过旧值，用一个新键验证删除后的目录。
    for fp in (fp1, fp2):
        fp.concept_links[(3, 10)] = {'w': .2, 'trace': .5, 'last_active': 7}
        fp.concept_links_rev += 1
        del fp.concept_links[(3, 10)]
        fp.concept_links_rev += 1
    assert a._trace_persistence(3) == b._trace_persistence(3) == 0.0
    print('[A] 同拍修改迹/新增/删除连接的旧新读取完全一致 PASS', flush=True)


def perf(n):
    old = one(n, False)
    print('[old] %.2fs %.2fms/拍 概念=%d builds=%d' %
          (old['secs'], old['ms'], len(old['state']), old['index_builds']), flush=True)
    new = one(n, True)
    print('[new] %.2fs %.2fms/拍 概念=%d builds=%d key_reads=%d' %
          (new['secs'], new['ms'], len(new['state']), new['index_builds'], new['key_reads']), flush=True)
    same = all(old[k] == new[k] for k in ('state', 'links', 'syn', 'clusters', 'adapt'))
    print('[B] 全状态/全部连接迹/自适应阈一致=%s；端到端加速=%.2fx' %
          (same, old['secs'] / new['secs']), flush=True)
    if not same:
        for k in ('state', 'links', 'syn', 'clusters', 'adapt'):
            if old[k] != new[k]:
                print('DIFF', k, flush=True)
        raise AssertionError('资格迹索引改变模型状态')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'unit'
    if mode == 'unit':
        unit()
    elif mode in ('old', 'new'):
        import pickle
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 128
        r = one(n, mode == 'new')
        with open(os.path.join(BASE := os.path.dirname(os.path.abspath(__file__)),
                               'outputs', 'trace_%s_%d.pkl' % (mode, n)), 'wb') as f:
            pickle.dump(r, f)
        print({k: v for k, v in r.items() if k not in ('state', 'links')},
              'concepts', len(r['state']), 'links', len(r['links']), flush=True)
    else:
        perf(int(sys.argv[2]) if len(sys.argv) > 2 else 128)
