# -*- coding: utf-8 -*-
"""#721 簇标签倒排索引：判定等价 + 真实课程耗时对照。

A：同一随机 L1 脉冲窗，旧全扫与新索引逐拍比对 labeled / 簇成员 / last_seen。
B：同一真实课程、同 seed，只训练不探测，比较最终概念身份与训练耗时。

用法：python probe_721_cluster_index.py unit | perf [n]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import probe_709_concept_capacity as P
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                'tenn_core_v2'))
from representation import RepresentationManager


def state(rm):
    return {cid: (tuple(sorted(rec['members'])), rec['last_seen'], rec['birth'])
            for cid, rec in rm.clusters.items()}


def unit():
    base = P.make(96, 'idx_unit_base', 7, False, 1)
    topo = base.model.core.topo
    neurons = base.model.core.neurons
    ids = topo.layer_ids(1)
    rms = [RepresentationManager(topo, neurons,
                                 {'cluster_label_index': flag,
                                  'cluster_ttl': 40, 'max_clusters': 128},
                                 rng=np.random.default_rng(6))
           for flag in (False, True)]
    rng = np.random.default_rng(20261214)
    for t in range(240):
        k = int(rng.integers(3, 11))
        fired = set(rng.choice(ids, size=k, replace=False).tolist())
        labeled = []
        for rm in rms:
            rm.update(t, fired)
            labeled.append(rm.form_object_cluster() if t % 5 == 0 else {})
        if labeled[0] != labeled[1]:
            raise AssertionError('labeled 分歧 t=%d %s %s' % (t, labeled[0], labeled[1]))
        if state(rms[0]) != state(rms[1]):
            raise AssertionError('簇状态分歧 t=%d' % t)
    old_n, new_n = [rm.label_candidate_checks for rm in rms]
    print('[A] 240 拍逐拍等价 PASS；旧/新重叠计算次数=%d/%d (%.1f%%)'
          % (old_n, new_n, 100.0 * new_n / max(1, old_n)), flush=True)

    # 单独验证“只扫活跃募集候选”也与整层空扫逐拍一致。
    rms2 = [RepresentationManager(topo, neurons,
                                  {'cluster_label_index': True,
                                   'cluster_active_recruit': flag,
                                   'cluster_ttl': 40, 'max_clusters': 128},
                                  rng=np.random.default_rng(6))
            for flag in (False, True)]
    rng = np.random.default_rng(20261214)
    for t in range(240):
        fired = set(rng.choice(ids, size=int(rng.integers(3, 11)), replace=False).tolist())
        labeled = []
        for rm in rms2:
            rm.update(t, fired)
            labeled.append(rm.form_object_cluster() if t % 5 == 0 else {})
        assert labeled[0] == labeled[1], ('募集 labeled 分歧', t)
        assert state(rms2[0]) == state(rms2[1]), ('募集簇状态分歧', t)
    print('[A2] 活跃募集 240 拍逐拍等价 PASS；旧/新候选检查=%d/%d (%.1f%%)'
          % (rms2[0].recruit_candidate_checks, rms2[1].recruit_candidate_checks,
             100.0 * rms2[1].recruit_candidate_checks / max(1, rms2[0].recruit_candidate_checks)),
          flush=True)


def one(n, flag):
    m = P.make(512, 'idx_perf_%d_%s' % (n, 'new' if flag else 'old'),
               1, True, 2)
    m.model.core.repr.cluster_label_index = flag
    m.model.core.repr.cluster_active_recruit = flag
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
    elapsed = time.time() - t0
    ids = sorted(P.identity_of(oc) for oc in m.contract.concepts().values())
    return {'secs': elapsed, 'ids': ids, 'syn': m.model.core.synapse_count(),
            'clusters': len(m.model.core.clusters()),
            'checks': m.model.core.repr.label_candidate_checks,
            'ms': 1000.0 * elapsed / max(1, t)}


def perf(n):
    old = one(n, False)
    print('[B-old] %.1fs %.1fms/拍 概念=%d 簇=%d checks=%d'
          % (old['secs'], old['ms'], len(old['ids']), old['clusters'], old['checks']), flush=True)
    new = one(n, True)
    print('[B-new] %.1fs %.1fms/拍 概念=%d 簇=%d checks=%d'
          % (new['secs'], new['ms'], len(new['ids']), new['clusters'], new['checks']), flush=True)
    same = old['ids'] == new['ids'] and old['syn'] == new['syn'] and old['clusters'] == new['clusters']
    print('[B] 最终概念身份/突触/簇一致=%s；加速=%.2fx；候选计算=%.1f%%'
          % (same, old['secs'] / max(1e-9, new['secs']),
             100.0 * new['checks'] / max(1, old['checks'])), flush=True)
    if not same:
        raise AssertionError('真实课程最终状态不一致')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'unit'
    if mode == 'unit':
        unit()
    else:
        perf(int(sys.argv[2]) if len(sys.argv) > 2 else 128)
