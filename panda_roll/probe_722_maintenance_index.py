# -*- coding: utf-8 -*-
"""#722 后续：概念维护候选索引的等价与性能验证。

旧路径仍在，cr_maintenance_index=False 可回放。比较的不只是概念数，还包括
逐概念状态、活跃、关系、属性、长期名、核心突触与簇数。
"""
import copy
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import probe_709_concept_capacity as P


def train(n, flag, tag):
    m = P.make(512, 'maint_%s_%d' % (tag, n), 1, True, 2)
    m.model.core.repr.cluster_label_index = True
    m.model.core.repr.cluster_active_recruit = True
    m.model.concept.maintenance_index = flag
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
    return m, t, time.time() - t0


def snap(m):
    out = {}
    for cid, oc in m.contract.concepts().items():
        out[cid] = {
            'identity': P.identity_of(oc),
            'status': oc.get('status'),
            'active': oc.get('active'),
            'relations': copy.deepcopy(oc.get('relations')),
            'attrs': copy.deepcopy(oc.get('attrs')),
            'text_ltm': copy.deepcopy(oc.get('text_consolidated')),
            'members': tuple(sorted(oc.get('cluster_ids') or ())),
        }
    return out


def one(n, flag):
    m, t, secs = train(n, flag, 'new' if flag else 'old')
    return {'secs': secs, 'ms': 1000.0 * secs / max(1, t), 'state': snap(m),
            'syn': m.model.core.synapse_count(), 'clusters': len(m.model.core.clusters()),
            'conflict_candidates': m.model.concept.last_conflict_candidates,
            'relation_candidates': m.model.concept.last_relation_candidates}


def unit():
    # 用真实课程生成非平凡概念账，再在同一末态上分别跑旧/新维护。
    m, _t, _s = train(48, True, 'unit')
    old = copy.deepcopy(m.model.concept)
    new = copy.deepcopy(m.model.concept)
    old.maintenance_index = False
    new.maintenance_index = True
    for cm in (old, new):
        cm._classify_all()
        cm._extract_relations_all()
    def state(cm):
        return {cid: (oc.get('status'), oc.get('active'), oc.get('relations'))
                for cid, oc in cm.concepts.items()}
    same = state(old) == state(new)
    print('[A] 同一真实末态旧/新维护完全等价 =', same, flush=True)
    print('    冲突候选 old/new = %d/%d；空间关系候选 old/new = %d/%d'
          % (old.last_conflict_candidates, new.last_conflict_candidates,
             old.last_relation_candidates, new.last_relation_candidates), flush=True)
    if not same:
        for cid in old.concepts:
            if state(old).get(cid) != state(new).get(cid):
                print('DIFF', cid, state(old).get(cid), state(new).get(cid), flush=True)
        raise AssertionError('维护状态不一致')

    # 随机通道/缺位/同位置压力：专门防止“最后一次写入”推导只在真实课程碰巧成立。
    import numpy as np
    rng = np.random.default_rng(722)
    base = m.model.concept
    for trial in range(80):
        a = copy.copy(base)
        b = copy.copy(base)
        a.concepts = copy.deepcopy(base.concepts)
        b.concepts = copy.deepcopy(base.concepts)
        a.maintenance_index = False
        b.maintenance_index = True
        dist = int(rng.integers(0, 7))
        a.relation_dist = b.relation_dist = dist
        pos = rng.integers(-4, 25, size=len(a.concepts))
        for k, (cid, oc) in enumerate(a.concepts.items()):
            p = None if rng.random() < 0.18 else int(pos[k])
            oc['vis_channel'] = p
            b.concepts[cid]['vis_channel'] = p
            oc['relations'].pop('left_of', None)
            oc['relations'].pop('right_of', None)
            b.concepts[cid]['relations'].pop('left_of', None)
            b.concepts[cid]['relations'].pop('right_of', None)
        a._extract_relations_all()
        b._extract_relations_all()
        ra = {cid: oc.get('relations') for cid, oc in a.concepts.items()}
        rb = {cid: oc.get('relations') for cid, oc in b.concepts.items()}
        if ra != rb:
            raise AssertionError('随机空间关系不等价 trial=%d dist=%d' % (trial, dist))
    print('[A2] 80 组随机通道/缺位/同位置关系写入等价 PASS', flush=True)


def perf(n):
    old = one(n, False)
    print('[B-old] %.1fs %.1fms/拍 概念=%d 簇=%d 候选=%d/%d'
          % (old['secs'], old['ms'], len(old['state']), old['clusters'],
             old['conflict_candidates'], old['relation_candidates']), flush=True)
    new = one(n, True)
    print('[B-new] %.1fs %.1fms/拍 概念=%d 簇=%d 候选=%d/%d'
          % (new['secs'], new['ms'], len(new['state']), new['clusters'],
             new['conflict_candidates'], new['relation_candidates']), flush=True)
    same = (old['state'] == new['state'] and old['syn'] == new['syn']
            and old['clusters'] == new['clusters'])
    print('[B] 全状态一致=%s；加速=%.2fx' % (same, old['secs'] / max(1e-9, new['secs'])), flush=True)
    if not same:
        raise AssertionError('真实课程最终全状态不一致')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'unit'
    if mode == 'unit':
        unit()
    else:
        perf(int(sys.argv[2]) if len(sys.argv) > 2 else 128)
