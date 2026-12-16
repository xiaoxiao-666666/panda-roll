# -*- coding: utf-8 -*-
"""probe_weak_609.py —— 只读诊断：弱侧巩固各闸门逐条定位（#610 人学课程版）。

复用课程事件流，逐拍 dump：ic 四分量、内部预算、冲突态、活跃集、
各概念 raw audio 能量与快照能量、弱侧候选结果。不改任何中心状态。
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_curriculum import (Curriculum, REPLAY_COURSE)


def dump(cur, tag):
    m = cur.model
    rc = m.reasoning_core
    snaps = rc._snapshots
    concepts = m.contract.concepts()
    active = set(m.contract.concept_mgr().active_concepts())
    ext = m.__dict__.get('ext_int_budget', None)
    bud = ext.get('internal', 0.0) if isinstance(ext, dict) else 0.5
    pred, conf, novel, gap = m.internal_credit._components(cur.t)
    ic = m.internal_credit.ic
    conflicts = m.contract.concept_mgr().conflict_concepts()
    kinds = {}
    for tg in m.open_perception.open_tags:
        kinds[tg['kind']] = kinds.get(tg['kind'], 0) + 1
    print('--- %s t=%d ic=%.4f pred=%d conf=%d novel=%.3f gap=%d bud=%.3f conflict=%s open=%s active=%s'
          % (tag, cur.t, ic, pred, conf, novel, gap, bud, conflicts, kinds, sorted(active)))
    for cid, oc in concepts.items():
        raw = oc.get('raw', {}).get('audio', {})
        vis = oc.get('sig', {}).get('vision', {})
        snap = snaps.get(cid, {})
        e_c = sum(float(v) for v in snap.values())
        ra = {k: round(v, 2) for k, v in raw.items()}
        vv = {k: round(v, 2) for k, v in vis.items()}
        mark = '*' if cid in active else ' '
        print('  %s cid=%s active=%.2f vis=%s raw_audio=%s snap_E=%.2f'
              % (mark, cid, oc.get('active', 0.0), vv, ra, e_c))


def main():
    cur = Curriculum(core_overrides=dict(REPLAY_COURSE))
    stages = [
        ('S1', 18, cur._ev_s1_blue, None),
        ('S2', 16, cur._ev_s2_square, None),
        ('S3', 16, cur._ev_s3_triangle, None),
        ('S4', 28, cur._ev_s4_spaced1, None),
        ('S5', 24, cur._ev_s5_trio, None),
        ('S6', 16, cur._ev_s6_conflict, cur._credit_conflict),
        ('S7', 24, cur._ev_s7_spaced2, None),
        ('S8', 24, cur._ev_s8_spaced3, None),
        ('S9', 24, cur._ev_s8_blue_task, cur._credit_hit_blue),
        ('S10', 22, cur._ev_s9_weak_review, cur._credit_weak_ask),
        ('S11', 16, cur._ev_s10_recheck, cur._credit_hit_blue),
    ]
    for label, steps, fn, credit_fn in stages:
        for i in range(steps):
            ext = fn(i)
            credit = 0
            if credit_fn is not None and i >= steps - 3:
                credit, _ = credit_fn()
            cur.model.step(cur.t, ext, credit=credit)
            if label in ('S3', 'S8', 'S9', 'S10') and (i % 3 == 0 or i == steps - 1):
                dump(cur, label)
            cur.t += 1

    gr = cur.model.general_replay
    print('=== 弱侧账本 ===')
    for row in gr.weak_side_log:
        print(' ', row)
    print('weak_replays=%d short_replays=%d uses=%s'
          % (gr.summary()['weak_replays'], gr.summary()['short_replays'], gr.uses))


if __name__ == '__main__':
    main()
