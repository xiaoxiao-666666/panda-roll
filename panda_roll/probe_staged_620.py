# -*- coding: utf-8 -*-
"""probe_staged_620.py —— 只读：分阶段 dump 概念音频证据键值，定位 high/mid 去向。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_curriculum import Curriculum, SCALES  # noqa: E402


def dump(tag, model):
    cm = model.model.concept
    print('--- %s | queried=%s ---' % (tag, model.model.queried_audio_tags))
    for cid, oc in sorted(cm.concepts.items()):
        raw_a = oc.get('raw', {}).get('audio', {})
        attrs = oc.get('attrs', {})
        print('  cid=%-3d attrs.audio=%-5s raw_audio=%s' % (
            cid, attrs.get('audio'), dict(raw_a)))


def main(scale='small'):
    ov = SCALES[scale]['core_overrides']
    cur = Curriculum(out_dir='outputs/curriculum', seed=20261209,
                     scale_name=scale, core_overrides=ov)
    stages = cur._stage_plan()
    for label, steps, ev_fn, credit_fn in stages:
        for i in range(steps):
            ext = ev_fn(i)
            credit = 0
            if credit_fn is not None and i >= steps - 3:
                credit, _ = credit_fn()
            cur.model.step(cur.t, ext, credit=credit)
            cur.t += 1
        if label.startswith(('S1', 'S2', 'S3')):
            dump(label, cur.model)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'small')
