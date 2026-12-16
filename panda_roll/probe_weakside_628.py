# -*- coding: utf-8 -*-
"""probe_weakside_628.py —— 弱侧竞争分离/八门增益只读压实（#628）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_curriculum import Curriculum, SCALES  # noqa: E402


def main(scale='large'):
    ov = SCALES[scale]['core_overrides']
    cur = Curriculum(out_dir='outputs/curriculum', seed=20261209,
                     scale_name=scale, core_overrides=ov)
    cur.run(1)
    m = cur.model
    base = m.model
    cm = base.concept
    print('=' * 80)
    print('规模=%s 末拍弱侧竞争/门控' % scale)
    print('question_active=%s question_since=%d last_conclusion=%s' % (
        base.question_active, m.question_since,
        'None' if base.last_conclusion is None else base.last_conclusion['t']))
    rc = m.reasoning_core
    rs = rc.summary()
    print('rc confidence=%.4f margin=%.4f winner=%s decision=%s' % (
        rs['confidence'], rs['margin'], rc.last_winner, rc.last_decision))
    print('meta states=%s abstain=%s' % (m.meta.states, m.meta.abstain_flag))
    # 各候选音频证据（WTA 竞争分野）
    tags = base.queried_audio_tags
    print('queried_audio_tags=%s' % tags)
    rows = []
    for cid, oc in cm.concepts.items():
        ev = cm.evidence_for(cid, 'audio', tags)
        ident = oc.get('attrs', {})
        rows.append((cid, round(ev, 3), ident.get('vision_shape'),
                     ident.get('vision_color'), ident.get('audio')))
    rows.sort(key=lambda r: -r[1])
    print('%-6s %-8s %-10s %-12s %-8s' % ('cid', 'audio_ev', 'shape', 'color', 'audio'))
    for r in rows:
        print('%-6d %-8s %-10s %-12s %-8s' % r)
    # 八门增益
    print('八门增益=%s' % {k: round(v, 3) for k, v in m.unc_gating.gains.items()})
    # 弱侧（三角 mid）证据 vs 强侧
    print('=' * 80)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'large')
