# -*- coding: utf-8 -*-
"""probe_abstain_src_624.py —— 末拍 abstain 来源拆解（#624，只读）。"""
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
    rc = m.reasoning_core
    meta = base.meta_states
    print('=' * 76)
    print('规模=%s' % scale)
    print('reasoning_confidence=%.4f' % base.reasoning_confidence)
    print('rc.decision=%s last_margin=%.4f last_winner=%s' % (
        rc.last_decision, rc.last_margin, rc.last_winner))
    print('model.abstain_flag=%s' % base.abstain_flag)
    print('question_active=%s question_since=%d' % (
        base.question_active, m.question_since))
    print('model.last_conclusion=%s' % base.last_conclusion)
    print('reasoning.last_conclusion=%s' % base.reasoning.last_conclusion)
    print('_processed_concl=%s' % getattr(base, '_processed_concl', 'NA'))
    print('meta_states=%s' % meta)
    eng = base.reasoning
    print('reasoning.stage=%s evidence=%s pending_subgoal=%s' % (
        eng.stage, eng.evidence, eng.pending_subgoal()))
    print('subgoal_attempts=%d max=%d' % (
        eng.subgoal_attempts, eng.max_subgoal_attempts))
    print('t=%d stage_since=%d prem_fire_min=%d' % (
        eng.t, eng.stage_since, eng.prem_fire_min))
    print('fire_hist.prem=%s' % list(eng.fire_hist['prem']))
    print('chain 尾部=%s' % [c['stage'] for c in eng.chain[-12:]])
    print('=' * 76)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'large')
