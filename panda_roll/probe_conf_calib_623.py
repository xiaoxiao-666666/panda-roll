# -*- coding: utf-8 -*-
"""probe_conf_calib_623.py —— #623 置信外围校准边界只读复算。

跑一轮课程取候选音频证据分布，离线扫背景抑制 bg_inhibition 与 softmax
温度 temperature，复算 WTA 置信/裕量，判断纯外围校准能把置信顶到多少，
哪些组合过 0.5 / 0.25。只读账本，不改模型、不写权重。
"""
import os
import sys
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_curriculum import Curriculum, SCALES  # noqa: E402


def wta_confidence(ev, bg_inh, temp):
    total = sum(ev.values())
    score = {c: ev[c] - bg_inh * (total - ev[c]) for c in ev}
    order = sorted(ev, key=lambda c: -score[c])
    top1, top2 = order[0], order[1]
    margin = max(0.0, score[top1] - score[top2])
    z = [max(score[c], -30.0) / max(temp, 1e-6) for c in ev]
    zmax = max(z)
    ex = [math.exp(x - zmax) for x in z]
    es = sum(ex)
    prob = {c: ex[i] / es for i, c in enumerate(ev)}
    return min(1.0, prob[top1]), margin, top1


def main(scale='small'):
    ov = SCALES[scale]['core_overrides']
    cur = Curriculum(out_dir='outputs/curriculum', seed=20261209,
                     scale_name=scale, core_overrides=ov)
    cur.run_round(0)
    m = cur.model
    cm = m.contract.concept_mgr()
    tags = list(m.model.queried_audio_tags)
    cands = list(cm.active_concepts()) or list(cm.concepts.keys())
    ev = {c: float(cm.evidence_for(c, 'audio', tags)) for c in cands[:8]}

    print('=' * 84)
    print('规模:', scale, '| 查询 tags:', tags)
    print('候选证据 ev:', {k: round(v, 3) for k, v in ev.items()})
    print('-' * 84)
    print('%-10s %-10s %-10s %-10s %-10s' % ('bg_inh', 'temp', 'conf', 'margin', '过0.5/0.25'))
    for bg_inh in (0.15, 0.25, 0.35, 0.5):
        for temp in (2.0, 1.2, 0.8):
            conf, margin, win = wta_confidence(ev, bg_inh, temp)
            ok = 'Y' if (conf > 0.5 and margin > 0.25) else '-'
            print('%-10.2f %-10.2f %-10.3f %-10.3f %-10s' % (bg_inh, temp, conf, margin, ok))
    print('=' * 84)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'small')
