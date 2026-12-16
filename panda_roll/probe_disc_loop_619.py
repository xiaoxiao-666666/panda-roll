# -*- coding: utf-8 -*-
"""probe_disc_loop_619.py —— 判别闭环卡点只读诊断（#619，不写主链）。

复用课程脚手架跑一轮，末拍只读 dump：概念签名/活性、音频证据 vs 视觉原始证据、
verify ev_a/ev_b、推理状态、ic 四分量、open 标签、concept_links 迹统计、
fam_cov/fam_trace/adapt_thr。只读账本，不改神经元/突触/权重。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_curriculum import Curriculum, SCALES  # noqa: E402


def dump(model):
    cm = model.contract.concept_mgr()
    concl = model.model.last_conclusion
    rc = model.model.reasoning
    ic = model.internal_credit
    op = model.open_perception
    cr = model.contract.core()
    links = model.model.plasticity.concept_links

    pe = model.model.perception.step_events
    aud_evs = [e for e in pe if e['modality'] == 'audio']
    vis_evs = [e for e in pe if e['modality'] == 'vision']
    rcore = model.model.reasoning_core
    print('=' * 76)
    print('推理结论:', concl)
    print('推理阶段:', rc.stage, '| 证据日志长:', len(rcore.evidence_log))
    print('hyp 候选:', rc.hyp_candidates)
    print('queried_audio_tags:', model.model.queried_audio_tags)
    print('conf=%.4f margin=%.4f winner=%s' % (
        model.model.reasoning_confidence, rcore.last_margin, rcore.last_winner))
    print('ic=%.4f' % ic.ic, '| 四分量 pred/conf/novel/gap=', ic._components(ic.t))
    print('step_events: 音频=%d 视觉=%d' % (len(aud_evs), len(vis_evs)))
    print('open 标签: unknown=%d noise=%d combo=%d conflict=%d' % (
        len(op.unknowns()),
        sum(1 for t in op.open_tags if t['kind'] == 'noise'),
        len(op.combos()),
        len(op.conflicts())))
    print('fam_cov=%.4f fam_trace=%.4f adapt_thr=%.4f' % (
        getattr(cm, 'fam_cov', -1.0), getattr(cm, 'fam_trace', -1.0),
        getattr(cm, 'adapt_thr', -1.0)))

    traces = [float(r.get('trace', 0.0)) for r in links.values()]
    nz = [x for x in traces if x > 0.0]
    print('concept_links: 总=%d 迹非零=%d 迹均值=%.4f 迹最大=%.4f' % (
        len(traces), len(nz),
        sum(traces) / max(1, len(traces)),
        max(traces) if traces else 0.0))

    print('-' * 76)
    print('%-4s %-9s %-9s %-28s' % ('cid', 'audio_ev', 'raw_vis', 'raw_audio 键:值'))
    for cid, oc in sorted(cm.concepts.items()):
        aud = cm.evidence_for(cid, 'audio', model.model.queried_audio_tags)
        raw_aud = oc.get('raw', {}).get('audio', {})
        raw_vis = sum(oc.get('raw', {}).get('vision', {}).values())
        print('%-4d %-9.3f %-9.2f %s' % (
            cid, aud, raw_vis, dict(raw_aud)))

    # verify 证据拆分对照（现状只取 audio）
    cands = list(cm.concepts.keys())
    if len(cands) >= 2:
        mid = max(1, len(cands) // 2)
        ca, cb = cands[:mid], cands[mid:]
        va = sum(cm.evidence_for(c, 'audio', model.model.queried_audio_tags) for c in ca) / max(1, len(ca))
        vb = sum(cm.evidence_for(c, 'audio', model.model.queried_audio_tags) for c in cb) / max(1, len(cb))
        print('-' * 76)
        print('verify A=%.3f B=%.3f  margin=%.3f  (floor/margin 推理柱阈值见 reasoning)' % (
            va, vb, va - vb))
    print('=' * 76)


def main(scale='small'):
    ov = SCALES[scale]['core_overrides']
    cur = Curriculum(out_dir='outputs/curriculum', seed=20261209,
                     scale_name=scale, core_overrides=ov)
    cur.run_round(0)
    dump(cur.model)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'small')
