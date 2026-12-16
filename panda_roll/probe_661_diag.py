# -*- coding: utf-8 -*-
"""probe_661_diag.py —— 红圆提问时 queried_vision_tags 与候选排序诊断。

定位"接入颜色证据后红圆仍答蓝圆"：看 queried_vision_tags 是否=color_2、
推理柱 hyp_candidates 是否红圆优先、conclusion 的 winner/evidence。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, LOW, HIGH, _make_frame,
                              _concept_identity, QUESTION_SOUND)

BLUE_CIRCLE = _make_frame([('circle', 1, 8, 8, 4)])
RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_661'),
               scale_name='small', core_overrides={'ts_enabled': False})
m = c.model
t = 0

def teach(frame, audio, text, n=48):
    global t
    for i in range(n):
        ext = {'vision': frame, 'audio': audio[i % len(audio)]}
        if i % 6 == 0:
            ext['text'] = text
        m.step(t, ext, credit=0)
        t += 1

teach(BLUE_CIRCLE, LOW, 'this is the blue circle')
teach(RED_CIRCLE, HIGH, 'this is the red circle')
print('概念 =', [(cid, oc['attrs'].get('vision_color')) for cid, oc in m.contract.concepts().items()])

print('\n=== 红圆图+高音提问：颜色标签与候选 ===')
for i in range(28):
    ext = {'vision': RED_CIRCLE, 'audio': HIGH[i % len(HIGH)]}
    if i == 0:
        ext['text'] = QUESTION_SOUND
    m.step(t, ext, credit=0)
    t += 1
    if i in (0, 2, 8, 16, 20):
        vt = getattr(m.model, 'queried_vision_tags', 'MISSING')
        at = getattr(m.model, 'queried_audio_tags', 'MISSING')
        hyp = m.model.reasoning.hyp_candidates
        concl = m.contract.last_conclusion()
        w = concl.get('winner') if concl else None
        evv = concl.get('evidence') if concl else None
        # 手动算两概念的 _score
        cm = m.contract.concept_mgr()
        sc = {cid: (round(cm.evidence_for(cid, 'audio', at if at != 'MISSING' else []), 3),
                    round(cm.evidence_for(cid, 'vision', vt if vt not in ('MISSING', []) else []), 3))
              for cid in m.contract.concepts()}
        print(f'  t={t} vtags={vt} atags={at}')
        print(f'        hyp={hyp} winner={_concept_identity(m,w) if w is not None else None} ev={evv}')
        print(f'        各概念(audio_ev,vision_ev)={sc}')
