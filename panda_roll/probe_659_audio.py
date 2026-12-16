# -*- coding: utf-8 -*-
"""probe_659_audio.py —— 共享圆两概念的音频证据是否被共享/污染。

判别只用音频证据。教学蓝圆(低音)/红圆(高音)后，打印两概念 raw['audio'] 全量
及对 low/high 标签的 evidence_for，定位为什麽红圆图+高音会答成蓝圆。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, _make_frame

BLUE_CIRCLE = _make_frame([('circle', 1, 8, 8, 4)])
RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_659'),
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

cm = m.contract.concept_mgr()
print('=== 教学后两概念的音频证据 ===')
for cid, oc in m.contract.concepts().items():
    print(f'\n概念{cid} shape={oc["attrs"].get("vision_shape")} color={oc["attrs"].get("vision_color")}')
    print(f'  raw.audio = {oc.get("raw", {}).get("audio", {})}')
    print(f'  raw.vision = {oc.get("raw", {}).get("vision", {})}')
    print(f'  raw.text = {oc.get("raw", {}).get("text", {})}')
    print(f'  ev(low)={cm.evidence_for(cid, "audio", ["low"]):.3f}  '
          f'ev(high)={cm.evidence_for(cid, "audio", ["high"]):.3f}  '
          f'ev(unknown)={cm.evidence_for(cid, "audio", ["unknown"]):.3f}')
