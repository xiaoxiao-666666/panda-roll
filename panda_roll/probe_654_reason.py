# -*- coding: utf-8 -*-
"""probe_654_reason.py —— 颜色判别 winner=None 的推理柱根因诊断。

同源前置归并后蓝圆/红圆各一个锚点。给蓝圆图问"which object is blue"，逐拍看
推理柱 stage / winner / conf / margin / branch / 证据，定位为什麽收不出赢家。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, _make_frame, _concept_identity, snapshot

BLUE_CIRCLE = _make_frame([('circle', 1, 8, 8, 4)])
RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_654'),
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
print('教学后概念 =', [(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'), oc.get('name'))
                    for oc in m.contract.concepts().values()])

eng = m.contract.reasoning_engine()
print('\n给蓝圆图 + 问 which object is blue，逐拍推理柱：')
for i in range(28):
    ext = {'vision': BLUE_CIRCLE}
    if i == 0:
        ext['text'] = 'which object is blue'
    m.step(t, ext, credit=0)
    t += 1
    concl = m.contract.last_conclusion()
    w = concl.get('winner') if concl else None
    wid = _concept_identity(m, w) if w is not None else None
    rc = m.reasoning_core.summary()
    print(f'  t={t} stage={eng.stage:12s} winner={wid} conf={rc["confidence"]} '
          f'margin={rc["margin"]} branch={rc.get("branch")}')
