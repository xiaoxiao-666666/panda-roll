# -*- coding: utf-8 -*-
"""probe_658_sound.py —— 用课程验证过的声音判别通路测"共享圆能否分开"。

教蓝圆(低音)/红圆(高音)，复现用课程 S9 式的 QUESTION_SOUND，看给蓝圆图+低音
是否答蓝圆、给红圆图+高音是否答红圆。若 winner 各自正确，则共享"圆"的两对象
在 TENN 真实判别通路上可分开。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, LOW, HIGH, _make_frame,
                              _concept_identity, QUESTION_SOUND)

BLUE_CIRCLE = _make_frame([('circle', 1, 8, 8, 4)])
RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_658'),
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

def test(tag, frame, audio):
    global t
    eng = m.contract.reasoning_engine()
    winner = None
    for i in range(28):
        ext = {'vision': frame, 'audio': audio[i % len(audio)]}
        if i == 0:
            ext['text'] = QUESTION_SOUND
        m.step(t, ext, credit=0)
        t += 1
        concl = m.contract.last_conclusion()
        w = concl.get('winner') if concl else None
        if w is not None:
            winner = _concept_identity(m, w)
        if i in (0, 6, 16, 27):
            rc = m.reasoning_core.summary()
            print(f'  [{tag}] t={t} stage={eng.stage} winner={_concept_identity(m,w) if w is not None else None} conf={rc["confidence"]:.3f}')
    print(f'  [{tag}] 最终 winner = {winner}')

print('\n=== 共享圆：声音判别通路能否分开 ===')
test('蓝圆图+低音', BLUE_CIRCLE, LOW)
test('红圆图+高音', RED_CIRCLE, HIGH)
