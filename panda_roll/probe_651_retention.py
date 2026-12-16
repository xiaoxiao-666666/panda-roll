# -*- coding: utf-8 -*-
"""probe_651_retention.py —— 成体系课程训练后的长期保持验证。

人学课程(small)训练完成后，经 0/50/150 拍无输入静默，复现各对象测概念保留。
验证训练效果能否长期保持（概念数/视觉身份/命名不遗忘）。
"""
import sys, os, io, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE,
                              LOW, HIGH, WEAK, QUESTION_SOUND, _concept_identity)

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_651'),
               scale_name='small', core_overrides={'ts_enabled': False})
with contextlib.redirect_stdout(io.StringIO()):
    summary = c.run(rounds=1)
m = c.model
t = c.t

def objs():
    return sorted([(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'), oc.get('name'))
                   for oc in m.contract.concepts().values()])

print('课程训练后: retained=%s conf=%s named=%d' % (
    summary['old_task_retained'], summary['end_confidence'], summary['end_named']))
print('  概念 =', objs())

def silence(n):
    global t
    for _ in range(n):
        m.step(t, {}, credit=0)
        t += 1

def recheck(tag):
    global t
    # 复现蓝圆任务（视觉+音频+提问），看能否仍答出蓝圆
    for i in range(24):
        ext = {'vision': FRAME_CIRCLE, 'audio': LOW[i % len(LOW)]}
        if i == 0:
            ext['text'] = QUESTION_SOUND
        m.step(t, ext, credit=0)
        t += 1
    concl = m.contract.last_conclusion()
    w = concl.get('winner') if concl else None
    wid = _concept_identity(m, w) if w is not None else None
    print(f'  [{tag}] 概念数={len(m.contract.concepts())} 复现蓝圆 winner={wid} 概念={objs()}')

recheck('训练后立即')
silence(50)
recheck('静默50拍后')
silence(100)
recheck('再静默100拍(共150)后')
