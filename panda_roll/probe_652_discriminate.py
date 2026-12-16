# -*- coding: utf-8 -*-
"""probe_652_discriminate.py —— 共享"圆"表征后能否按颜色分开（分化 vs 分裂试金石）。

蓝圆/红圆共享"圆"的形状表征（指引到同一权重是正常的）。关键测"指引到同一
标签后能否分开"：
  A 给蓝圆图 + 问"哪个是蓝色" → 应答蓝圆 (circle,color_1)
  B 给红圆图 + 问"哪个是蓝色" → 应弃权/不误答蓝（红圆非蓝，不能因都是圆就混淆）
  C 给红圆图 + 问"哪个是红色" → 应答红圆 (circle,color_2)
A 正确、B 不混淆、C 正确 ⇒ 共享圆表征 + 颜色维度可分（健康分化，非分裂非污染）。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, LOW, HIGH, _make_frame, _concept_identity)

BLUE_CIRCLE = _make_frame([('circle', 1, 8, 8, 4)])
RED_CIRCLE = _make_frame([('circle', 2, 8, 8, 4)])

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_652'),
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

def ask(tag, frame, question, n=28):
    global t
    for i in range(n):
        ext = {'vision': frame}
        if i == 0:
            ext['text'] = question
        m.step(t, ext, credit=0)
        t += 1
    concl = m.contract.last_conclusion()
    w = concl.get('winner') if concl else None
    wid = _concept_identity(m, w) if w is not None else None
    from train_curriculum import snapshot
    s = snapshot(m, t)
    print(f'  [{tag}] winner={wid} conf={s["confidence"]} abstain={s["abstain"]}')

print('\n=== 共享"圆"后按颜色判别 ===')
ask('A 蓝圆图+问蓝色', BLUE_CIRCLE, 'which object is blue')
ask('B 红圆图+问蓝色(应不混淆)', RED_CIRCLE, 'which object is blue')
ask('C 红圆图+问红色', RED_CIRCLE, 'which object is red')
