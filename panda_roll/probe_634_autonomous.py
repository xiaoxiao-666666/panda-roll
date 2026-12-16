# -*- coding: utf-8 -*-
"""probe_634_autonomous.py —— 自主学习能力实测。

干净模型，只喂"视觉+声音"共现（不给文本命名、credit=0 无外部信用），测：
  A 自主概念形成：n_concepts/categories 是否随共现自生长；
  B 自主保持：静默后概念是否仍在；
  C 自主区分：新对象是否形成为不同概念而非混绑；
  D 自主提问/识别：复现老对象能否稳定识别、置信是否收敛。
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import (Curriculum, FRAME_CIRCLE, FRAME_SQUARE, LOW, HIGH,
                              snapshot, QUESTION_SOUND, _concept_identity)

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_634'),
               scale_name='small', core_overrides={'ts_enabled': False})
m = c.model
t = 0

def keys(tag):
    s = snapshot(m, t)
    print(f'  [{tag}] t={t} n_concepts={s["n_concepts"]} n_named={s["n_named"]} '
          f'categories={s["categories"]} novel={s["novel"]} conf={s["confidence"]} '
          f'abstain={s["abstain"]}')
    return s

print('=== A 自主暴露蓝圆（vision+audio，无 text 无 credit）===')
for i in range(30):
    m.step(t, {'vision': FRAME_CIRCLE, 'audio': LOW[i % len(LOW)]}, credit=0)
    t += 1
    if i % 6 == 5 or i == 0:
        keys(f'A{i+1}')

print('=== B 静默 20 拍（测自主保持）===')
for i in range(20):
    m.step(t, {}, credit=0)
    t += 1
keys('B-silence')

print('=== C 复现蓝圆（测自主识别）===')
for i in range(12):
    m.step(t, {'vision': FRAME_CIRCLE, 'audio': LOW[i % len(LOW)]}, credit=0)
    t += 1
keys('C-recall')

print('=== D 暴露红方（测自主区分/新概念形成）===')
for i in range(24):
    m.step(t, {'vision': FRAME_SQUARE, 'audio': HIGH[i % len(HIGH)]}, credit=0)
    t += 1
    if i % 8 == 7:
        keys(f'D{i+1}')

print('=== E 提问测试（给文本问句，看无命名教学下能否应答）===')
for i in range(24):
    ext = {'vision': FRAME_CIRCLE, 'audio': LOW[i % len(LOW)]}
    if i == 0:
        ext['text'] = QUESTION_SOUND
    m.step(t, ext, credit=0)
    t += 1
s = snapshot(m, t)
concl = m.contract.last_conclusion()
w = concl.get('winner') if concl else None
print(f'  [E] conf={s["confidence"]} margin={s["margin"]} abstain={s["abstain"]} '
      f'winner={w} identity={_concept_identity(m, w) if w is not None else None}')
print('\n最终 concepts =', {k: v.get('name') for k, v in m.contract.concepts().items()})
