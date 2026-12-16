# -*- coding: utf-8 -*-
"""probe_696_silence_replay.py —— 只读：静默期重放引擎到底在不在工作。

逐拍记录：重放触发/活跃、可重放事件数（30<=age<=120）、事件缓冲大小、
L1 发放、总突触数、概念身份数。用于定位 500 拍静默表征崩塌的机制层。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, WEAK, _make_frame

SHAPES = ['circle', 'square', 'triangle']
AUDIOS = [LOW, HIGH, WEAK]
PAIRS = [('circle', 1), ('square', 2), ('triangle', 3), ('circle', 2),
         ('square', 1), ('circle', 4), ('triangle', 2), ('square', 4),
         ('triangle', 1), ('circle', 3), ('square', 3), ('triangle', 4)]
FRAMES = {(sh, co): _make_frame([(sh, co, 4 + (i % 3) * 4, 8, 4 if sh == 'circle' else 3)])
          for i, (sh, co) in enumerate(PAIRS)}

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
SIL = int(os.environ.get('SIL', '500'))
c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_696'), scale_name='small',
               seed=seed, core_overrides={'ts_enabled': False})
m = c.model
core = m.contract.core()
t = 0
for pair in PAIRS:
    audio = AUDIOS[SHAPES.index(pair[0])]
    for i in range(36):
        m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
        t += 1

eng = core.replay
print(f'学习末 t={t} 事件缓冲={len(eng.event_buffer)} 已重放集={eng.replay_count} '
      f'突触={core.topo.total_connections()}')
print('t | 静默 | 可重放事件 | replay_active | replay_count | L1发放 | 突触 | 概念')
n_rep0 = eng.replay_count
for k in range(SIL):
    m.step(t, {}, credit=0)
    eligible = sum(1 for e in eng.event_buffer
                   if eng.min_event_age <= (eng.t - max(e['t0'], e.get('last_consolidated', e['t0']))) <= eng.max_event_age)
    if k % 20 == 0 or k == SIL - 1:
        ids = {(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
               for oc in m.contract.concepts().values()}
        trig, reason = eng.trigger_check()
        print(f'{t} | {k} | {eligible}/{len(eng.event_buffer)} | {eng.replay_active} | '
              f'{eng.replay_count} | {len(core.l1_fired_last())} | '
              f'{core.topo.total_connections()} | {len(ids)} | trig={trig} '
              f'E={reason["energy_recent"]:.2f} sil={reason["silence"]} cd={reason["cooldown_ok"]}',
              flush=True)
    t += 1
print(f'静默期净增重放集 = {eng.replay_count - n_rep0}')
