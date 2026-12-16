# -*- coding: utf-8 -*-
"""probe_632_premise.py —— 推理柱启动前提诊断：premise token / gate / verify 证据。

包装推理柱 eng.step，抓 S9(能启动) 与 S11(卡idle) 的 premise token 数、推理门
gate、verify 证据 ev_a/ev_b、prem 组发放和。定位启动不足的直接原因。
"""
import sys, os, io, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_632'),
               scale_name='small', core_overrides={'ts_enabled': False})
m = c.model
eng = m.contract.reasoning_engine()
orig_eng_step = eng.step
recs = []


def wrapped_eng(t, inputs):
    prem = inputs.get('premise', [])
    gate = float(inputs.get('gate', 1.0))
    ev = inputs.get('verify', {})
    out = orig_eng_step(t, inputs)
    prem_fire = sum(eng.fire_hist['prem']) if eng.fire_hist.get('prem') else 0
    recs.append({'t': t, 'n_prem': len(prem), 'prem_tok': list(prem)[:4],
                 'gate': round(gate, 3),
                 'ev_a': round(float(ev.get('A', 0.0)), 3),
                 'ev_b': round(float(ev.get('B', 0.0)), 3),
                 'prem_fire': prem_fire, 'stage': eng.stage})
    return out


eng.step = wrapped_eng
with contextlib.redirect_stdout(io.StringIO()):
    c.run(rounds=1)

print('t   n_prem prem_tok           gate   ev_a   ev_b   prem_fire stage')
for r in recs:
    if 405 <= r['t'] <= 413 or r['t'] >= 492:
        print(f"{r['t']:3d} {r['n_prem']:4d} {str(r['prem_tok']):20s} "
              f"{r['gate']:.3f} {r['ev_a']:.3f} {r['ev_b']:.3f} "
              f"{r['prem_fire']:5d}   {r['stage']}")
print('\nprem_fire_min =', getattr(eng, 'prem_fire_min', '?'),
      ' floor =', getattr(eng, 'floor', '?'), ' margin =', getattr(eng, 'margin', '?'))
