# -*- coding: utf-8 -*-
"""probe_632_activation.py —— S11 激活断裂定位：感知事件→核心发放→概念活性。

S11 段每拍读：感知事件数、全核心近窗活性、蓝圆/三角概念活性、EXCITED 神经元数。
对照 S9 段（同输入但能激活）找出断裂环节。
"""
import sys, os, io, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_632'),
               scale_name='small', core_overrides={'ts_enabled': False})
m = c.model
orig_step = m.step
recs = []


def wrapped(t, ext, credit=0):
    orig_step(t, ext, credit=credit)
    core = m.contract.core()
    concepts = m.contract.concepts()
    n_all = len(core.neurons)
    # 感知事件（本拍）
    pe = getattr(m.model.perception, 'step_events', [])
    n_pe = len(pe) if hasattr(pe, '__len__') else 0
    # 全核心近窗活性
    try:
        core_act = core.neuron_activity(list(range(n_all)), 6)
    except Exception:
        core_act = -1.0
    # EXCITED 神经元数
    try:
        from neuron import STATE_EXCITED
    except Exception:
        STATE_EXCITED = 1
    n_exc = sum(1 for n in core.neurons if getattr(n, 'state', None) == STATE_EXCITED)
    recs.append({'t': t, 'n_pe': n_pe, 'core_act': round(float(core_act), 4),
                 'n_exc': n_exc,
                 'cid0': round(concepts.get(0, {}).get('active', 0.0), 3),
                 'cid69': round(concepts.get(69, {}).get('active', 0.0), 3)})


m.step = wrapped
with contextlib.redirect_stdout(io.StringIO()):
    c.run(rounds=1)

print('t   n_pe core_act n_exc  cid0   cid69   (S9: t390-413, S11: t492-507)')
for r in recs:
    if 390 <= r['t'] <= 393 or 410 <= r['t'] <= 413 or r['t'] >= 492:
        print(f"{r['t']:3d} {r['n_pe']:4d} {r['core_act']:8.4f} {r['n_exc']:4d}  "
              f"{r['cid0']:.3f}  {r['cid69']:.3f}")
