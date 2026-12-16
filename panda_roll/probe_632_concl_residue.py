# -*- coding: utf-8 -*-
"""probe_632_concl_residue.py —— 验证 S11 winner=三角是否为 last_conclusion 残留。

包装 model.step，逐拍记录 S10末→S11 的 last_conclusion(winner,t)、推理柱 stage、
蓝圆 cid0 / 三角 cid69 活性、queried_audio_tags，定位结论翻转卡在哪。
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
    concl = m.contract.last_conclusion()
    eng = m.contract.reasoning_engine()
    concepts = m.contract.concepts()
    rec = {
        't': t,
        'mods': '+'.join(sorted((ext or {}).keys())) or '-',
        'credit': credit,
        'concl_winner': concl.get('winner') if concl else None,
        'concl_t': concl.get('t') if concl else None,
        'stage': getattr(eng, 'stage', '?'),
        'q_active': bool(getattr(m.model, 'question_active', False)),
        'cid0_act': round(concepts.get(0, {}).get('active', 0.0), 3),
        'cid69_act': round(concepts.get(69, {}).get('active', 0.0), 3),
        'tags': list(getattr(m.model, 'queried_audio_tags', [])),
    }
    recs.append(rec)


m.step = wrapped
with contextlib.redirect_stdout(io.StringIO()):
    c.run(rounds=1)

# 只打印 S10末(t>=455) 到 S11 末
print('t   mods            cr concl_w concl_t stage      q  cid0   cid69  tags')
for r in recs:
    if r['t'] >= 455:
        print(f"{r['t']:3d} {r['mods']:15s} {r['credit']:2d} "
              f"{str(r['concl_winner']):>7} {str(r['concl_t']):>7} "
              f"{r['stage']:10s} {int(r['q_active'])} "
              f"{r['cid0_act']:.3f}  {r['cid69_act']:.3f}  {r['tags']}")
