# -*- coding: utf-8 -*-
"""probe_632_ab.py —— 新机制件 A/B 对照：S11 失效是否新件引入的回归。

new_mechanisms True/False 各跑 small 1 轮，对比 S11 段 winner、蓝圆 cid0 活性、
conf、abstain、旧任务保留。定位责任边界。
"""
import sys, os, io, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum


def run(new_mech):
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_632'),
                   scale_name='small',
                   core_overrides={'ts_enabled': False, 'new_mechanisms': new_mech})
    m = c.model
    orig_step = m.step
    s11 = []

    def wrapped(t, ext, credit=0):
        orig_step(t, ext, credit=credit)
        if t >= 492:  # S11 段
            concl = m.contract.last_conclusion()
            concepts = m.contract.concepts()
            s11.append({'t': t,
                        'winner': concl.get('winner') if concl else None,
                        'concl_t': concl.get('t') if concl else None,
                        'cid0_act': round(concepts.get(0, {}).get('active', 0.0), 3),
                        'cid69_act': round(concepts.get(69, {}).get('active', 0.0), 3),
                        'stage': getattr(m.contract.reasoning_engine(), 'stage', '?')})
    m.step = wrapped
    with contextlib.redirect_stdout(io.StringIO()):
        summary = c.run(rounds=1)
    return summary, s11


for nm in (False, True):
    summary, s11 = run(nm)
    print(f"\n===== new_mechanisms={nm} =====")
    print(f"S9首任务={summary['first_task_identity']} S11复查={summary['recheck_identity']} "
          f"retained={summary['old_task_retained']} conf={summary['end_confidence']} "
          f"abstain={summary['end_abstain']}")
    print('S11 逐拍: t winner concl_t cid0_act cid69_act stage')
    for r in s11:
        print(f"  {r['t']} {str(r['winner']):>5} {str(r['concl_t']):>6} "
              f"{r['cid0_act']:.3f} {r['cid69_act']:.3f} {r['stage']}")
