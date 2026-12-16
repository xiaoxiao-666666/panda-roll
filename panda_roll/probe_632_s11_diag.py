# -*- coding: utf-8 -*-
"""probe_632_s11_diag.py —— S9首任务/S10弱侧/S11复查 逐拍诊断（ts=False）。

定位旧任务保留退化与 abstain 的真实原因：S11 复查段 winner/conf/margin/branch。
"""
import sys, os, io, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_632'),
               scale_name='small', core_overrides={'ts_enabled': False})
with contextlib.redirect_stdout(io.StringIO()):
    summary = c.run(rounds=1)

print('S9首任务=', summary['first_task_identity'],
      ' S11复查=', summary['recheck_identity'],
      ' retained=', summary['old_task_retained'])
print('末置信=', summary['end_confidence'], ' abstain=', summary['end_abstain'])
print()

for idx, name in ((8, 'S9 蓝圆首任务'), (9, 'S10 三角弱侧'), (10, 'S11 蓝圆复查')):
    rep = c.stage_reports[idx]
    print('===', rep['stage'], ' credit=', rep['credit_reason'], '===')
    for s in rep['snapshots']:
        print(f"  t={s['t']:3d} win={str(s['winner']):>4} id={str(s['winner_identity']):>22} "
              f"conf={s['confidence']:.3f} margin={s['margin']:+.3f} "
              f"branch={s.get('branch','?'):>7} abstain={int(s['abstain'])} "
              f"concepts={s['n_concepts']} named={s['n_named']}")
    print()
