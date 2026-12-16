# -*- coding: utf-8 -*-
"""probe_633_verify.py —— 渲染修复后 small+large 课程验证（retained 不回退）。"""
import sys, os, io, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum

for scale in ('small', 'large'):
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_633'),
                   scale_name=scale, core_overrides={'ts_enabled': False})
    with contextlib.redirect_stdout(io.StringIO()):
        s = c.run(rounds=1)
    print(f"[{scale}] S9={s['first_task_identity']} S10={s['weak_ask_reason']} "
          f"S11={s['recheck_identity']} retained={s['old_task_retained']} "
          f"conf={s['end_confidence']} abstain={s['end_abstain']} "
          f"named={s['end_named']} part_of={s['end_part_of']}")
