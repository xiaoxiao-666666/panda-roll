# -*- coding: utf-8 -*-
"""probe_632_verify.py —— S11 段延长到 24 拍后的完整课程验证。"""
import sys, os, io, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_632'),
               scale_name='small', core_overrides={'ts_enabled': False})
with contextlib.redirect_stdout(io.StringIO()):
    s = c.run(rounds=1)
print('S9首任务  =', s['first_task_identity'])
print('S10弱侧   =', s['weak_ask_identity'], ' 判定=', s['weak_ask_reason'])
print('S11复查   =', s['recheck_identity'])
print('旧任务保留=', s['old_task_retained'])
print('末置信    =', s['end_confidence'], ' abstain=', s['end_abstain'])
print('命名数    =', s['end_named'], ' 概念数=', s['end_concepts'])
