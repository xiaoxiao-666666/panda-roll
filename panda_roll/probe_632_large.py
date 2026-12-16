# -*- coding: utf-8 -*-
"""probe_632_large.py —— large 规模验证 S11 延长 + weak_ask 颜色判定的稳健性。"""
import sys, os, io, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum

c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_632_large'),
               scale_name='large', core_overrides={'ts_enabled': False})
with contextlib.redirect_stdout(io.StringIO()):
    s = c.run(rounds=1)
print('[large] S9首任务  =', s['first_task_identity'])
print('[large] S10弱侧   =', s['weak_ask_identity'], ' 判定=', s['weak_ask_reason'])
print('[large] S11复查   =', s['recheck_identity'])
print('[large] 旧任务保留=', s['old_task_retained'])
print('[large] 末置信    =', s['end_confidence'], ' abstain=', s['end_abstain'])
print('[large] 命名数    =', s['end_named'], ' 概念数=', s['end_concepts'],
      ' part_of=', s['end_part_of'])
