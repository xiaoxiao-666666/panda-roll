# -*- coding: utf-8 -*-
"""probe_679_variant_course.py —— 指定稳态参照层的课程对照。"""
import argparse, contextlib, io, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum
ap = argparse.ArgumentParser()
ap.add_argument('--scale', default='small')
ap.add_argument('--layers', default='1', help='逗号分隔；all=全部；none=旧规则')
a = ap.parse_args()
layers = list(range(6)) if a.layers == 'all' else ([] if a.layers == 'none' else [int(x) for x in a.layers.split(',')])
c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_679_' + a.layers),
               scale_name=a.scale, core_overrides={'ts_enabled': False,
                                                   'homeo_reference_layers': layers})
with contextlib.redirect_stdout(io.StringIO()):
    s = c.run(rounds=1)
print(f"scale={a.scale} layers={a.layers} S9={s['first_task_identity']} S10={s['weak_ask_reason']} "
      f"S11={s['recheck_identity']} retained={s['old_task_retained']} conf={s['end_confidence']} "
      f"abstain={s['end_abstain']} named={s['end_named']} part_of={s['end_part_of']}", flush=True)
