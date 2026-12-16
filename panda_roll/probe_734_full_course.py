# -*- coding: utf-8 -*-
"""probe_734_full_course.py — 原生后端完整 11 阶段概念/推理/信用课程。"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, REPLAY_COURSE

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
population = int(sys.argv[2]) if len(sys.argv) > 2 else None
suffix = '' if n == 1024 else f'_{n}'
out = os.path.join(HERE, 'outputs', f'native_734_full_course{suffix}')
ov = dict(REPLAY_COURSE)
ov.update({'native_backend': True, 'native_neurons': n,
           'native_fused': True, 'native_fused_structure': True,
           'native_structural': True, 'native_drive_rate': 0.0,
           'native_initial_occupancy': 0.90,
           'ts_enabled': False, 'open_color': True,
           'course_silence_steps': 28})
if population is not None:
    ov['native_input_population'] = population
t0 = time.time()
c = Curriculum(out_dir=out, seed=734, scale_name='small', core_overrides=ov)
summary = c.run(rounds=1)
core = c.model.contract.core()
summary['native_backend'] = {
    'class': type(core).__name__, 'n': core.native.n,
    'input_population': int(core.input_population),
    'grown': int(core.native.total_grown), 'pruned': int(core.native.total_pruned),
    'scaled': int(core.native.total_scaled),
    'replay_count': int(core.replay.replay_count),
    'replay_l4_fired': int(core.replay.replay_l4_fired),
    'replay_consolidated': int(core.replay.replay_consolidated),
    'elapsed_s': time.time() - t0,
    'mean_ms_per_step': (time.time() - t0) * 1000.0 / max(1, c.t),
}
summary['native_functional_pass'] = bool(
    summary['end_concepts'] > 0 and summary['end_named'] > 0
    and summary['capacity']['n_replay_segments'] > 0
    and summary['native_backend']['replay_l4_fired'] > 0
    and summary['native_backend']['replay_consolidated'] > 0
    and tuple(summary['first_task_identity']) == ('circle', 'color_1')
    and tuple(summary['recheck_identity']) == ('circle', 'color_1')
    and summary['old_task_retained'])
path = os.path.join(HERE, 'outputs', f'native_734_full_course{suffix}_summary.json')
with open(path, 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
print('NATIVE734_SUMMARY', json.dumps({k: v for k, v in summary.items()
      if k not in ('stage_reports', 'round_summaries')}, ensure_ascii=False, default=str), flush=True)
if not summary['native_functional_pass']:
    raise SystemExit(1)
