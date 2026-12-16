# -*- coding: utf-8 -*-
"""probe_734_native_agent.py — 原生核心世界动作与环境信用闭环。"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from agent_runtime import TENNAgent

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
ov = {'native_backend': True, 'native_neurons': n,
      'native_fused': True, 'native_fused_structure': True,
      'native_structural': True, 'native_drive_rate': 0.0,
      'native_initial_occupancy': 0.90, 'ts_enabled': False,
      'open_color': True, 'replay_min_silence': 28,
      'min_event_age': 20, 'max_event_age': 260}
t0 = time.time()
a = TENNAgent(scale='small', seed=734, core_overrides=ov,
              out_dir=os.path.join(HERE, 'outputs', 'native_734_agent'))
a.world.reset_episode()
a.world.step_px = 1.0
a.world.hit_dist = 1.5
concept_n = a.pretrain_scene(ticks=48)
train = [a.run_episode(instruction_text='go to the target object', train=True)
         for _ in range(3)]
eval_rows = [a.run_episode(instruction_text='go to the target object', train=False)
             for _ in range(2)]
core = a.rt.model.contract.core()
result = {
    'backend': type(core).__name__, 'n': core.native.n,
    'pretrain_concepts': int(concept_n), 'decisions': len(a.decision_log),
    'train_reach': [bool(x['reach']) for x in train],
    'eval_reach': [bool(x['reach']) for x in eval_rows],
    'train_steps': [int(x['steps']) for x in train],
    'eval_steps': [int(x['steps']) for x in eval_rows],
    'action_weights': {k: float(v) for k, v in a.act_w.items()},
    'action_contexts': len(a.act_ctx), 'output_links': len(a.fp.output_links),
    'elapsed_s': time.time() - t0,
}
result['pass_all'] = bool(result['backend'] == 'NativeBaseCore'
                          and concept_n > 0 and result['decisions'] > 0
                          and result['action_contexts'] > 0
                          and result['output_links'] > 0)
path = os.path.join(HERE, 'outputs', 'native_734_agent.json')
with open(path, 'w', encoding='utf-8') as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
if not result['pass_all']:
    raise SystemExit(1)
