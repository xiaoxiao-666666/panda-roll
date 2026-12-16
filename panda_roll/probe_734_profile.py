# -*- coding: utf-8 -*-
import cProfile
import os
import pstats
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import TENNGeneralModel
from train_curriculum import FRAME_CIRCLE, LOW, NAMING_BLUE

m = TENNGeneralModel(out_dir=os.path.join(HERE, 'outputs', 'native_734_profile'),
    seed=734, core_overrides={'native_backend': True, 'native_neurons': 300000,
    'native_fused': True, 'native_fused_structure': True,
    'native_structural': True, 'native_drive_rate': 0.0,
    'ts_enabled': False, 'open_color': True})
pr = cProfile.Profile()
pr.enable()
for t in range(8):
    t0 = time.time()
    m.step(t, {'vision': FRAME_CIRCLE, 'audio': LOW[t % len(LOW)],
               'text': NAMING_BLUE if t % 12 == 0 else ''}, credit=0)
    print('STEP', t, 'ms', (time.time() - t0) * 1000,
          'l1', len(m.model.core.l1_fired_last()), flush=True)
pr.disable()
out = os.path.join(HERE, 'outputs', 'native_734_300k_profile.txt')
with open(out, 'w', encoding='utf-8') as f:
    pstats.Stats(pr, stream=f).sort_stats('cumulative').print_stats(45)
print(out, flush=True)
