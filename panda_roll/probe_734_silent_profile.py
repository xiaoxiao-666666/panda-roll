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

m = TENNGeneralModel(out_dir=os.path.join(HERE, 'outputs', 'native_734_silent_profile'),
    seed=734, core_overrides={'native_backend': True, 'native_neurons': 300000,
    'native_fused': True, 'native_fused_structure': True,
    'native_structural': True, 'native_drive_rate': 0.0,
    'native_input_population': 128, 'ts_enabled': False, 'open_color': True})
pr99 = None
for t in range(100):
    ext = {'vision': FRAME_CIRCLE, 'audio': LOW[t % len(LOW)],
           'text': NAMING_BLUE if t % 12 == 0 else ''} if t < 60 else {}
    if t == 99:
        pr99 = cProfile.Profile()
        pr99.enable()
    t0 = time.time()
    m.step(t, ext, credit=0)
    if t == 99:
        pr99.disable()
        out99 = os.path.join(HERE, 'outputs', 'native_734_silent99_profile.txt')
        with open(out99, 'w', encoding='utf-8') as f:
            pstats.Stats(pr99, stream=f).sort_stats('cumulative').print_stats(50)
    if t >= 94:
        print('PRE', t, (time.time() - t0) * 1000, flush=True)
pr = cProfile.Profile()
pr.enable()
t0 = time.time()
m.step(100, {}, credit=0)
print('TARGET100_MS', (time.time() - t0) * 1000, flush=True)
pr.disable()
out = os.path.join(HERE, 'outputs', 'native_734_silent100_profile.txt')
with open(out, 'w', encoding='utf-8') as f:
    pstats.Stats(pr, stream=f).sort_stats('cumulative').print_stats(50)
print(out, flush=True)
