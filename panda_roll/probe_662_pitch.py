# -*- coding: utf-8 -*-
"""probe_662_pitch.py —— AudioEncoder 对 LOW/HIGH 的实际估频与档位诊断。"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.abspath(os.path.join(HERE, '..', 'tenn_complete_model')))
from perception import AudioEncoder
from train_curriculum import LOW, HIGH

for name, seq in [('LOW(300Hz)', LOW), ('HIGH(800Hz)', HIGH)]:
    enc = AudioEncoder({})
    print(f'\n=== {name} ===')
    for i in range(6):
        evs = enc.process(i, seq[i])
        desc = [(e.get('tags'), round(e.get('freq', 0), 1)) for e in evs]
        print(f'  帧{i}: 事件={desc}  current_pitch={enc.current_pitch}')
