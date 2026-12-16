# -*- coding: utf-8 -*-
"""probe_pitch_620.py —— 只读：实测 300/650/800Hz 过零估频与 pitch 分档。"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'tenn_complete_model')))
from perception import PerceptionLayer  # noqa: E402


def tone(freq, n=16, frame_len=200, sr=8000):
    total = n * frame_len
    tt = np.arange(total) / float(sr)
    w = (0.5 * np.sin(2 * np.pi * freq * tt)).astype(np.float64)
    return [w[i * frame_len:(i + 1) * frame_len] for i in range(n)]


for freq in (300.0, 650.0, 800.0):
    perc = PerceptionLayer({})
    tags = []
    for i, seg in enumerate(tone(freq)):
        evs = perc.process(i, {'audio': seg})
        for e in evs:
            tags.append((e['t'], e['tags'], round(e.get('freq', -1), 1)))
    pitches = [tg[1][-1] for tg in tags if tg[1][-1] in ('low', 'mid', 'high')]
    print('freq=%6.0f 事件=%2d 首拍估频=%s pitch序列=%s' % (
        freq, len(tags), tags[0][2] if tags else '-', pitches))
