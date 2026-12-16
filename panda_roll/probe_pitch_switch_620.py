# -*- coding: utf-8 -*-
"""probe_pitch_switch_620.py —— 只读：连续切频（段间不静默）看 pitch 标签残留。"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'tenn_complete_model')))
from perception import PerceptionLayer  # noqa: E402

SR = 8000
FL = 200


def seg(freq, n=8):
    total = n * FL
    tt = np.arange(total) / SR
    w = (0.5 * np.sin(2 * np.pi * freq * tt)).astype(np.float64)
    return [w[i * FL:(i + 1) * FL] for i in range(n)]


def run(inter_silence):
    perc = PerceptionLayer({})
    seq = [(300.0, 8), (800.0, 8), (650.0, 8)]
    out = []
    for k, (freq, n) in enumerate(seq):
        for i, s in enumerate(seg(freq, n)):
            evs = perc.process(len(out), {'audio': s})
            for e in evs:
                out.append((e['t'], e['tags'][-1]))
        if inter_silence and k < len(seq) - 1:
            for _ in range(2):
                perc.process(len(out), {'audio': None})
    return out


for silence in (False, True):
    res = run(silence)
    pitch = [p for _, p in res]
    print('段间静默=%s 事件=%d pitch=%s' % (silence, len(res), pitch))
