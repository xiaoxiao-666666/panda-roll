# -*- coding: utf-8 -*-
"""纯音频诊断：逐拍看 cluster / L0 注入 / L1 发放 / 音频事件 / 概念。"""
import os, sys
sys.path.insert(0, r'..')
import numpy as np
from probe_708_open_world import make_model, wave, pitch_tag


def run(open_pitch, freq=300.0, beats=30):
    m = make_model({'open_pitch': open_pitch}, 'diag_p%d' % int(open_pitch))
    t = 0
    print('---- open_pitch=%s freq=%.0f tag=%s' % (open_pitch, freq, pitch_tag(freq, m)))
    for i in range(beats):
        m.step(t, {'audio': wave(freq)}, credit=0)
        t += 1
        lg = m.model.log[-1]
        evs = [e for e in m.model.perception.recent_events(4) if e['modality'] == 'audio']
        cm = m.contract.concept_mgr()
        if i < 8 or i % 4 == 0:
            print('  t=%2d l0=%2d clu=%3d con=%d  aev=%d tags=%s'
                  % (i, lg['l0'], lg['clusters'], lg['concepts'], len(evs),
                     [e['tags'] for e in evs][:2]))
    cs = m.contract.concepts()
    print('  概念 %d: %s' % (len(cs), [(c, v.get('attrs', {}).get('audio')) for c, v in cs.items()]))


if __name__ == '__main__':
    run(False, 300.0, 24)
    run(True, 300.0, 24)
