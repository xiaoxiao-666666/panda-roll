# -*- coding: utf-8 -*-
"""probe_audio_bands_614.py —— 只读验证：前端音频音高三分档是否独立成通道（#614）。

300Hz→low(chan 0)、650Hz→mid(chan 10)、800Hz→high(chan 19)；
三档标签互异、通道互异即前端编码可分。不写权重、不进判别通路。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'tenn_complete_model'))

from perception import AudioEncoder, AUD_N  # noqa: E402


def tone(freq, n_frames=4, frame_len=200, sr=8000):
    total = n_frames * frame_len
    t = np.arange(total) / sr
    w = (0.5 * np.sin(2.0 * np.pi * freq * t)).astype(np.float64)
    return [w[i * frame_len:(i + 1) * frame_len] for i in range(n_frames)]


def run_band(freq, expect_tag):
    p = AudioEncoder({})
    evs = []
    for i, frame in enumerate(tone(freq)):
        evs.extend(p.process(i, frame))
    onset = [e for e in evs if 'onset' in e['tags']]
    tag = onset[0]['tags'][0] if onset else None
    chan = onset[0]['channel'] if onset else None
    ok = tag == expect_tag
    print('  %dHz -> tag=%s chan=%s expect=%s %s'
          % (freq, tag, chan, expect_tag, 'PASS' if ok else 'FAIL'))
    return tag, chan, ok


def main():
    print('AUD_N=%d  三分档验证（low<450 / mid 450-700 / high>700）' % AUD_N)
    t300, c300, ok300 = run_band(300.0, 'low')
    t650, c650, ok650 = run_band(650.0, 'mid')
    t800, c800, ok800 = run_band(800.0, 'high')
    tags_distinct = len({t300, t650, t800}) == 3
    chans_distinct = len({c300, c650, c800}) == 3
    print('  三档标签互异=%s 通道互异=%s' % (tags_distinct, chans_distinct))
    all_ok = ok300 and ok650 and ok800 and tags_distinct and chans_distinct
    print('判定: %s' % ('PASS' if all_ok else 'FAIL'))
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
