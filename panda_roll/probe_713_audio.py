# -*- coding: utf-8 -*-
"""#713 听觉三项：三音同时 / 音色维度 / 同形同色多实例。

A 三音同时：300+600+900 Hz 叠加同一帧。分别用 audio_max_voices=2 与 3 跑，
  看立出的纯听觉概念数与音高身份数（判据：概念 attrs['pitch'] 去重集合）。
B 音色维度：同音高 400 Hz，纯正弦 vs 加二三次谐波（rich）。看是否分为两个身份，
  以及同一音色重复出现时是否稳定不新增。
C 同形同色多实例：两个完全相同的圆（同形状同颜色、位置不同）同场。看是否
  单概念 + instances 记录 ≥2 个位置槽（同身份多实例，而不是多概念）。

用法：python probe_713_audio.py [seed]
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, r'..')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import SCALES, _make_tone  # noqa: E402
from model import TENNGeneralModel  # noqa: E402
from probe_709_concept_capacity import scaled_conn_prob  # noqa: E402
from probe_710_concurrent import scene  # noqa: E402

OUT = os.path.join(HERE, 'outputs', 'aud713')
os.makedirs(OUT, exist_ok=True)

FRAME_LEN = 200
SR = 8000


def tone(freq, n=16, amp=1.0):
    return [w * amp for w in _make_tone(freq, n_steps=n, frame_len=FRAME_LEN, sr=SR)]


def mix(*waves):
    """多声部叠加：逐帧相加后归一，避免削顶把波形拍平成方波。"""
    n = min(len(w) for w in waves)
    out = []
    for i in range(n):
        s = sum(w[i] for w in waves)
        peak = float(np.max(np.abs(s))) or 1.0
        out.append((s / peak) * 0.5)
    return out


def rich(freq, n=16):
    """同一基频 + 二三次谐波：音高不变、音色变（timbre_rich 口径）。"""
    base = _make_tone(freq, n_steps=n, frame_len=FRAME_LEN, sr=SR)
    h2 = _make_tone(freq * 2.0, n_steps=n, frame_len=FRAME_LEN, sr=SR)
    h3 = _make_tone(freq * 3.0, n_steps=n, frame_len=FRAME_LEN, sr=SR)
    out = []
    for i in range(n):
        s = base[i] + 0.5 * h2[i] + 0.33 * h3[i]
        peak = float(np.max(np.abs(s))) or 1.0
        out.append((s / peak) * 0.5)
    return out


def make(tag, seed=1, voices=3):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov.update({'ts_enabled': False, 'open_pitch': True, 'open_geo': True,
               'open_color': True, 'vis_h': 16, 'vis_w': 16,
               'audio_max_voices': voices,
               'layer_sizes': [88, 96, 96, 24, 32, 12],
               'conn_prob': scaled_conn_prob(96),
               'max_total_conn': 600000, 'max_clusters': 4096,
               'cluster_ttl': 3000})
    d = os.path.join(OUT, tag)
    os.makedirs(d, exist_ok=True)
    return TENNGeneralModel(out_dir=d, seed=seed, core_overrides=ov)


def feed_audio(m, t, frames, n=16):
    for i in range(n):
        m.step(t, {'audio': frames[i % len(frames)]}, credit=0)
        t += 1
    return t


def audio_ids(m):
    """纯听觉/含听觉概念的身份读数。

    概念属性里音高存在 attrs['audio']（值形如 'p9'），不是 attrs['pitch']；
    早期这个读数口径写错，导致「音高身份」恒为空、被误读成'没分出声部'。
    """
    out = []
    for cid, oc in m.contract.concept_mgr().concepts.items():
        a = oc.get('attrs') or {}
        pitch = a.get('audio') or a.get('pitch')
        if pitch or a.get('timbre'):
            out.append((cid, pitch, a.get('timbre')))
    return out


def part_a(seed):
    res = {}
    for voices in (2, 3):
        m = make('tri_v%d' % voices, seed, voices=voices)
        chord = mix(tone(300.0), tone(600.0), tone(900.0))
        t = 0
        t = feed_audio(m, t, chord, 80)
        t = feed_audio(m, t, [_make_tone(300.0)[0]] * 1, 2)   # 静默过渡 2 拍
        t = feed_audio(m, t, chord, 40)
        ids = audio_ids(m)
        pitches = sorted({p for _c, p, _tb in ids if p})
        res['v%d_n' % voices] = len(ids)
        res['v%d_pitch' % voices] = pitches
    return res


def part_b(seed):
    m = make('timbre', seed, voices=3)
    pure = tone(400.0)
    rc = rich(400.0)
    t = 0
    t = feed_audio(m, t, pure, 60)
    n_pure = len(m.contract.concepts())
    t = feed_audio(m, t, [_make_tone(300.0)[0]], 2)
    t = feed_audio(m, t, rc, 60)
    n_rich = len(m.contract.concepts())
    t = feed_audio(m, t, pure, 24)          # 回到纯音：应回到旧身份，不新增
    n_back = len(m.contract.concepts())
    ids = audio_ids(m)
    return {'n_pure': n_pure, 'n_rich': n_rich, 'n_back': n_back,
            'ids': [(c, p, tb) for c, p, tb in ids],
            'split': n_rich > n_pure, 'stable': n_back <= n_rich}


def part_c(seed):
    m = make('multiinst', seed, voices=3)
    a = [('circle', 1, 5.0, 8.0, 2.5), ('circle', 1, 11.0, 8.0, 2.5)]
    fr = scene(a, 16)
    t = 0
    for _ in range(40):
        m.step(t, {'vision': fr}, credit=0)
        t += 1
    n = len(m.contract.concepts())
    inst = []
    for cid, oc in m.contract.concept_mgr().concepts.items():
        inst.append((cid, len(oc.get('instances') or {}), (oc.get('attrs') or {}).get('vision_color')))
    return {'concepts': n, 'instances': inst}


if __name__ == '__main__':
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    t0 = time.time()
    a = part_a(seed)
    print('A 三音同时：voices=2 立 %d 个听觉概念 音高身份 %s | voices=3 立 %d 个 音高身份 %s'
          % (a['v2_n'], a['v2_pitch'], a['v3_n'], a['v3_pitch']))
    b = part_b(seed)
    print('B 音色：纯音 %d 概念 → 同音高rich %d 概念 → 回纯音 %d 概念；音色分身份 %s 旧身份保持 %s'
          % (b['n_pure'], b['n_rich'], b['n_back'],
             'Y' if b['split'] else 'N', 'Y' if b['stable'] else 'N'))
    print('   身份读数 %s' % (b['ids'],))
    c = part_c(seed)
    print('C 同形同色两实例：概念 %d 个，实例槽 %s' % (c['concepts'], c['instances']))
    print('用时 %.1fs' % (time.time() - t0))

