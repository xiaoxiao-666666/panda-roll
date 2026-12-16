# -*- coding: utf-8 -*-
"""probe_audio_band_mix_622.py —— #622 音频档位混绑量化只读取证。

跑一轮课程，按概念身份 dump raw audio 各音档桶（low/mid/high）与占比，
定位 high 证据挂到哪些概念、混绑程度。只读账本，不改神经元/突触/权重。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_curriculum import Curriculum, SCALES  # noqa: E402


def main(scale='small'):
    ov = SCALES[scale]['core_overrides']
    cur = Curriculum(out_dir='outputs/curriculum', seed=20261209,
                     scale_name=scale, core_overrides=ov)
    cur.run_round(0)
    cm = cur.model.contract.concept_mgr()
    concepts = cur.model.contract.concepts()

    print('=' * 90)
    print('规模:', scale)
    print('%-5s %-26s %-10s %-10s %-10s %-10s' % (
        'cid', 'identity', 'low', 'mid', 'high', 'high占比'))
    for cid, oc in sorted(concepts.items()):
        attrs = oc.get('attrs', {})
        ident = (attrs.get('vision_shape'), attrs.get('vision_color'))
        raw = oc.get('raw', {}).get('audio', {})
        low = float(raw.get('low', 0.0))
        mid = float(raw.get('mid', 0.0))
        high = float(raw.get('high', 0.0))
        tot = low + mid + high + 1e-9
        print('%-5d %-26s %-10.2f %-10.2f %-10.2f %-10.3f' % (
            cid, str(ident), low, mid, high, high / tot))

    print('-' * 90)
    # 签名归一化口径对照：归一化后各档占比
    for cid, oc in sorted(concepts.items()):
        sig = oc.get('sig', {}).get('audio', {})
        attrs = oc.get('attrs', {})
        print('cid=%d ident=%s sig_audio=%s' % (
            cid, str((attrs.get('vision_shape'), attrs.get('vision_color'))),
            {k: round(v, 3) for k, v in sig.items()}))
    print('=' * 90)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'small')
