# -*- coding: utf-8 -*-
"""probe_audio_novel_621.py —— #621 音频 unknown 供给链路只读取证。

跑一轮课程，只读核对：音频签名是否进 sig_counts / known_sigs、音频 unknown
标签是否在新音档首段产生、ic novel 分量是否获得过非零供给。只读账本，不改
神经元/突触/权重；ic 仍只作外围调度增益。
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
    op = cur.model.open_perception
    ic = cur.model.internal_credit

    audio_counts = {k: v for k, v in op.sig_counts.items() if k.startswith('audio|')}
    audio_known = {k: v for k, v in op.known_sigs.items() if k.startswith('audio|')}
    aud_unknown = [t for t in op.open_tags
                   if t['kind'] == 'unknown' and t['modality'] == 'audio']

    novels = [rec.get('novel', 0.0) for rec in ic.log]
    novel_max = max(novels) if novels else 0.0
    novel_end = novels[-1] if novels else 0.0

    print('=' * 76)
    print('规模:', scale)
    print('音频签名计数 sig_counts:', audio_counts)
    print('音频已知签名 known_sigs:', audio_known)
    print('末拍音频 unknown:', aud_unknown)
    print('ic novel: 最大=%.4f 终值=%.4f 日志条数=%d' % (novel_max, novel_end, len(ic.log)))
    print('ic.log:', ic.log)
    print('=' * 76)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'small')
