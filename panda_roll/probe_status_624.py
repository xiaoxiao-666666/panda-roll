# -*- coding: utf-8 -*-
"""probe_status_624.py —— 商用闭环卡点只读盘点（#624，不改主链）。

三规模各跑一轮课程，汇总置信/abstain/概念/命名/part_of/临时边/s 爬坡/
弱侧重放/新奇/fam_trace/重放片段/探测收口，分层标注卡点。只读账本。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_curriculum import Curriculum, SCALES  # noqa: E402

KEYS = [
    ('end_concepts', '概念'), ('end_named', '命名'),
    ('end_confidence', '置信'), ('end_abstain', 'abstain'),
    ('end_part_of', 'part_of'), ('end_n_prov', '临时边'),
    ('end_prov_expired', '过期'), ('end_phase_s', 's爬坡'),
    ('end_weak_replays', '弱侧重放'), ('end_short_replays', '短窗重放'),
    ('end_novel', '新奇'), ('end_fam_trace', 'fam_trace'),
    ('end_probe_same', '探测同源'), ('end_probe_novel', '探测新奇'),
    ('end_probe_locked', '探测锁存'),
]


def main():
    print('=' * 104)
    hdr = '规模'.ljust(9) + ''.join(lab.ljust(11) for _, lab in KEYS)
    print(hdr)
    for scale in ('small', 'large', 'xlarge'):
        ov = SCALES[scale]['core_overrides']
        cur = Curriculum(out_dir='outputs/curriculum', seed=20261209,
                         scale_name=scale, core_overrides=ov)
        s = cur.run(1)
        row = scale.ljust(9)
        for k, _ in KEYS:
            v = s.get(k)
            if isinstance(v, float):
                v = round(v, 4)
            row += str(v).ljust(11)
        print(row)
        cap = s.get('capacity', {})
        print('  容量: 神经元=%d 连接=%d 集群=%d 重放片段=%d | 类别=%s' % (
            cap.get('n_neurons'), cap.get('n_connections'),
            cap.get('n_clusters'), cap.get('n_replay_segments'),
            s.get('end_categories')))
    print('=' * 104)


if __name__ == '__main__':
    main()
