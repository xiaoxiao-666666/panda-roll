# -*- coding: utf-8 -*-
"""probe_multirun_626.py —— 多轮课程复现，观察 part_of 临时边/s/迹爬坡趋势（只读采集）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_curriculum import Curriculum, SCALES  # noqa: E402


def main(scale='large', rounds=3):
    ov = SCALES[scale]['core_overrides']
    cur = Curriculum(out_dir='outputs/curriculum', seed=20261209,
                     scale_name=scale, core_overrides=ov)
    summary = cur.run(rounds=int(rounds))
    summaries = summary['round_summaries']
    print('=' * 92)
    print('规模=%s 轮数=%d 爬坡趋势（末拍 S11 复查读数）' % (scale, rounds))
    print('%-5s %-7s %-7s %-7s %-7s %-8s %-8s %-8s %-7s %-7s' %
          ('轮', '概念', 'part_of', '临时边', 's', 'fam_trace', '片段', '置信', 'margin', 'abstain'))
    for s in summaries:
        print('%-5d %-7d %-7d %-7d %-7.3f %-8.4f %-8d %-8.3f %-7.3f %-7s' %
              (s['round'], s['n_concepts'], s['n_part_of'], s['n_prov'],
               s['phase_s'], s['fam_trace'], s['n_replay_segments'],
               s['confidence'], s['margin'], s['abstain']))
    print('=' * 92)
    last = summaries[-1]
    print('末拍: 首任务=%s 弱侧=%s 复查=%s 旧任务保留=%s' %
          (last['first_task_identity'], last['weak_ask_identity'],
           last['recheck_identity'], last['old_task_retained']))
    print('弱侧重放=%d 短窗重放=%d 新奇=%.3f ic=%.3f' %
          (last['weak_replays'], last['short_replays'], last['novel'], last['ic']))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'large',
         int(sys.argv[2]) if len(sys.argv) > 2 else 3)
