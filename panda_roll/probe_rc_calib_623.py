# -*- coding: utf-8 -*-
"""probe_rc_calib_623.py —— #623 推理侧外围校准隔离对照（真实闭环）。

基线默认 ReasoningCore 参数 vs 校准参数（温度/背景抑制），三规模各跑一轮，
对比 conf / margin / abstain。隔离参数边际：两次独立模型，不改核心 LIF/STDP/
信用规则；外围校准只调推理侧 WTA 读数，不写权重、不直连判别通路。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_curriculum import Curriculum, SCALES  # noqa: E402


def run_one(scale, rc_overrides):
    ov = dict(SCALES[scale]['core_overrides'])
    ov.update(rc_overrides)
    cur = Curriculum(out_dir='outputs/curriculum', seed=20261209,
                     scale_name=scale, core_overrides=ov)
    cur.run_round(0)
    m = cur.model
    rc = m.reasoning_core
    base = m.model
    return {
        'conf': round(float(base.reasoning_confidence), 4),
        'margin': round(float(rc.last_margin), 4),
        'abstain': bool(base.meta_states.get('abstain', False)),
        'winner': rc.last_winner,
    }


def main():
    groups = [
        ('默认固化', {}),
    ]
    print('=' * 92)
    print('%-10s %-12s %-10s %-10s %-9s %-8s' % ('规模', '组', 'conf', 'margin', 'abstain', 'winner'))
    for scale in ('small', 'large', 'xlarge'):
        for name, ov in groups:
            r = run_one(scale, ov)
            print('%-10s %-12s %-10s %-10s %-9s %-8s' % (
                scale, name, r['conf'], r['margin'], r['abstain'], r['winner']))
    print('=' * 92)


if __name__ == '__main__':
    main()
