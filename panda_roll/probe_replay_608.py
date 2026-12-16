# -*- coding: utf-8 -*-
"""probe_replay_608.py — 只读探针：定位核心重放片段为何全程未归档。

不改动任何状态；逐阶段 dump replay 引擎触发三条件（静默/能量/冷却）、
事件缓冲能量、已归档片段数。区分：机制缺口 vs 参数/素材缺口。
"""
import os
from train_curriculum import Curriculum, SCALES


def main():
    cur = Curriculum(out_dir='outputs/curriculum', seed=20261209,
                     scale_name='small',
                     core_overrides=SCALES['small']['core_overrides'])
    stages = [
        ('S1 入门蓝圆', 18, cur._ev_s1_blue, None),
        ('S2 入门红方', 16, cur._ev_s2_square, None),
        ('S3 入门三角', 16, cur._ev_s3_triangle, None),
        ('S4 间隔巩固首轮', 28, cur._ev_s4_spaced1, None),
        ('S5 组合同框', 24, cur._ev_s5_trio, None),
        ('S6 对比冲突', 16, cur._ev_s6_conflict, cur._credit_conflict),
        ('S7 间隔巩固二轮', 24, cur._ev_s7_spaced2, None),
        ('S8 间隔巩固三轮', 24, cur._ev_s8_spaced3, None),
        ('S9 蓝圆任务闭环', 24, cur._ev_s8_blue_task, cur._credit_hit_blue),
        ('S10 三角弱侧复习', 22, cur._ev_s9_weak_review, cur._credit_weak_ask),
        ('S11 蓝圆复查', 16, cur._ev_s10_recheck, cur._credit_hit_blue),
    ]
    for label, steps, ev_fn, credit_fn in stages:
        cur.run_stage(label, steps, ev_fn, credit_fn)
        rp = cur.model.model.core.replay
        triggered, reason = rp.trigger_check()
        energies = [round(e['energy'], 2) for e in rp.event_buffer]
        # 片段提取可行性：事件年龄分布
        ages = [cur.t - e['t0'] for e in rp.event_buffer]
        ok_age = [a for a in ages if rp.min_event_age <= a <= rp.max_event_age]
        raw = [(e['event_id'], e['t0'], cur.t - e['t0'], round(e['energy'], 2))
               for e in rp.event_buffer]
        print('-' * 76)
        print(label)
        print('  trigger: %s | silence=%d/%d energy=%.2f/%.2f cooldown=%s'
              % (triggered, reason['silence'], reason['min_silence'],
                 reason['energy_recent'], reason['energy_thresh'], reason['cooldown_ok']))
        print('  raw events=(id,t0,age,energy) %s' % raw)
        print('  min_age=%d max_age=%d 可重放年龄=%d/%d'
              % (rp.min_event_age, rp.max_event_age, len(ok_age), len(ages)))
        print('  archived segments=%d replay_count=%d replay_active=%s'
              % (len(rp.segments), rp.replay_count, rp.replay_active))
        seg = rp.extract_event_segment()
        print('  extract -> %s' % (seg['event_id'] if seg else None))


if __name__ == '__main__':
    main()
