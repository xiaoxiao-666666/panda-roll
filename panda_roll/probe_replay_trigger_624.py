# -*- coding: utf-8 -*-
"""probe_replay_trigger_624.py —— 核心重放触发门槛只读诊断（#624，不改主链）。

跑完一轮课程，读核心 replay 引擎：事件缓冲长度、已归档片段数、触发三条件
（静默/能量/冷却）实测值与阈值，定位 segments=0 卡在哪个条件。只读账本。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_curriculum import Curriculum, SCALES  # noqa: E402


def main(scale='large'):
    ov = SCALES[scale]['core_overrides']
    cur = Curriculum(out_dir='outputs/curriculum', seed=20261209,
                     scale_name=scale, core_overrides=ov)
    cur.run(1)
    rp = cur.model.contract.core().replay

    evs = list(rp.event_buffer)
    energies = [float(e.get('energy', 0.0)) for e in evs]
    trig, reason = rp.trigger_check()
    print('=' * 80)
    print('规模=%s  步数=%d' % (scale, cur.t))
    print('事件缓冲=%d  归档片段=%d  replay_count=%d  replay_active=%s' % (
        len(evs), len(rp.segments), rp.replay_count, rp.replay_active))
    print('触发判定: triggered=%s' % trig)
    print('  silence=%.0f / min_silence=%d  -> %s' % (
        reason['silence'], reason['min_silence'],
        reason['silence'] >= reason['min_silence']))
    print('  energy_recent=%.3f / energy_thresh=%.2f -> %s' % (
        reason['energy_recent'], reason['energy_thresh'],
        reason['energy_recent'] >= reason['energy_thresh']))
    print('  cooldown_ok=%s  (t=%d last_replay_end=%d cooldown=%d)' % (
        reason['cooldown_ok'], rp.t, rp.last_replay_end, rp.cooldown))
    if energies:
        print('  事件能量: min=%.3f mean=%.3f max=%.3f' % (
            min(energies), sum(energies) / len(energies), max(energies)))
    print('  事件年龄: min=%d max=%d' % (
        min(e['t0'] for e in evs), max(e['t0'] for e in evs)))
    print('=' * 80)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'large')
