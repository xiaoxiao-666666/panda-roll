# -*- coding: utf-8 -*-
"""probe_silence_replay_624.py —— 静默窗触发核心重放隔离对照（#624，不改主链）。

假设：核心重放触发卡在静默门槛（silence<min_silence），课程连续喂输入导致
segments=0。本探针先跑入门段喂素材，再插入一段无输入静默步，观察核心重放
是否触发归档（segments/replay_count/trigger）。只读账本，不改参数/权重。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_curriculum import Curriculum, SCALES  # noqa: E402


def snapshot(rp):
    evs = list(rp.event_buffer)
    trig, reason = rp.trigger_check()
    return {
        'buf': len(evs), 'seg': len(rp.segments), 'replay_count': rp.replay_count,
        'replay_active': rp.replay_active, 'trigger': trig,
        'silence': reason['silence'], 'min_silence': reason['min_silence'],
        'energy': round(reason['energy_recent'], 2),
        'cooldown_ok': reason['cooldown_ok'],
    }


def main(scale='large', silence_steps=30):
    ov = SCALES[scale]['core_overrides']
    cur = Curriculum(out_dir='outputs/curriculum', seed=20261209,
                     scale_name=scale, core_overrides=ov)
    rp = cur.model.contract.core().replay

    # 跑入门段 S1-S3 喂素材
    for label, steps, fn, _ in cur._stage_plan()[:3]:
        cur.run_stage(label, steps, fn, None)

    before = snapshot(rp)
    print('=' * 80)
    print('规模=%s  静默前（入门段后）: %s' % (scale, before))

    # 插入静默窗（无输入步）
    for _ in range(silence_steps):
        cur.model.step(cur.t, {}, credit=0)
        cur.t += 1

    after = snapshot(rp)
    print('静默 %d 步后: %s' % (silence_steps, after))
    print('归档片段增量=%d  replay_count=%d' % (
        after['seg'] - before['seg'], after['replay_count']))
    print('=' * 80)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'large',
         int(sys.argv[2]) if len(sys.argv) > 2 else 30)
