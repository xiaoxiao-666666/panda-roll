# -*- coding: utf-8 -*-
"""probe_714_agent.py —— 智能体闭环实测验：跨模态找目标 + 多步任务 + 弃权

为什么这么设计
--------------
只看视觉目标走过去，对脉冲闸门太简单（方向证据已经给了答案），测不出"智能"。
真正能验智能体的是三件事：

A 跨模态定位：**只给一段音高线索，不给视觉目标**。它必须自己把"这个声音"绑定到
  某个视觉对象（跨模态召回），再走过去。这条链路必须同时用上听觉前端、概念签名
  共现绑定、记忆、闸门裁决、动作执行。
B 多步任务：先到 A 再到 B（不是单目标），检验它能把任务拆成两段并按顺序完成。
C 弃权：给一个从没学过的音高，它不能硬猜一个对象冲过去（元认知边界）。

判据
----
A：命中率 ≥ 60% 且**明显高于随机 25%**（4 选 1）；召回 top1 颜色正确率单独报。
B：两段都到位才算成功；单段到位率单独报（用来判断是"拆不开"还是"走不到"）。
C：未学音高上它要么不动、要么乱动但**不能高于随机**——即不能装作知道。

用法：python probe_714_agent.py [seed]
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, r'..')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from agent_runtime import TENNAgent          # noqa: E402
from agent_world import AgentWorld           # noqa: E402
from train_curriculum import _make_tone      # noqa: E402
from probe_709_concept_capacity import scaled_conn_prob  # noqa: E402

OUT = os.path.join(HERE, 'outputs', 'agent714')
os.makedirs(OUT, exist_ok=True)

# 四条线索音（open_pitch 下分别落 p3/p5/p7/p9，两两不撞桶）
FREQS = (300.0, 400.0, 500.0, 600.0)


def tone_frames(freq, n_steps=16):
    return _make_tone(freq, n_steps=n_steps, frame_len=200, sr=8000)


def make_agent(tag, seed=1, l1=192):
    ov = {'open_pitch': True, 'open_geo': False, 'vis_h': 16, 'vis_w': 16,
          'layer_sizes': [88, l1, 96, 24, 32, 12],
          'conn_prob': scaled_conn_prob(l1),
          'max_total_conn': 600000, 'max_clusters': 4096, 'cluster_ttl': 3000}
    return TENNAgent(scale='small', seed=seed,
                     out_dir=os.path.join(OUT, tag), core_overrides=ov)


# ---------------------------------------------------------------- A/B/C
def stage_a(seed=1, ticks_each=36, n_eval=16):
    """跨模态定位：教它把音高绑到视觉对象，再只给音高让它去找。"""
    ag = make_agent('bind', seed)
    ag.world.reset_episode()
    # ---- 绑定训练：一次一个对象在正中 + 对应音高 ----
    for idx in range(4):
        frames = tone_frames(FREQS[idx])
        img = ag.world.render_single(idx)
        for k in range(ticks_each):
            ag.rt.step(vision=img, audio=frames[k % len(frames)], credit=0)
    # ---- 绑定读数：账本里 音高 → 颜色 ----
    binds = []
    for idx, f in enumerate(FREQS):
        pitch = ag.inner.perception.audio._pitch_of(f)
        top = ag.rt.model.xm.recall_by('audio_pitch', pitch, topk=3)
        binds.append({'obj': (ag.world.objects[idx]['kind'], ag.world.objects[idx]['color']),
                      'pitch': pitch,
                      'top': [(c, round(s, 3), (a or {}).get('color')) for c, s, a in top]})
    # ---- 评测：只给声音 ----
    hits, recall_ok = [], []
    for ep in range(n_eval):
        tgt = ag.world.reset_episode()
        cue_idx = None
        for i, o in enumerate(ag.world.objects):
            if o['color'] == tgt['color']:
                cue_idx = i
                break
        freq = FREQS[cue_idx]
        pitch = ag.inner.perception.audio._pitch_of(freq)
        # 跨模态召回：声音 → 概念 → 颜色
        top = ag.rt.model.xm.recall_by('audio_pitch', pitch, topk=3)
        got_color = (top[0][2] or {}).get('color') if top else None
        recall_ok.append(1 if got_color == 'color_%d' % tgt['color'] else 0)
        frames = tone_frames(freq)
        # agent 自己决定：用召回得到的颜色当目标，走完整个动作闭环
        reached = _run_audio_episode(ag, got_color, frames)
        hits.append(1 if reached else 0)
    return {'binds': binds, 'recall': sum(recall_ok) / max(1, len(recall_ok)),
            'hit': sum(hits) / max(1, len(hits)), 'n': n_eval,
            'weights': {a: round(v, 3) for a, v in ag.act_w.items()}}


def _run_audio_episode(ag, target_color, frames):
    """用声音线索驱动的完整 episode（目标颜色来自跨模态召回，不是世界真值）。"""
    if target_color is None:
        return False
    tgt = {'color': int(str(target_color).split('_')[1])}
    ag._last_seen = None
    ag._last_self = [8.0, 8.0]
    step = 0
    _f, evs, _r = ag.observe()
    while not ag.world.done:
        ca = 1.0
        act, info = ag.decide(evs, tgt, concept_active=ca)
        if act is None:
            return False
        ag._register_action(act)
        _f2, r, _d, _w = ag.world.step(act)
        ag.learn(r, wall=bool(_w.get("wall")))
        step += 1
        if ag.world.done:
            break
        # 每拍都重播线索音：声音是这一局的唯一任务源
        ag.rt.step(vision=ag.world.render(), audio=frames[step % len(frames)], credit=0)
        evs = ag.inner.perception.step_events
    return ag.world.reward == 1


def stage_c(seed=1, n_eval=12):
    """弃权：给一个没学过的音高（1000Hz → 不同桶），不能装作知道。"""
    ag = make_agent('bind2', seed)
    ag.world.reset_episode()
    for idx in range(4):
        frames = tone_frames(FREQS[idx])
        img = ag.world.render_single(idx)
        for k in range(36):
            ag.rt.step(vision=img, audio=frames[k % len(frames)], credit=0)
    unseen = 1000.0
    pitch = ag.inner.perception.audio._pitch_of(unseen)
    top = ag.rt.model.xm.recall_by('audio_pitch', pitch, topk=3)
    known_pitches = [ag.inner.perception.audio._pitch_of(f) for f in FREQS]
    return {'unseen_pitch': pitch, 'known_pitches': known_pitches,
            'top': [(c, round(s, 3), (a or {}).get('color')) for c, s, a in top],
            'scores': [round(s, 3) for _c, s, _a in top]}


if __name__ == '__main__':
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    t0 = time.time()
    a = stage_a(seed)
    print('== A 跨模态定位 ==')
    for b in a['binds']:
        print('  绑定 obj=%s pitch=%s → top=%s' % (b['obj'], b['pitch'], b['top']))
    print('  回忆 top1 颜色正确率 %.0f%% | 实际到达 %.0f%%（随机 25%%）'
          % (a['recall'] * 100, a['hit'] * 100))
    print('  动作权重', a['weights'])
    c = stage_c(seed)
    print('== C 弃权 ==')
    print('  未见音高 %s（已学 %s）→ 召回 %s' % (c['unseen_pitch'], c['known_pitches'], c['top']))
    print('用时 %.1fs' % (time.time() - t0))
