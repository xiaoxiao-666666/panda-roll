# -*- coding: utf-8 -*-
"""probe_714b_agent.py —— 智能体硬测：线索中断 / 两段序列 / 纯动作通路学习

A 段（probe_714）证明的是"知道目标就能走到"，方向证据给了答案。
本文件专测三件更硬的事：

D 线索中断：只在前 8 拍给声音，之后静默。它必须靠**对象恒常记忆**把目标保持住
  继续走完。若停播就散，说明目标只是"每拍现算"，没有维持机制。
B 两段序列：声音先给对象1、走到后换对象2，两段都到位才算成功。
E 纯动作通路：**屏蔽方向证据**（动作信号恒 0，闸门增益 0），目标固定左上角，
  只能靠输出通路权重学出"该往哪走"。成功率必须从随机 25% 显著抬起来，
  否则说明"动作学习"是假的，之前的高命中全靠方向证据白送。

用法：python probe_714b_agent.py [seed]
"""
import os
import sys
import time

sys.path.insert(0, r'..')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from probe_714_agent import make_agent, tone_frames, FREQS  # noqa: E402
from agent_runtime import ACTIONS                           # noqa: E402

OUT = os.path.join(HERE, 'outputs', 'agent714')
os.makedirs(OUT, exist_ok=True)


def _bind(ag, ticks_each=36):
    for idx in range(4):
        frames = tone_frames(FREQS[idx])
        img = ag.world.render_single(idx)
        for k in range(ticks_each):
            ag.rt.step(vision=img, audio=frames[k % len(frames)], credit=0)


def _pitch_to_color(ag, freq):
    pitch = ag.inner.perception.audio._pitch_of(freq)
    top = ag.rt.model.xm.recall_by('audio_pitch', pitch, topk=2)
    return (top[0][2] or {}).get('color') if top else None


# --------------------------------------------------------------- D
def stage_d(seed=1, n_eval=12, cue_ticks=2):
    """线索中断：前 cue_ticks 拍有声音，之后静默，靠恒常记忆走完。"""
    ag = make_agent('gaze', seed)
    ag.world.reset_episode()
    # 把步长调成 1 像素，让 episode 真正拉长：静默段要跑 4~6 拍才算"停声后仍走完"。
    if hasattr(ag.world, 'step_px'):
        ag.world.step_px = 1.0
    _bind(ag)
    hits, drift = [], []
    for _ in range(n_eval):
        tgt = ag.world.reset_episode()
        # 选离自身最远的对象，保证 episode 足够长、能真进静默段
        selfp = [8.0, 8.0]
        ci = max(range(len(ag.world.objects)),
                 key=lambda i: (ag.world.objects[i]['x'] - selfp[0]) ** 2 +
                               (ag.world.objects[i]['y'] - selfp[1]) ** 2)
        color = _pitch_to_color(ag, FREQS[ci])
        ag.world.target = ci          # 世界判"到达"的对象必须是同一个，否则两边各走各的
        frames = tone_frames(FREQS[ci])
        ag._last_seen = None
        ag._last_self = [8.0, 8.0]
        step = 0
        muted_at = None
        _f, evs, _r = ag.observe()
        while not ag.world.done:
            act, info = ag.decide(evs, {'color': int(color.split('_')[1])},
                                  concept_active=1.0)
            if act is None:
                hits.append(0)
                break
            ag._register_action(act)
            _f2, r, _d, _w = ag.world.step(act)
            ag.learn(r, wall=bool(_w.get("wall")))
            step += 1
            if ag.world.done:
                break
            # 前 cue_ticks 拍有声，之后完全静默（不再注入任何音频）
            if step < cue_ticks:
                ag.rt.step(vision=ag.world.render(), audio=frames[step % len(frames)], credit=0)
            else:
                if muted_at is None:
                    muted_at = step
                ag.rt.step(vision=ag.world.render(), credit=0)
            evs = ag.inner.perception.step_events
        ok = ag.world.reward == 1
        hits.append(1 if ok else 0)
        drift.append({'steps': step, 'muted_at': muted_at, 'hit': ok,
                      'silent_ratio': round(max(0, step - (muted_at or step)) / max(1, step), 2)})
    return {'hit': sum(hits) / max(1, len(hits)), 'n': n_eval,
            'detail': drift[:4], 'weights': {a: round(v, 3) for a, v in ag.act_w.items()}}


# --------------------------------------------------------------- B
def stage_b(seed=1, n_eval=10):
    """两段序列：先对象1 → 再对象2，两段都到位算成功。"""
    ag = make_agent('serial2', seed)
    ag.world.reset_episode()
    _bind(ag)
    both, first_only, second_only = [], [], []
    for _ in range(n_eval):
        objs = ag.world.reset_episode()
        left = ag.world.objects
        i1 = int(ag.rng.randint(len(left)))
        i2 = (i1 + 1 + int(ag.rng.randint(len(left) - 1))) % len(left)
        ok1 = _goto(ag, left[i1], FREQS[i1], cue_steps=6)
        ok2 = _goto(ag, left[i2], FREQS[i2], cue_steps=6)
        both.append(1 if (ok1 and ok2) else 0)
        first_only.append(1 if ok1 else 0)
        second_only.append(1 if ok2 else 0)
        # 重摆一次场，避免对象位置一直不变
        ag.world.reset_episode()
    return {'both': sum(both) / max(1, len(both)),
            'first': sum(first_only) / max(1, len(first_only)),
            'second': sum(second_only) / max(1, len(second_only)),
            'n': n_eval}


def _goto(ag, obj, freq, cue_steps=6):
    """走到指定对象（目标颜色由跨模态召回给出）。"""
    color = _pitch_to_color(ag, freq)
    if color is None:
        return False
    frames = tone_frames(freq)
    ag._last_seen = None
    ag._last_self = [8.0, 8.0]
    ag.world.steps = 0
    ag.world.done = False
    ag.world.reward = 0
    ag.world.target = ag.world.objects.index(obj)
    step = 0
    _f, evs, _r = ag.observe()
    while not ag.world.done:
        act, _info = ag.decide(evs, {'color': int(color.split('_')[1])},
                               concept_active=1.0)
        if act is None:
            return False
        ag._register_action(act)
        _f2, r, _d, _w = ag.world.step(act)
        ag.learn(r, wall=bool(_w.get("wall")))
        step += 1
        if ag.world.done:
            break
        if step < cue_steps:
            ag.rt.step(vision=ag.world.render(), audio=frames[step % len(frames)], credit=0)
        else:
            ag.rt.step(vision=ag.world.render(), credit=0)
        evs = ag.inner.perception.step_events
    return ag.world.reward == 1


# --------------------------------------------------------------- E
def stage_e(seed=1, train_eps=24, eval_eps=12):
    """纯动作通路：屏蔽方向证据，只靠输出通路权重学。目标固定左上。"""
    ag = make_agent('blind', seed)
    ag.explore_eps = 0.4          # 起步必须敢试，否则永远选第一个动作
    ag.world.reset_episode()
    _bind(ag)

    orig_signal = ag._signal

    def blind_signal(act, dx, dy):
        return 1.0                # 每个方向给同等信号：方向信息被抹平，只剩象限上下文

    ag._signal = blind_signal

    def one(train):
        # 目标强制设在左上角对象（按坐标找）
        idx = min(range(len(ag.world.objects)),
                  key=lambda i: ag.world.objects[i]['x'] + ag.world.objects[i]['y'])
        ag.world.reset_episode()
        ag.world.target = idx
        ag._last_seen = None
        ag._last_self = [8.0, 8.0]
        _f, evs, _r = ag.observe()
        while not ag.world.done:
            act, _info = ag.decide(evs, ag.world.objects[idx], concept_active=1.0)
            if act is None:
                return False
            if train:
                ag._register_action(act)
            _f2, r, _d, _w = ag.world.step(act)
            if train:
                ag.learn(r, wall=bool(_w.get("wall")))
            if ag.world.done:
                break
            ag.rt.step(vision=ag.world.render(), credit=0)
            evs = ag.inner.perception.step_events
        return ag.world.reward == 1

    pre = [1 if one(False) else 0 for _ in range(eval_eps)]
    for _ in range(train_eps):
        one(True)
    post = [1 if one(False) else 0 for _ in range(eval_eps)]
    ag._signal = orig_signal
    best = None
    if (-1, -1) in ag.act_ctx:
        best = {a: round(v, 3) for a, v in ag.act_ctx[(-1, -1)].items()}
    return {'pre': sum(pre) / len(pre), 'post': sum(post) / len(post),
            'weights': {a: round(v, 3) for a, v in ag.act_w.items()},
            'ctx_left_up': best, 'n': eval_eps}


if __name__ == '__main__':
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    t0 = time.time()
    d = stage_d(seed)
    print('== D 线索中断 ==  到达 %.0f%%（随机 25%%，n=%d） 权重 %s'
          % (d['hit'] * 100, d['n'], d['weights']))
    print('   细节', d['detail'])
    b = stage_b(seed)
    print('== B 两段序列 ==  两段全成 %.0f%% | 第一段 %.0f%% | 第二段 %.0f%%（n=%d）'
          % (b['both'] * 100, b['first'] * 100, b['second'] * 100, b['n']))
    e = stage_e(seed)
    print('== E 纯情境权重 ==  训练前 %.0f%% → 训练后 %.0f%%（随机 25%%，n=%d）'
          % (e['pre'] * 100, e['post'] * 100, e['n']))
    print('   全局权重', e['weights'], '| 左上象限学出', e['ctx_left_up'])
    print('用时 %.1fs' % (time.time() - t0))
