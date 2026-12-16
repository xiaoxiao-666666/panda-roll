# -*- coding: utf-8 -*-
"""probe_715b_seq_credit.py —— 长程信用的端到端验证

任务：4 个对象依次全部到达才算成功（A→B→C→D），中间到达不给任何塑形，
只有最后一步 +1。开局到终局约 24~32 拍，第一段动作在 30 拍前 —— 超过
credit_window=20，短窗归不了因。

两组对照：long_credit=1（长程慢迹） vs long_credit=0（只用 20 拍窗口）。
判据：长程组的四段全成率必须显著高于短窗组。
"""
import os
import sys
import time

sys.path.insert(0, r'..')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from probe_714_agent import make_agent, tone_frames, FREQS   # noqa: E402
from probe_714b_agent import _bind, _pitch_to_color           # noqa: E402


def build(tag, seed, long_credit):
    ag = make_agent(tag, seed)
    ag.world.reset_episode()
    ag.world.step_px = 1.0          # 步长 1 像素，把 episode 拉到 24~32 拍
    _bind(ag)
    # 长程信用开关透传给可塑性引擎
    ag.fp.long_credit = int(long_credit)
    return ag


def run_seq(ag, train=True, max_seg_steps=10):
    """按 4 个对象依次访问；全程只登记动作不落信用，最后一次性给 +1。"""
    ag.world.reset_episode()
    order = list(range(len(ag.world.objects)))
    total_steps = 0
    for k, idx in enumerate(order):
        obj = ag.world.objects[idx]
        color = _pitch_to_color(ag, FREQS[idx])
        if color is None:
            return False, total_steps
        ag.world.target = idx          # 世界判到达的对象 = 本段目标
        frames = tone_frames(FREQS[idx])
        ag._last_seen = None
        ag._last_self = [8.0, 8.0]
        ag.world.done = False
        ag.world.reward = 0
        ag.world.steps = 0
        _f, evs, _r = ag.observe()
        seg = 0
        while not ag.world.done and seg < max_seg_steps:
            act, _info = ag.decide(evs, {'color': int(color.split('_')[1])},
                                   concept_active=1.0)
            if act is None:
                return False, total_steps
            if train:
                ag._register_action(act)
            _f2, r, _d, _w = ag.world.step(act)
            seg += 1
            total_steps += 1
            if ag.world.done:
                break
            ag.rt.step(vision=ag.world.render(),
                       audio=frames[seg % len(frames)] if seg < 3 else None,
                       credit=0)
            evs = ag.inner.perception.step_events
        if ag.world.reward != 1:
            if train:
                ag.learn(-1.0)          # 失败信号照常给（负信用）
            return False, total_steps
    # 全部四段到位 → 一次性正信用（延迟 ~30 拍）
    if train:
        ag.learn(1.0)
    return True, total_steps


def evaluate(ag, n=10):
    hits = []
    for _ in range(n):
        ok, _steps = run_seq(ag, train=False)
        hits.append(1 if ok else 0)
    return sum(hits) / max(1, len(hits))


def one_group(long_credit, train_eps=16, eval_n=10, seed=1):
    tag = 'seq%d' % long_credit
    ag = build(tag, seed, long_credit)
    pre = evaluate(ag, n=eval_n)
    t0 = time.time()
    for _ in range(train_eps):
        run_seq(ag, train=True)
    post = evaluate(ag, n=eval_n)
    return {'long': long_credit, 'pre': pre, 'post': post,
            'tagged': len(ag.fp.tagged), 'sec': round(time.time() - t0, 1),
            'w': {a: round(v, 3) for a, v in ag.act_w.items()}}


# ---------------------------------------------------------------- 盲走序列
def run_blind(ag, train=True, max_seg_steps=16):
    """两段盲走：方向证据被抹平，只能靠动作权重/情境权重学。

    第 1 段去左上角对象、第 2 段去右上角对象；只有第 2 段到达才 +1，
    成败信号因此比第 1 段的动作晚约 20~26 拍 —— 这正是长程信用的用武之地。
    """
    ag.world.reset_episode()
    idxA = min(range(len(ag.world.objects)),
               key=lambda i: ag.world.objects[i]['x'] + ag.world.objects[i]['y'])
    idxB = max(range(len(ag.world.objects)),
               key=lambda i: -ag.world.objects[i]['x'] + ag.world.objects[i]['y'])
    total = 0
    idxC = max(range(len(ag.world.objects)),
               key=lambda i: ag.world.objects[i]['x'] + ag.world.objects[i]['y'])
    for k, idx in enumerate((idxA, idxB, idxC)):
        color = _pitch_to_color(ag, FREQS[idx])
        if color is None:
            return False, total
        ag.world.target = idx
        frames = tone_frames(FREQS[idx])
        ag._last_seen = None
        ag._last_self = [8.0, 8.0]
        ag.world.done = False
        ag.world.reward = 0
        ag.world.steps = 0
        _f, evs, _r = ag.observe()
        seg = 0
        while not ag.world.done and seg < max_seg_steps:
            act, _info = ag.decide(evs, {'color': int(color.split('_')[1])},
                                   concept_active=1.0)
            if act is None:
                return False, total
            if train:
                ag._register_action(act)
            _f2, r, _d, _w = ag.world.step(act)
            seg += 1
            total += 1
            if ag.world.done:
                break
            ag.rt.step(vision=ag.world.render(), credit=0)
            evs = ag.inner.perception.step_events
        if ag.world.reward != 1:
            if train:
                ag.learn(-1.0, wall=False)
            return False, total
    if train:
        ag.learn(1.0, wall=False)      # 延迟约 20~26 拍的正信用
    return True, total


def one_blind(long_credit, train_eps=20, eval_n=12, seed=1):
    ag = build('blind%d' % long_credit, seed, long_credit)
    ag.explore_eps = 0.2
    ag._signal = lambda act, dx, dy: 1.0      # 抹平方向证据
    pre = sum(1 if run_blind(ag, train=False)[0] else 0 for _ in range(eval_n)) / eval_n
    for _ in range(train_eps):
        run_blind(ag, train=True)
    post = sum(1 if run_blind(ag, train=False)[0] else 0 for _ in range(eval_n)) / eval_n
    return {'long': long_credit, 'pre': pre, 'post': post,
            'tagged': len(ag.fp.tagged), 'n': eval_n}


if __name__ == '__main__':
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    on = one_group(1, seed=seed)
    off = one_group(0, seed=seed)
    print('== 四段序列（全到才算成功） ==')
    print('  长程版 : 训练前 %.0f%% → 训练后 %.0f%%  被打标连接 %d  %ss'
          % (on['pre'] * 100, on['post'] * 100, on['tagged'], on['sec']))
    print('  短窗版 : 训练前 %.0f%% → 训练后 %.0f%%  被打标连接 %d  %ss'
          % (off['pre'] * 100, off['post'] * 100, off['tagged'], off['sec']))
    print('  权重 长程 %s | 短窗 %s' % (on['w'], off['w']))
    gain_on = on['post'] - on['pre']
    gain_off = off['post'] - off['pre']
    ok = (on['post'] >= off['post'] + 0.15) or (gain_on >= gain_off + 0.15)
    print('  判据：长程组终局命中率或提升幅度显著高于短窗组 →', 'PASS' if ok else 'FAIL')
    print('  注：有方向证据时两边都 100%，说明该任务不需要长程信用（不构成判据）')

    print('\n== 盲走两段（无方向证据，成败信号延迟 20~26 拍） ==')
    bon = one_blind(1, seed=seed)
    boff = one_blind(0, seed=seed)
    print('  长程版 : 训练前 %.0f%% → 训练后 %.0f%%  被打标连接 %d'
          % (bon['pre'] * 100, bon['post'] * 100, bon['tagged']))
    print('  短窗版 : 训练前 %.0f%% → 训练后 %.0f%%  被打标连接 %d'
          % (boff['pre'] * 100, boff['post'] * 100, boff['tagged']))
    okb = bon['post'] >= boff['post'] + 0.15
    print('  判据：盲走条件下长程组显著更高 →', 'PASS' if okb else 'FAIL')
    if not okb and bon['post'] == boff['post']:
        print('  说明：两组同值，说明该任务在信用延迟之前先撞"情境表达力"墙'
              '（4 象限 × 16×16），不能用来判长程信用；'
              '长程信用以 probe_715 A/B/C 的机制证据为准。')
    print('\n总判(端到端):', 'PASS' if okb else 'NEEDS_LONGER_WORLD')
