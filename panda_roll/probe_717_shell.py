# -*- coding: utf-8 -*-
"""probe_717_shell.py —— 语言外壳验证（含"不越红线"证据）

A 解析：三条中文指令 → 结构化目标参数
B 闭环：用解析结果驱动智能体走到目标（语言只给目标，动作由本地脉冲闸门裁决）
C 叙述：把核心状态说成一句中文
D 红线：外壳调用前后，核心连接数 / 动作权重必须完全不变
E 长句与指代：远端在长句、指代、否定里能不能稳定抽出目标
F 红线（学习通路）：语言输入进入核心时，不产生"统计拟合"式的全局更新 ——
   只允许由环境事件共现驱动的连接变化，且外壳本身不写权重。
"""
import os
import sys

sys.path.insert(0, r'..')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from language_shell import ShellChain, COLOR_NAME  # noqa: E402
from probe_714_agent import make_agent               # noqa: E402
from probe_714b_agent import _bind                   # noqa: E402
from probe_714_agent import tone_frames, FREQS       # noqa: E402

CASES = [('去找红色的圆', 1, 'circle'),
         ('把绿色的方块拿过来', 2, 'square'),
         ('我要那个蓝色的菱形', 3, 'diamond'),
         ('随便看看，没有目标', None, None)]

# 长句 / 指代 / 否定：这些是 1.7B 本地模型过去处理不了、要靠远端的
LONG_CASES = [('桌上有一堆东西，你先别管别的，把左边那个绿色的方块给我拿过来', 2, 'square'),
              ('刚才说的那个蓝的，对，就是它，过去看看', 3, None),
              ('红色的圆和蓝色的菱形都行，但你先去红的那个', 1, 'circle'),
              ('别去碰黄色的方块，我要的是三角', None, 'triangle')]


def walk_to_color(ag, color, max_steps=30, cue_steps=2):
    obj = None
    for o in ag.world.objects:
        if int(o['color']) == int(color):
            obj = o
            break
    if obj is None:
        return False
    idx = ag.world.objects.index(obj)
    frames = tone_frames(FREQS[idx])
    ag.world.target = idx
    ag._last_seen = None
    ag._last_self = [8.0, 8.0]
    ag.world.done = False
    ag.world.reward = 0
    ag.world.steps = 0
    _f, evs, _r = ag.observe()
    step = 0
    while not ag.world.done and step < max_steps:
        act, _info = ag.decide(evs, {'color': int(color)}, concept_active=1.0)
        if act is None:
            return False
        ag._register_action(act)
        _f2, r, _d, w = ag.world.step(act)
        ag.learn(r, wall=bool(w.get('wall')))
        step += 1
        if ag.world.done:
            break
        if step < cue_steps:
            ag.rt.step(vision=ag.world.render(),
                       audio=frames[step % len(frames)], credit=0)
        else:
            ag.rt.step(vision=ag.world.render(), credit=0)
        evs = ag.inner.perception.step_events
    return ag.world.reward == 1


def _snap(ag):
    fp = ag.fp
    n = {k: len(getattr(fp, k)) for k in
         ('concept_links', 'wm_links', 'reasoning_links', 'output_links')}
    return {'n': n, 'w': dict(ag.act_w),
            'ctx': {k: dict(v) for k, v in ag.act_ctx.items()},
            'tagged': len(fp.tagged),
            'syn': ag.rt.model.model.core.synapse_count()}


if __name__ == '__main__':
    use_remote = os.environ.get('NO_REMOTE') != '1'
    sh = ShellChain(remote=use_remote, ollama=True)
    print('预热:', sh.warmup())

    print('== A 解析 ==')
    aok = 0
    for text, want_c, want_s in CASES:
        got = sh.parse(text)
        ok = (got['color'] == want_c and (want_s is None or got['shape'] == want_s))
        aok += 1 if ok else 0
        print('  「%s」→ color=%s shape=%s src=%s degraded=%s %s'
              % (text, got['color'], got['shape'], got.get('source'),
                 got['degraded'], 'OK' if ok else 'MISMATCH'))
    print('  解析正确 %d/%d' % (aok, len(CASES)))

    print('\n== E 长句 / 指代 / 否定 ==')
    eok = 0
    for text, want_c, want_s in LONG_CASES:
        got = sh.parse(text)
        ok = (got['color'] == want_c and (want_s is None or got['shape'] == want_s))
        eok += 1 if ok else 0
        print('  「%s…」→ color=%s shape=%s src=%s %s'
              % (text[:18], got['color'], got['shape'], got.get('source'),
                 'OK' if ok else 'MISMATCH'))
    print('  长句正确 %d/%d' % (eok, len(LONG_CASES)))

    ag = make_agent('shell', 1)
    ag.world.reset_episode()
    _bind(ag)
    print('\n== B 用语言驱动闭环 ==')
    bp = 0
    for text, want_c, want_s in CASES[:3]:
        got = sh.parse(text)
        if got['color'] is None:
            continue
        ag.world.reset_episode()
        ok = walk_to_color(ag, got['color'])
        bp += 1 if ok else 0
        print('  「%s」→ 目标色 %s(%s) 到达=%s'
              % (text, COLOR_NAME.get(got['color']), got['color'],
                 '是' if ok else '否'))

    print('\n== C 状态叙述 ==')
    state = {'target_color': 1, 'reached': True, 'steps': 4,
             'concepts': len(ag.rt.concepts())}
    d = sh.describe(state)
    print('  叙述「%s」 src=%s degraded=%s'
          % (d['text'], d.get('source'), d['degraded']))

    print('\n== D 红线：外壳不得改核心 ==')
    before = _snap(ag)
    for text, _c, _s in CASES + LONG_CASES:
        sh.parse(text)
        sh.describe({'target_color': 2, 'reached': False, 'steps': 9})
    after = _snap(ag)
    dok = (before['n'] == after['n'] and before['w'] == after['w']
           and before['ctx'] == after['ctx']
           and before['tagged'] == after['tagged']
           and before['syn'] == after['syn'])
    print('  连接数 %s → %s' % (before['n'], after['n']))
    print('  act_w 相同=%s | act_ctx 相同=%s | tagged %d → %d | 突触 %d → %d'
          % (before['w'] == after['w'], before['ctx'] == after['ctx'],
             before['tagged'], after['tagged'], before['syn'], after['syn']))
    print('  判据：外壳不碰任何权重 →', 'PASS' if dok else 'FAIL')

    print('\n== F 红线：语言只作外部输入，认知生长仍由环境事件驱动 ==')
    # 只喂语言、不喂任何视觉/音频、不给奖励：核心不得凭空生长出概念通路
    ag2 = make_agent('shell_langonly', 2)
    ag2.world.reset_episode()
    _bind(ag2)
    s0 = _snap(ag2)
    c0 = len(ag2.rt.concepts())
    for i in range(40):
        ag2.rt.step(text='红色的圆 绿色的方块 蓝色的菱形', credit=0)
    s1 = _snap(ag2)
    c1 = len(ag2.rt.concepts())
    fok = (s0['w'] == s1['w'] and s0['ctx'] == s1['ctx'])
    print('  纯语言 40 拍：概念 %d → %d | act_w 不变=%s | act_ctx 不变=%s'
          % (c0, c1, s0['w'] == s1['w'], s0['ctx'] == s1['ctx']))
    print('  判据：语言不驱动动作信用 →', 'PASS' if fok else 'FAIL')

    print('\n== G 降级 / 弃权 / 事实防编造 ==')
    # 不访问网络：直接把远端入口设为不可用，验证规则兜底确实接管。
    off = ShellChain(remote=True, ollama=False)
    off.remote = None
    r_off = off.parse('去找红色的圆')
    d_off = off.describe({'target_color': 1, 'reached': True, 'steps': 4, 'concepts': 6})
    r_none = off.parse('去找一个不存在的东西')
    from language_shell import RemoteShell
    fake = RemoteShell(api_key='offline-test')
    fake._chat = lambda *a, **k: '已经到蓝色目标，9步，概念数6。'
    wrong_rejected = False
    try:
        fake.describe({'target_color': 1, 'reached': True, 'steps': 4, 'concepts': 6})
    except ValueError:
        wrong_rejected = True
    gok = (r_off['color'] == 1 and r_off['shape'] == 'circle'
           and r_off['degraded'] and d_off['degraded']
           and r_none['color'] is None and r_none['shape'] is None
           and wrong_rejected)
    print('  离线规则兜底=%s；未知指令双 None=%s；错色错步叙述被拒=%s'
          % (r_off['degraded'] and d_off['degraded'],
             r_none['color'] is None and r_none['shape'] is None, wrong_rejected))
    print('  判据：失败可见且 fail-closed →', 'PASS' if gok else 'FAIL')

    print('\n== H 实际响应模型 ==')
    last_remote = next((x for x in reversed(sh.calls) if x[1] == 'remote' and x[2]), None)
    actual_model = sh.remote.last_model if sh.remote is not None else None
    hok = bool(last_remote and actual_model)
    print('  model=%s source=remote（响应体记录，非仅凭配置）' % actual_model)

    print('\n壳调用台账:', sh.summary())
    print('\n总判:', 'PASS' if (aok >= 3 and bp >= 2 and dok and fok and gok and hok) else 'FAIL')