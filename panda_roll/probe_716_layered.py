# -*- coding: utf-8 -*-
"""probe_716_layered.py —— 分层抽象验证

A 段：组合自发形成
  用 4 个下层概念 cid（1..4）喂两种共现：AB（1,2）、CD（3,4），各 6 轮。
  判据：恰好长出 2 个组合单元 (1,2) 与 (3,4)，第三对 (1,4) 不存在。

B 段：组合能被复现触发
  只喂 1,2 → 单元 (1,2) 应发放；只喂 3,4 → (3,4) 发放；
  喂 1,4 → 两个单元都不该发放（不混）。

C 段：复用（共享但分开）
  再喂 B,C（2,3）共现 → 新单元 (2,3)；此时 cid=2 同时属于 (1,2) 与 (2,3)。
  判据：两个单元都在，且各自只被自己那对触发。

D 段：有界自生长
  连续制造 200 对随机共现，cap=32。判据：单元数恒 ≤ cap，无爆表。

E 段：接真实核心
  用 probe_714 的绑定把 4 个对象立成真实概念，再用它们的真实 cid 喂组合层，
  判据：组合单元 pair 的两端都是真实存在的 cid。
"""
import os
import random
import sys

sys.path.insert(0, r'..')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from combo import ComboLayer  # noqa: E402


def feed(layer, seq, t0=0):
    """seq: [(cid_a, cid_b), ...] 每对间隔 3 拍（在 window=8 内）。"""
    t = t0
    spikes_total = []
    for (a, b) in seq:
        layer.step({a}, t)
        t += 1
        layer.step({b}, t)
        t += 1
        layer.step(set(), t)
        t += 1
        layer.step(set(), t)
        spikes_total.append(layer.units.get(layer.pair2uid.get((min(a, b), max(a, b)),
                                                              0)))
        t += 1
    return t, spikes_total


def gap(layer, n=10):
    """轮次之间留足空拍，把共现窗口清干净（窗口 = 8 拍）。"""
    t = layer.t
    for _ in range(n):
        t += 1
        layer.step(set(), t)
    return t


def stage_a():
    lay = ComboLayer(cap=32)
    t, _ = feed(lay, [(1, 2)] * 6)
    gap(lay, 10)
    feed(lay, [(3, 4)] * 6, t0=lay.t + 2)
    pairs = sorted(lay.pair2uid.keys())
    # 轮间已清窗口，所以只该有这两对；若多出别的对说明窗口没清干净
    ok = (1, 2) in pairs and (3, 4) in pairs and (1, 4) not in pairs
    return {'pairs': pairs, 'established': sorted(lay.concepts().keys()), 'ok': ok}


def stage_b():
    lay = ComboLayer(cap=32)
    feed(lay, [(1, 2)] * 6)
    gap(lay, 10)
    feed(lay, [(3, 4)] * 6, t0=lay.t + 2)
    ab = lay.respond((1, 2))
    cd = lay.respond((3, 4))
    ad = lay.respond((1, 4))
    # 清空窗口后单独触发 AB
    gap(lay, 12)
    for u in lay.units.values():
        u.v = 0.0
    lay.step({1}, lay.t + 1)
    lay.step({2}, lay.t + 2)
    sp_ab = lay.units[lay.pair2uid[(1, 2)]].last_spike >= lay.t - 2
    # 清空窗口后触发 AD（(1,2) 不该被点着）
    gap(lay, 12)
    for u in lay.units.values():
        u.v = 0.0
    before = lay.units[lay.pair2uid[(1, 2)]].last_spike
    lay.step({1}, lay.t + 1)
    lay.step({4}, lay.t + 2)
    sp_ad = lay.units[lay.pair2uid[(1, 2)]].last_spike > before
    ok = (ab is not None and cd is not None and ad is None and sp_ab and not sp_ad)
    return {'has_ab': ab is not None, 'has_cd': cd is not None,
            'has_ad': ad is not None, 'ab_spiked': sp_ab, 'ad_spiked': sp_ad, 'ok': ok}


def stage_c():
    lay = ComboLayer(cap=32)
    feed(lay, [(1, 2)] * 4)
    gap(lay, 10)
    feed(lay, [(2, 3)] * 4, t0=lay.t + 2)
    pairs = sorted(lay.pair2uid.keys())
    share = (1, 2) in pairs and (2, 3) in pairs
    ok = share and len([p for p in pairs if 2 in p]) == 2
    return {'pairs': pairs, 'shared_cid2_in': [p for p in pairs if 2 in p], 'ok': ok}


def stage_d():
    lay = ComboLayer(cap=32)
    rng = random.Random(7)
    t = 0
    for _ in range(200):
        a, b = rng.randint(1, 12), rng.randint(1, 12)
        if a == b:
            continue
        lay.step({a}, t)
        lay.step({b}, t + 1)
        lay.step(set(), t + 2)
        t += 3
    ok = len(lay.units) <= lay.cap
    return {'units': len(lay.units), 'cap': lay.cap, 'ok': ok}


def stage_e():
    from probe_714_agent import make_agent
    ag = make_agent('layered', 1)
    ag.world.reset_episode()
    from probe_714b_agent import _bind
    _bind(ag)
    cons = ag.rt.concepts()
    if isinstance(cons, dict):
        cids = sorted(cons.keys())
    else:
        cids = sorted(int(c['cid'] if isinstance(c, dict) else c) for c in cons)
    lay = ComboLayer(cap=32)
    if len(cids) >= 2:
        a, b = cids[0], cids[1]
        feed(lay, [(a, b)] * 5)
    pairs = sorted(lay.pair2uid.keys())
    known = set(cids)
    ok = len(cids) >= 2 and len(pairs) >= 1 and all(
        p[0] in known and p[1] in known for p in pairs)
    return {'real_cids': cids, 'pairs': pairs, 'ok': ok}


if __name__ == '__main__':
    a = stage_a()
    print('A 组合自发形成：单元对 %s 成立 %s → %s'
          % (a['pairs'], a['established'], 'PASS' if a['ok'] else 'FAIL'))
    b = stage_b()
    print('B 复现触发：AB=%s CD=%s AD=%s | AB 发放=%s AD 发放=%s → %s'
          % (b['has_ab'], b['has_cd'], b['has_ad'], b['ab_spiked'], b['ad_spiked'],
             'PASS' if b['ok'] else 'FAIL'))
    c = stage_c()
    print('C 复用：单元对 %s，cid2 同时在 %s → %s'
          % (c['pairs'], c['shared_cid2_in'], 'PASS' if c['ok'] else 'FAIL'))
    d = stage_d()
    print('D 有界：单元 %d / 上限 %d → %s'
          % (d['units'], d['cap'], 'PASS' if d['ok'] else 'FAIL'))
    e = stage_e()
    print('E 接真实核心：真实 cid %s，组合对 %s → %s'
          % (e['real_cids'], e['pairs'], 'PASS' if e['ok'] else 'FAIL'))
    allok = all(x['ok'] for x in (a, b, c, d, e))
    print('\n总判:', 'PASS' if allok else 'FAIL')
