# -*- coding: utf-8 -*-
"""probe_702_audio_dedup.py —— 纯听觉概念同档归并与异档分化。

两部分：
  A 同档不分裂：同一音高（300Hz low）分 3 段喂，每段 36 拍。期望只形成 1 个纯听觉概念。
  B 异档分化：low(300) / mid(550) / high(800) 三档各 2 段。期望形成 3 个概念、
    主导档位互不相同；复现各档时活跃概念的主导档位对上。
判据全部基于前端音高桶标签与概念签名，不引入向量距离/聚类。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, _make_tone, SCALES

T_LOW = _make_tone(300.0)
T_MID = _make_tone(550.0)
T_HIGH = _make_tone(800.0)


def build(seed, tag):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['ts_enabled'] = False
    return Curriculum(out_dir=os.path.join(HERE, 'outputs', f'probe_702_{tag}'),
                      scale_name='small', seed=seed, core_overrides=ov)


def audio_concepts(cm):
    """纯听觉概念（无视觉签名）：返回 [(cid, 主导档位)]。"""
    out = []
    for cid, oc in cm.concepts.items():
        if oc['sig'].get('vision'):
            continue
        p = cm._dominant_pitch(oc['sig'])
        out.append((cid, p))
    return out


def feed(m, t, aud, n):
    for i in range(n):
        m.step(t, {'audio': aud[i % len(aud)]}, credit=0)
        t += 1
    return t


def part_a_same_pitch(seed):
    c = build(seed, 'a')
    m = c.model; cm = m.contract.concept_mgr(); t = 0
    for _ in range(3):
        t = feed(m, t, T_LOW, 36)
    acs = audio_concepts(cm)
    ok = len(acs) == 1 and acs[0][1] == 'low'
    print(f'[A] seed={seed} 同档3段 概念数={len(acs)} 档位={[p for _, p in acs]} '
          f'{"OK" if ok else "误"}', flush=True)
    return ok


def part_b_multi_pitch(seed):
    c = build(seed, 'b')
    m = c.model; cm = m.contract.concept_mgr(); t = 0
    segs = [('low', T_LOW), ('mid', T_MID), ('high', T_HIGH)]
    for _ in range(2):
        for _, aud in segs:
            t = feed(m, t, aud, 36)
    acs = audio_concepts(cm)
    got = sorted([p for _, p in acs if p is not None])
    split_ok = (got == ['high', 'low', 'mid'])
    print(f'[B] seed={seed} 三档训练后 概念数={len(acs)} 档位={got} '
          f'{"OK" if split_ok else "误"}', flush=True)
    # 复现选择性：以账本归属（last_active）为判据。纯音频每拍只驱动 2~3 个 L1
    # 发放，簇活跃读出过稀（active_concepts 常为空），不足以判选择性；
    # last_active 是概念被该输入归属时推进的时间戳，直接反映“这次输入归到了谁”。
    def la_map():
        d = {}
        for cid, oc in cm.concepts.items():
            if oc['sig'].get('vision'):
                continue
            d[cid] = (cm._dominant_pitch(oc['sig']), oc.get('last_active', -1))
        return d

    sel_ok = True
    for name, aud in segs:
        t = feed(m, t, aud, 30)
        recent = t - 2 * cm.form_period
        la = la_map()
        hit = sorted([p for cid, (p, ts) in la.items() if ts >= recent and p is not None])
        miss = sorted([p for cid, (p, ts) in la.items() if ts < recent and p is not None])
        good = (hit == [name]) and (name not in miss)
        sel_ok &= good
        print(f'  复现[{name}] 归属命中={hit} 未动={miss} {"OK" if good else "误"}', flush=True)
    return split_ok and sel_ok


if __name__ == '__main__':
    allok = True
    for s in (1, 3):
        allok &= part_a_same_pitch(s)
        allok &= part_b_multi_pitch(s)
    print('RESULT', 'PASS' if allok else 'FAIL', flush=True)
