# -*- coding: utf-8 -*-
"""probe_705 —— 四项能力一次验收：多实例身份 / 音色维度 / 多音同时 / 开放域指代消解。

判据：
A 多实例身份：同帧两个「同形状同颜色」对象 → 只形成 1 个概念，但实例槽 = 2（能分出第几个）。
B 音色维度：同音高（800Hz）不同波形（正弦/方波）→ 两个纯听觉概念，音色分别为 pure / rich。
C 多音同时：300Hz+900Hz 等幅双声源同帧 → 前端至少解出两个不同档位，概念层 low/high 各成锚。
D 指代消解：多概念在账本时，空间词 left/right、属性词 color_N、"it" 都能解析到正确/合理锚点。
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, _make_frame, SCALES

SR = 8000
FL = 200


def build(seed, tag):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['ts_enabled'] = False
    return Curriculum(out_dir=os.path.join(HERE, 'outputs', f'probe_705_{tag}'),
                      scale_name='small', seed=seed, core_overrides=ov)


def sine(freq, n):
    tt = np.arange(n * FL) / SR
    w = (0.5 * np.sin(2 * np.pi * freq * tt)).astype(np.float64)
    return [w[i * FL:(i + 1) * FL] for i in range(n)]


def square(freq, n):
    tt = np.arange(n * FL) / SR
    w = (0.35 * np.sign(np.sin(2 * np.pi * freq * tt))).astype(np.float64)
    return [w[i * FL:(i + 1) * FL] for i in range(n)]


def dyad(f1, f2, n):
    tt = np.arange(n * FL) / SR
    w = (0.30 * np.sin(2 * np.pi * f1 * tt)
         + 0.30 * np.sin(2 * np.pi * f2 * tt)).astype(np.float64)
    return [w[i * FL:(i + 1) * FL] for i in range(n)]


def pure_audio_concepts(cm):
    out = []
    for cid, oc in cm.concepts.items():
        sh, co = cm._identity_of(oc)
        if sh is None and co is None:
            out.append((cid, oc))
    return out


# ---------------------------------------------------------------- A 多实例
def part_a(seed):
    c = build(seed, 'inst'); m = c.model; cm = m.contract.concept_mgr(); t = 0
    # 两个同色（color_1）同形（circle）对象并排，互不接触
    frame = _make_frame([('circle', 1, 3, 8, 2), ('circle', 1, 12, 8, 2)])
    for _ in range(4):
        for i in range(36):
            m.step(t, {'vision': frame, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1
    same = [(cid, oc) for cid, oc in cm.concepts.items()
            if oc.get('attrs', {}).get('vision_color') == 'color_1']
    ok_one = len(same) == 1
    n_inst = cm.instance_count(same[0][0]) if ok_one else 0
    ok = ok_one and n_inst == 2
    print(f'[A] seed={seed} 同身份锚点数={len(same)} 实例槽={n_inst} '
          f'账本={[(c, oc.get("attrs", {}).get("vision_shape"), oc.get("attrs", {}).get("vision_color")) for c, oc in cm.concepts.items()]} '
          f'-> {"PASS" if ok else "FAIL"}', flush=True)
    return ok


# ---------------------------------------------------------------- B 音色
def part_b(seed):
    c = build(seed, 'timbre'); m = c.model; cm = m.contract.concept_mgr(); t = 0
    segs = [('pure', sine(800.0, 40)), ('rich', square(800.0, 40))]
    for name, waves in segs:
        for w in waves:
            m.step(t, {'audio': w}, credit=0); t += 1
    pa = pure_audio_concepts(cm)
    got = sorted((oc.get('attrs', {}).get('audio'),
                  oc.get('attrs', {}).get('timbre')) for _c, oc in pa)
    want = [('high', 'pure'), ('high', 'rich')]
    ok = got == want
    print(f'[B] seed={seed} 纯听觉概念(音高,音色)={got} 期望={want} -> {"PASS" if ok else "FAIL"}',
          flush=True)
    return ok


# ---------------------------------------------------------------- C 双音
def part_c(seed):
    c = build(seed, 'dyad'); m = c.model; cm = m.contract.concept_mgr(); t = 0
    for w in dyad(300.0, 900.0, 60):
        m.step(t, {'audio': w}, credit=0); t += 1
    pa = pure_audio_concepts(cm)
    pit = sorted(set(oc.get('attrs', {}).get('audio') for _c, oc in pa))
    ok = ('low' in pit) and ('high' in pit)
    # 顺带记录每拍解出的声源档位
    enc = m.contract.model.perception.audio
    v = enc._analyze_voices((0.30 * np.sin(2 * np.pi * 300.0 * np.arange(FL) / SR)
                             + 0.30 * np.sin(2 * np.pi * 900.0 * np.arange(FL) / SR)).astype(np.float64))
    print(f'[C] seed={seed} 双音解出声源={[(p, tb, round(f)) for p, tb, f in v]} '
          f'概念档位={pit} -> {"PASS" if ok else "FAIL"}', flush=True)
    return ok


# ---------------------------------------------------------------- D 指代
def part_d(seed):
    c = build(seed, 'ref'); m = c.model; cm = m.contract.concept_mgr(); t = 0
    # 布局：circle 左上（最左）、square 右上（最右）、triangle 左下，三者互不接触，
    # 且各自能过前端形状判定（rad=2 的圆会被判 quad，故圆用 rad=3）。
    frame = _make_frame([('circle', 1, 3, 4, 3),
                         ('square', 2, 12, 3, 2),
                         ('triangle', 3, 3, 11, 4)])
    for _ in range(5):
        for i in range(36):
            m.step(t, {'vision': frame, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1

    def ident(cid):
        if cid is None:
            return None
        return cm._identity_of(cm.concepts[cid])

    checks = []
    cid, conf, why = cm.resolve_reference('left')
    checks.append(('left', ident(cid), ('circle', 'color_1'), conf))
    cid, conf, why = cm.resolve_reference('right')
    checks.append(('right', ident(cid), ('square', 'color_2'), conf))
    cid, conf, why = cm.resolve_reference('color_2')
    checks.append(('color_2', ident(cid), ('square', 'color_2'), conf))
    cid, conf, why = cm.resolve_reference('it')
    checks.append(('it', ident(cid) is not None, True, conf))
    ok = all(hit == want and conf >= 0.5 for _n, hit, want, conf in checks)
    for n, hit, want, conf in checks:
        print(f'    [D] {n}: 得到={hit} 期望={want} conf={conf}', flush=True)
    print(f'[D] seed={seed} -> {"PASS" if ok else "FAIL"}', flush=True)
    return ok


if __name__ == '__main__':
    allok = True
    for s in (1, 3):
        allok &= part_a(s)
        allok &= part_b(s)
        allok &= part_c(s)
        allok &= part_d(s)
    print('RESULT', 'PASS' if allok else 'FAIL', flush=True)
