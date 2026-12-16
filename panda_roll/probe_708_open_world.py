# -*- coding: utf-8 -*-
"""probe_708_open_world.py —— 开放域（形状/音高/词表）+ 跨模态迁移 一次压完。

为什么有这一轮：
    #689 的开放域只做到"空间关系查询"，形状仍是前端 5 类硬判（circle/square/
    triangle/quad/blob），一切未见形状都被压成这 5 个之一；音高仍是 3 档
    （low/mid/high）；词锚点只有 20 个通道。这三处是"开放域"的物理墙：
    前端不放开，概念层再怎么归并也只能分出 5 个形状、3 个音。

本轮改法（全部挂开关，默认关 → 旧课程逐位不变）：
    open_geo=True   视觉标签用几何桶 g{c}p{p}k{k}（角点0-6 / 闭合度3档 / 曲率3档）
    open_pitch=True 音高标签用半音级对数桶 p<bin>（1/6 倍频程一桶，55~3520Hz）
    txt_anchor_dim  词锚点通道数（20→64），支撑开放词表
    cross_modal.py  跨模态召回/翻译：音→形、形→音、词→音（读账本，不写权重）

判据：
    A 开放形状：5 个未见形状各自立独立 cid，旧 3 个 cid 不变、按桶召回 top1 命中
    B 开放音高：6 个未见音高各自立独立 cid，已训练 3 档不被回并
    C 开放词表：30 个词各自绑定，按词召回 top1 颜色命中 ≥ 25/30
    D 跨模态迁移：音→形 / 形→音 / 词→音 三条互查 ≥ 3/4 正确
    E 旧课程：全关开关，标准课程概念数与身份不退化

用法： python probe_708_open_world.py [A|B|C|D|E]
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from train_curriculum import SCALES  # noqa: E402
from model import TENNGeneralModel  # noqa: E402

W = H = 16
OUT = os.path.join(HERE, 'outputs', 'open708')
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- 形状渲染
def _canvas():
    return np.zeros((H, W), dtype=np.int32)


def shape_frame(name, color=1):
    """16×16 单区域形状帧（颜色=像素值）。"""
    img = _canvas()
    yy, xx = np.mgrid[0:H, 0:W]
    cy = cx = 7.5
    if name == 'circle':
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= 9.0] = color
    elif name == 'square':
        img[4:12, 4:12] = color
    elif name == 'triangle':
        for y in range(4, 12):
            half = (y - 4) * 4 // 7
            img[y, max(0, 7 - half):min(W, 8 + half)] = color
    elif name == 'star5':
        ang = np.arctan2(yy - cy, xx - cx)
        rad = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        r_out = 6.5
        r_in = 2.8
        # 5 角星的半径随角度在 r_in~r_out 之间交替
        phase = (ang + np.pi / 2) * 5.0
        rr = r_in + (r_out - r_in) * (0.5 + 0.5 * np.cos(phase))
        img[(rad <= rr) & (rad > 0.8)] = color
    elif name == 'ring':
        rad = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        img[(rad <= 6.5) & (rad >= 4.0)] = color
    elif name == 'cross':
        img[6:10, 2:14] = color
        img[2:14, 6:10] = color
    elif name == 'lshape':
        img[3:13, 4:7] = color
        img[10:13, 4:13] = color
    elif name == 'diamond':
        rad = np.abs(yy - cy) + np.abs(xx - cx)
        img[rad <= 5.0] = color
    elif name == 'hexagon':
        rad = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        ang = np.abs(((np.arctan2(yy - cy, xx - cx) + np.pi) % (np.pi / 3)) - np.pi / 6)
        img[(rad <= 6.0) & (np.cos(ang) * rad <= 4.6)] = color
    elif name == 'hitarget':
        img[5:11, 5:11] = color
        img[7:9, 7:9] = 0
    else:
        raise ValueError(name)
    return img.astype(np.float32)


def wave(freq=300.0, n=256, sr=8000, amp=0.6):
    t = np.arange(n) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def pitch_tag(freq, model):
    return model.model.perception.audio._pitch_of(freq)


# ---------------------------------------------------------------- 公共
def make_model(ov_extra, out_name='run', seed=1):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['ts_enabled'] = False
    # 诊断用开关：TEXT_ALIGN=1 时打开词-对象时序对齐闸（默认关，不影响既有判定）
    if os.environ.get('TEXT_ALIGN') == '1':
        ov['cr_text_align'] = True
    ov.update(ov_extra)
    d = os.path.join(OUT, out_name)
    os.makedirs(d, exist_ok=True)
    return TENNGeneralModel(out_dir=d, seed=seed, core_overrides=ov)


def show_shapes():
    """打印形状桶表（校准用：未见形状必须落在与已知不同的桶）。"""
    m = make_model({'open_geo': True}, 'shape_table')
    from tenn_complete_model import perception as P  # noqa: F401
    print('== 形状几何桶（open_geo）==')
    names = ['circle', 'square', 'triangle', 'star5', 'ring', 'cross',
             'lshape', 'diamond', 'hexagon', 'hitarget']
    table = {}
    for n in names:
        ev = m.model.perception.vision.process(0, shape_frame(n, 5))
        if not ev:
            print('  %-9s 无区域' % n)
            continue
        f = ev[0]['feats']
        table[n] = (f['geo'], f['corner_n'], f['circularity'], round(f['fill'], 2),
                    ev[0]['tags'][0])
        print('  %-9s geo=%-8s corner=%d circ=%.2f fill=%.2f tag=%s'
              % (n, f['geo'], f['corner_n'], f['circularity'], f['fill'],
                 ev[0]['tags'][0]))
    return table


# ---------------------------------------------------------------- 段 A：开放形状
def seg_a():
    print('\n[A] 开放形状')
    known = ['circle', 'square', 'triangle']
    unseen = ['star5', 'ring', 'cross', 'lshape', 'diamond']
    m = make_model({'open_geo': True}, 'seg_a')
    cm = m.contract.concept_mgr()

    t = 0
    for i, sh in enumerate(known):
        for _ in range(20):
            m.step(t, {'vision': shape_frame(sh, i + 1)}, credit=0)
            t += 1
    base = {cid: m.xm.attributes(cid) for cid in m.contract.concepts()}
    base_ids = set(base)
    print('  已知 3 形状后：概念 %d 个' % len(base_ids))
    for cid in sorted(base_ids):
        a = base[cid]
        print('    cid=%d shape=%s color=%s' % (cid, a['shape'], a['color']))

    for i, sh in enumerate(unseen):
        for _ in range(16):
            m.step(t, {'vision': shape_frame(sh, 10 + i)}, credit=0)
            t += 1

    after = {cid: m.xm.attributes(cid) for cid in m.contract.concepts()}
    new_ids = [c for c in after if c not in base_ids]
    print('  喂 5 个未见形状后：概念 %d 个，新增 %d 个' % (len(after), len(new_ids)))
    for cid in sorted(new_ids):
        a = after[cid]
        print('    NEW cid=%d shape=%s color=%s' % (cid, a['shape'], a['color']))

    # A1：未见形状各立独立 cid
    new_shapes = set(after[c]['shape'] for c in new_ids)
    a1 = len(new_ids) >= 5 and len(new_shapes) >= 5
    print('  [%s] A1 未见形状立独立概念 新增=%d 新形状=%d（≥5）'
          % ('PASS' if a1 else 'FAIL', len(new_ids), len(new_shapes)))

    # A2：旧 cid 与旧身份未被改写
    a2 = True
    for cid, a in base.items():
        if cid not in after or after[cid]['shape'] != a['shape']:
            a2 = False
            print('    旧 cid=%d 身份被改：%s → %s'
                  % (cid, a['shape'], after.get(cid, {}).get('shape')))
    print('  [%s] A2 旧 3 概念身份不变' % ('PASS' if a2 else 'FAIL'))

    # A3：按桶召回 top1 命中
    hit = 0
    for sh in unseen:
        ev = m.model.perception.vision.process(0, shape_frame(sh, 1))
        if not ev:
            continue
        geo = ev[0]['feats']['geo']
        top = m.xm.recall_by('vision_shape', geo, topk=1)
        if top and top[0][2]['shape'] == geo:
            hit += 1
        else:
            print('    召回未命中 %s(geo=%s) → %s'
                  % (sh, geo, top[0][2]['shape'] if top else None))
    a3 = hit >= 4
    print('  [%s] A3 按几何桶召回 top1 命中 %d/5' % ('PASS' if a3 else 'FAIL', hit))
    return a1 and a2 and a3


# ---------------------------------------------------------------- 段 B：开放音高
def seg_b():
    print('\n[B] 开放音高')
    known = [300.0, 450.0, 900.0]
    unseen = [220.0, 350.0, 520.0, 620.0, 780.0, 1100.0]
    m = make_model({'open_pitch': True}, 'seg_b')

    t = 0
    for f in known:
        for _ in range(24):
            m.step(t, {'audio': wave(f)}, credit=0)
            t += 1
    base = {cid: m.xm.attributes(cid) for cid in m.contract.concepts()}
    base_ids = set(base)
    print('  已知 3 音高后：概念 %d 个，pitch=%s'
          % (len(base_ids), sorted(a['pitch'] for a in base.values())))

    for f in unseen:
        for _ in range(18):
            m.step(t, {'audio': wave(f)}, credit=0)
            t += 1

    after = {cid: m.xm.attributes(cid) for cid in m.contract.concepts()}
    new_ids = [c for c in after if c not in base_ids]
    want = set(pitch_tag(f, m) for f in unseen)
    got = set(after[c]['pitch'] for c in new_ids)
    print('  喂 6 个未见音高后：概念 %d 个，新增 %d 个' % (len(after), len(new_ids)))
    print('    期望桶 %s' % sorted(want))
    print('    新增桶 %s' % sorted(got))

    b1 = len(want & got) >= 5
    print('  [%s] B1 未见音高立独立概念 命中桶 %d/6' % ('PASS' if b1 else 'FAIL', len(want & got)))

    b2 = True
    for cid, a in base.items():
        if cid not in after or after[cid]['pitch'] != a['pitch']:
            b2 = False
            print('    旧 cid=%d 音高被改：%s → %s'
                  % (cid, a['pitch'], after.get(cid, {}).get('pitch')))
    print('  [%s] B2 旧 3 档不被回并' % ('PASS' if b2 else 'FAIL'))

    # B3：按桶召回 top1 命中
    hit = 0
    for f in unseen:
        p = pitch_tag(f, m)
        top = m.xm.recall_by('audio_pitch', p, topk=1)
        if top and top[0][2]['pitch'] == p:
            hit += 1
    b3 = hit >= 5
    print('  [%s] B3 按音高桶召回 top1 命中 %d/6' % ('PASS' if b3 else 'FAIL', hit))
    return b1 and b2 and b3


# ---------------------------------------------------------------- 段 C：开放词表
def seg_c():
    print('\n[C] 开放词表（30 词）')
    words = ['almond', 'birch', 'cedar', 'dahlia', 'elm', 'fir', 'gingko',
             'hazel', 'iris', 'jade', 'kale', 'larch', 'maple', 'nutmeg',
             'olive', 'peony', 'quince', 'rose', 'sage', 'teak',
             'umber', 'violet', 'willow', 'xylem', 'yarrow', 'zelkova',
             'amber', 'basil', 'coral', 'dune']
    m = make_model({'open_geo': True, 'txt_anchor_dim': 64}, 'seg_c')
    t = 0
    expect = {}
    for i, w in enumerate(words):
        color = i + 1
        sh = ['circle', 'square', 'triangle'][i % 3]
        for k in range(10):
            ext = {'vision': shape_frame(sh, color)}
            if k % 3 == 0:
                ext['text'] = w
            m.step(t, ext, credit=0)
            t += 1
        expect[w] = 'color_%d' % color

    concepts = m.contract.concepts()
    print('  30 词后：概念 %d 个' % len(concepts))
    # 按词召回，检查 top1 概念的颜色属性是否就是该词配的颜色
    hit = 0
    for w in words:
        top = m.xm.recall_by('text', w, topk=1)
        if top and top[0][2]['color'] == expect[w]:
            hit += 1
    c1 = len(concepts) >= 25
    print('  [%s] C1 概念数 ≥25（实际 %d）' % ('PASS' if c1 else 'FAIL', len(concepts)))
    c2 = hit >= 25
    print('  [%s] C2 按词召回颜色命中 %d/30（≥25）' % ('PASS' if c2 else 'FAIL', hit))
    return c1 and c2


# ---------------------------------------------------------------- 段 D：跨模态迁移
def seg_d():
    print('\n[D] 跨模态迁移')
    objs = [('circle', 1, 300.0, 'almond'),
            ('square', 2, 450.0, 'birch'),
            ('triangle', 3, 900.0, 'cedar'),
            ('diamond', 4, 620.0, 'dahlia')]
    m = make_model({'open_geo': True, 'open_pitch': True, 'txt_anchor_dim': 64}, 'seg_d')
    t = 0
    for sh, col, freq, word in objs:
        for k in range(26):
            ext = {'vision': shape_frame(sh, col), 'audio': wave(freq)}
            if k % 4 == 0:
                ext['text'] = word
            m.step(t, ext, credit=0)
            t += 1

    print('  概念 %d 个，多模态绑定 %d 个'
          % (len(m.contract.concepts()), len(m.xm.binding_report())))

    ok_a = ok_v = ok_t = 0
    detail = []
    for sh, col, freq, word in objs:
        geo = m.model.perception.vision.process(0, shape_frame(sh, col))[0]['feats']['geo']
        p = pitch_tag(freq, m)
        v, cid1, s1 = m.xm.translate('audio_pitch', p, 'shape')
        ok_a += int(v == geo)
        detail.append(('音→形', p, geo, v, s1))
        v2, cid2, s2 = m.xm.translate('vision_shape', geo, 'pitch')
        ok_v += int(v2 == p)
        detail.append(('形→音', geo, p, v2, s2))
        v3, cid3, s3 = m.xm.translate('text', word, 'pitch')
        ok_t += int(v3 == p)
        detail.append(('词→音', word, p, v3, s3))
    for d in detail:
        print('    %s  %-10s 期望=%-8s 得到=%-8s score=%.3f' % d)

    d1 = ok_a >= 3
    d2 = ok_v >= 3
    d3 = ok_t >= 3
    print('  [%s] D1 只给音频 → 说出视觉形状 %d/4' % ('PASS' if d1 else 'FAIL', ok_a))
    print('  [%s] D2 只给视觉 → 说出音高 %d/4' % ('PASS' if d2 else 'FAIL', ok_v))
    print('  [%s] D3 只给词 → 说出音高 %d/4' % ('PASS' if d3 else 'FAIL', ok_t))
    return d1 and d2 and d3


# ---------------------------------------------------------------- 段 E：旧课程不回退
def seg_e():
    print('\n[E] 旧课程（开关全关）不回退')
    m = make_model({}, 'seg_e')
    t = 0
    for sh, col, freq in (('circle', 1, 300.0), ('square', 2, 900.0), ('triangle', 3, 650.0)):
        for _ in range(24):
            m.step(t, {'vision': shape_frame(sh, col), 'audio': wave(freq)}, credit=0)
            t += 1
    concepts = m.contract.concepts()
    shapes = sorted(set((a.get('attrs') or {}).get('vision_shape')
                        for a in concepts.values()))
    e1 = len(concepts) >= 3
    e2 = all(s in ('circle', 'square', 'triangle', 'quad', 'blob') for s in shapes if s)
    print('  概念 %d 个，形状标签 %s' % (len(concepts), shapes))
    print('  [%s] E1 三对象各立概念（≥3）' % ('PASS' if e1 else 'FAIL'))
    print('  [%s] E2 形状仍是旧 5 类（未引入桶标签）' % ('PASS' if e2 else 'FAIL'))
    return e1 and e2


def main():
    segs = [s.upper() for s in sys.argv[1:]] or ['A', 'B', 'C', 'D', 'E']
    t0 = time.perf_counter()
    show_shapes()
    res = {}
    fns = {'A': seg_a, 'B': seg_b, 'C': seg_c, 'D': seg_d, 'E': seg_e}
    for s in segs:
        try:
            res[s] = fns[s]()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print('  段 %s 异常：%s' % (s, e))
            res[s] = False
    print('\n==== 汇总 ====')
    for s in segs:
        print('  %s: %s' % (s, 'PASS' if res[s] else 'FAIL'))
    ok = all(res.values())
    print('%s  用时 %.1fs' % ('ALL PASS' if ok else 'HAS FAIL', time.perf_counter() - t0))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
