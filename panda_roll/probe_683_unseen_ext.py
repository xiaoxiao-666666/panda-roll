# -*- coding: utf-8 -*-
"""probe_683_unseen_ext.py —— 扩域压力：学完 12 组合后，再学未见颜色(color_5/6)与未见形状(quad)。

判据：
1. 新组合形成独立视觉身份（不与既有 12 个混成一个）；
2. 旧 12 组合全部仍可复现、无重复身份；
3. 记录 L1 活性与核心簇数增量，观察扩域后是否需要新的稳态干预。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, WEAK, _make_frame

SHAPES = ['circle', 'square', 'triangle']
AUDIOS = [LOW, HIGH, WEAK]
PAIRS = [('circle', 1), ('square', 2), ('triangle', 3), ('circle', 2),
         ('square', 1), ('circle', 4), ('triangle', 2), ('square', 4),
         ('triangle', 1), ('circle', 3), ('square', 3), ('triangle', 4)]
EXTRA = [('circle', 5), ('square', 6), ('quad', 1), ('quad', 4)]


def frame_of(sh, co, i):
    # 居中渲染，避免贴边被前端裁切导致区域特征失真（探针自身的布局纪律）
    w = 5 if sh != 'square' else 3
    cx = 6 + (i % 3) * 2
    return _make_frame([(sh, co, cx, 8, w)])


def identities(m):
    vals = []
    for oc in m.contract.concepts().values():
        sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
        if sh is not None and co is not None:
            vals.append((sh, int(str(co).split('_')[-1])))
    return vals


for seed in (1, 3):
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_683'),
                   scale_name='small', seed=seed, core_overrides={'ts_enabled': False})
    m = c.model; core = m.contract.core(); t = 0
    ok = True
    for idx, pair in enumerate(PAIRS):
        audio = AUDIOS[SHAPES.index(pair[0])]
        fr = frame_of(pair[0], pair[1], idx)
        recent = []
        for i in range(36):
            m.step(t, {'vision': fr, 'audio': audio[i % len(audio)]}, credit=0)
            t += 1; recent.append(len(core.l1_fired_last()))
        ids = identities(m)
        print(f'seed={seed} 基础{idx+1:02d} {pair} {"✓" if pair in ids else "✗"} '
              f'身份数={len(set(ids))} L1末10={sum(recent[-10:])/10:.2f} 簇={len(core.clusters())}', flush=True)
    base_ok = set(PAIRS) <= set(identities(m))
    print(f'seed={seed} 基础12学习末覆盖={base_ok} 重复={len(identities(m))-len(set(identities(m)))}', flush=True)
    for j, pair in enumerate(EXTRA):
        sh = pair[0]
        audio = AUDIOS[SHAPES.index(sh)] if sh in SHAPES else WEAK
        fr = frame_of(sh, pair[1], j + 3)
        recent = []
        before = set(identities(m))
        for i in range(36):
            m.step(t, {'vision': fr, 'audio': audio[i % len(audio)]}, credit=0)
            t += 1; recent.append(len(core.l1_fired_last()))
        ids = set(identities(m))
        new_ok = pair in ids
        dup = len(identities(m)) - len(set(identities(m)))
        lost = set(PAIRS) - ids
        ok &= new_ok and not lost and dup == 0
        print(f'seed={seed} 扩域{ j+1 } {pair} 独立={new_ok} 新增身份={sorted(ids-before)} '
              f'丢失={sorted(lost)} dup={dup} L1末10={sum(recent[-10:])/10:.2f} 簇={len(core.clusters())}', flush=True)
    # 旧知识倒序复现
    miss = []
    for idx, pair in reversed(list(enumerate(PAIRS))):
        audio = AUDIOS[SHAPES.index(pair[0])]
        fr = frame_of(pair[0], pair[1], idx)
        for i in range(12):
            m.step(t, {'vision': fr, 'audio': audio[i % len(audio)]}, credit=0)
            t += 1
        ids = set(identities(m))
        if not set(PAIRS) <= ids or len(identities(m)) != len(ids):
            miss.append(pair)
    print(f'RESULT seed={seed} unseen_ext={"PASS" if ok and not miss else "FAIL"} '
          f'旧知识丢失段={miss} 总身份={len(set(identities(m)))} t={t} '
          f'synapses={core.topo.total_connections()} 簇={len(core.clusters())}', flush=True)
