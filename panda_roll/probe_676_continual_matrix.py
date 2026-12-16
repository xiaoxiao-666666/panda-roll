# -*- coding: utf-8 -*-
"""probe_676_continual_matrix.py —— 连续 12 组合与全量旧知识复现验收。

三形状 × 四颜色逐组自主学习，无外部文本、无信用。每组要求独立视觉身份；
全部学完后逐组复现，检查旧身份不丢、不复制、不混绑，同时记录 L1 活性。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, WEAK, _make_frame
SHAPES = ['circle', 'square', 'triangle']
NAMES = {'circle': '圆', 'square': '方', 'triangle': '三角'}
AUDIOS = [LOW, HIGH, WEAK]
# 交错顺序：先建立部分基底，再连续加入共享形状/颜色及全新颜色组合。
PAIRS = [('circle', 1), ('square', 2), ('triangle', 3), ('circle', 2),
         ('square', 1), ('circle', 4), ('triangle', 2), ('square', 4),
         ('triangle', 1), ('circle', 3), ('square', 3), ('triangle', 4)]
FRAMES = {(sh, co): _make_frame([(sh, co, 4 + (i % 3) * 4, 8, 4 if sh == 'circle' else 3)])
          for i, (sh, co) in enumerate(PAIRS)}

def identities(m):
    vals = []
    for oc in m.contract.concepts().values():
        sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
        if sh is not None and co is not None:
            vals.append((sh, int(str(co).split('_')[-1])))
    return vals

for seed in (1, 3):
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_676'),
                   scale_name='small', seed=seed, core_overrides={'ts_enabled': False})
    m = c.model; core = m.contract.core(); t = 0
    ok_all = True
    for idx, pair in enumerate(PAIRS):
        audio = AUDIOS[SHAPES.index(pair[0])]
        recent = []
        for i in range(36):
            m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
            t += 1; recent.append(len(core.l1_fired_last()))
        ids = identities(m)
        ok = pair in ids
        ok_all &= ok
        print(f'seed={seed} 学{idx+1:02d} {pair} {"✓" if ok else "✗"} '
              f'独立身份={len(set(ids))} 重复={len(ids)-len(set(ids))} '
              f'L1末10均发={sum(recent[-10:])/10:.2f} 核心簇={len(core.clusters())}', flush=True)
    learned = set(identities(m))
    missing = set(PAIRS) - learned
    print(f'seed={seed} 学习末 missing={sorted(missing)}', flush=True)
    # 复现顺序倒序，主动检验最早对象是否被后续学习冲掉。
    for idx, pair in reversed(list(enumerate(PAIRS))):
        audio = AUDIOS[SHAPES.index(pair[0])]
        for i in range(12):
            m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
            t += 1
        ids = identities(m)
        missing_now = set(PAIRS) - set(ids)
        dup = len(ids) - len(set(ids))
        ok = not missing_now and dup == 0
        ok_all &= ok
        print(f'seed={seed} 复现{pair} {"✓" if ok else "✗"} '
              f'missing={sorted(missing_now)} dup={dup}', flush=True)
    print(f'RESULT seed={seed} continual_matrix={"PASS" if ok_all else "FAIL"} '
          f't={t} synapses={core.topo.total_connections()}', flush=True)
