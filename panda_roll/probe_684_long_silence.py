# -*- coding: utf-8 -*-
"""probe_684_long_silence.py —— 长静默后的旧知识保持与再认（对象恒常压力）。

学完 12 组合后静默 200 拍（无输入、无信用），再逐组复现：
判据：12 身份全在、无重复、无新增伪概念；同时记录静默期概念数变化与 L1 活性。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, WEAK, _make_frame, SCALES

SHAPES = ['circle', 'square', 'triangle']
AUDIOS = [LOW, HIGH, WEAK]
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


SCALE = os.environ.get('SCALE', 'small')
_OV = dict(SCALES[SCALE].get('core_overrides') or {})
_OV['ts_enabled'] = False
for seed in (1, 3):
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_684'),
                   scale_name=SCALE, seed=seed, core_overrides=_OV)
    m = c.model; core = m.contract.core(); t = 0
    for idx, pair in enumerate(PAIRS):
        audio = AUDIOS[SHAPES.index(pair[0])]
        for i in range(36):
            m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
            t += 1
    ids0 = set(identities(m))
    print(f'seed={seed} 学习末 身份={len(ids0)} 缺失={sorted(set(PAIRS)-ids0)}', flush=True)
    # 长静默 200 拍：无注入，走基座静默/自持/重放
    SIL = int(os.environ.get('SIL', '200'))
    for _ in range(SIL):
        m.step(t, {}, credit=0)
        t += 1
    ids1 = set(identities(m))
    print(f'seed={seed} 静默200后 身份={len(ids1)} 丢失={sorted(ids0-ids1)} '
          f'新增={sorted(ids1-ids0)} 簇={len(core.clusters())} '
          f'synapses={core.topo.total_connections()}', flush=True)
    bad = []
    for idx, pair in enumerate(PAIRS):
        audio = AUDIOS[SHAPES.index(pair[0])]
        for i in range(12):
            m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
            t += 1
        ids = identities(m)
        lost = set(PAIRS) - set(ids)
        dup = len(ids) - len(set(ids))
        if lost or dup:
            bad.append((pair, sorted(lost), dup))
    print(f'RESULT seed={seed} long_silence={"PASS" if not bad else "FAIL"} '
          f'异常段={bad[:4]} 总身份={len(set(identities(m)))} t={t}', flush=True)
