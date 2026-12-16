# -*- coding: utf-8 -*-
"""probe_685_seed_order.py —— 多 seed + 交错顺序压力（持续学习抗干扰）。

用法：python probe_685_seed_order.py [--seeds 5,7,11] [--order blocked|interleaved]
判据：每段独立身份、学习末不漏、倒序复现无缺失/无重复。
"""
import os, sys, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, WEAK, _make_frame

SHAPES = ['circle', 'square', 'triangle']
AUDIOS = [LOW, HIGH, WEAK]
PAIRS = [('circle', 1), ('square', 2), ('triangle', 3), ('circle', 2),
         ('square', 1), ('circle', 4), ('triangle', 2), ('square', 4),
         ('triangle', 1), ('circle', 3), ('square', 3), ('triangle', 4)]
FRAMES = {(sh, co): _make_frame([(sh, co, 4 + (i % 3) * 4, 8, 4 if sh == 'circle' else 3)])
          for i, (sh, co) in enumerate(PAIRS)}

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', default='5,7,11')
ap.add_argument('--order', default='blocked')
ap.add_argument('--ticks', type=int, default=36)
args = ap.parse_args()


def identities(m):
    vals = []
    for oc in m.contract.concepts().values():
        sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
        if sh is not None and co is not None:
            vals.append((sh, int(str(co).split('_')[-1])))
    return vals


for seed in [int(x) for x in args.seeds.split(',')]:
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_685'),
                   scale_name='small', seed=seed, core_overrides={'ts_enabled': False})
    m = c.model; core = m.contract.core(); t = 0
    ok = True
    if args.order == 'blocked':
        rounds = [[p] for p in PAIRS]
    else:
        # 交错：每轮把 12 组各喂 ticks/3 拍，重复 3 轮，制造相互干扰
        per = max(6, args.ticks // 3)
        rounds = [[p for p in PAIRS] for _ in range(3)]
        args_local = per
    for ridx, rnd in enumerate(rounds):
        if args.order == 'interleaved':
            for pair in rnd:
                audio = AUDIOS[SHAPES.index(pair[0])]
                for i in range(per):
                    m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
                    t += 1
        else:
            pair = rnd[0]
            audio = AUDIOS[SHAPES.index(pair[0])]
            recent = []
            for i in range(args.ticks):
                m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
                t += 1; recent.append(len(core.l1_fired_last()))
            ids = identities(m)
            ok &= pair in ids
            print(f'seed={seed} 段{ridx+1:02d} {pair} {"✓" if pair in ids else "✗"} '
                  f'身份数={len(set(ids))} L1末10={sum(recent[-10:])/10:.2f} 簇={len(core.clusters())}', flush=True)
    learned = set(identities(m))
    print(f'seed={seed} 学习末 missing={sorted(set(PAIRS)-learned)} dup={len(identities(m))-len(set(identities(m)))}', flush=True)
    for pair in reversed(PAIRS):
        audio = AUDIOS[SHAPES.index(pair[0])]
        for i in range(12):
            m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
            t += 1
        ids = identities(m)
        if set(PAIRS) - set(ids) or len(ids) != len(set(ids)):
            ok = False
            print(f'seed={seed} 复现{pair} ✗ missing={sorted(set(PAIRS)-set(ids))} '
                  f'dup={len(ids)-len(set(ids))}', flush=True)
    print(f'RESULT seed={seed} order={args.order} seed_order={"PASS" if ok else "FAIL"} '
          f't={t} synapses={core.topo.total_connections()} 身份={len(set(identities(m)))} '
          f'簇={len(core.clusters())}', flush=True)
