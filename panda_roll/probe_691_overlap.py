# -*- coding: utf-8 -*-
"""probe_691_overlap.py —— 概念成员高重叠现状量化 + 复现区分正确率。

训练 12 组合后：
  1) 概念 cluster_ids 两两 Jaccard 重叠度（核心簇/视觉概念是否一对一）。
  2) 复现选择性激活正确率：逐对象复现，段末活跃身份是否恰为该对象（证据闸后）。
重叠本身（共享权重）正常，关键看是否造成复现混淆。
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


def id_of(oc):
    sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
    return (sh, int(str(co).split('_')[-1])) if sh is not None and co is not None else None


def main(seed=1):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['ts_enabled'] = False
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_691'),
                   scale_name='small', seed=seed, core_overrides=ov)
    m = c.model; t = 0
    for pair in PAIRS:
        audio = AUDIOS[SHAPES.index(pair[0])]
        for i in range(36):
            m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0); t += 1
    cm = m.contract.concept_mgr()
    # 概念簇重叠
    cons = [(cid, id_of(oc), set(oc['cluster_ids'])) for cid, oc in cm.concepts.items() if id_of(oc)]
    print(f'概念数={len(cons)} 总L1={len(m.contract.core().topo.layer_ids(1))}', flush=True)
    sizes = [len(s) for _c, _i, s in cons]
    print(f'簇大小 min={min(sizes)} max={max(sizes)} mean={sum(sizes)/len(sizes):.1f}', flush=True)
    ovs = []
    for i in range(len(cons)):
        for j in range(i + 1, len(cons)):
            a, b = cons[i][2], cons[j][2]
            if a or b:
                ovs.append(len(a & b) / max(1, len(a | b)))
    if ovs:
        print(f'两两Jaccard重叠 mean={sum(ovs)/len(ovs):.3f} max={max(ovs):.3f} '
              f'>0.5占比={sum(1 for x in ovs if x > 0.5)/len(ovs):.2f}', flush=True)
    # 复现选择性激活正确率：用模型自带 active_concepts()（概念簇真实脉冲发放驱动），
    # 这是“共享后能否分开”的真实行为判据。共享簇正常，关键看活跃是否只落在正确对象。
    correct = 0
    for pair in PAIRS:
        audio = AUDIOS[SHAPES.index(pair[0])]
        for i in range(12):
            m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0); t += 1
        act = set()
        for cid in cm.active_concepts():
            iid = id_of(cm.concepts.get(cid, {}))
            if iid:
                act.add(iid)
        ok = (pair in act) and not (act - {pair})
        correct += 1 if ok else 0
        if not ok:
            print(f'  复现{pair} 活跃身份={sorted(act)} 误', flush=True)
    print(f'RESULT seed={seed} 复现活跃选择性正确={correct}/{len(PAIRS)}', flush=True)


if __name__ == '__main__':
    for s in (1, 3):
        main(s)
