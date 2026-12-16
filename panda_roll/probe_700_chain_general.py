# -*- coding: utf-8 -*-
"""probe_700_chain_general.py —— 通用多步链式推理：双向 + 任意起止。

5 圆空间链，训练后测：
  正向全程(1→5,right_of,4步)、反向全程(5→1,left_of,4步)、
  中间起止(2→4,right_of,2步)、中间反向(4→2,left_of,2步)。
判据：各 path 身份序列 == 真实空间链对应子序列，步数正确、不跑偏。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, _make_frame, SCALES


def id_of(oc):
    sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
    return (sh, co) if sh is not None and co is not None else None


def main(seed=1, n=5):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['ts_enabled'] = False
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_700'),
                   scale_name='small', seed=seed, core_overrides=ov)
    m = c.model; cm = m.contract.concept_mgr(); t = 0
    inner = m.contract.model
    xs = [2, 5, 8, 11, 14][:n]
    frame = _make_frame([('circle', i + 1, xs[i], 8, 2) for i in range(n)])
    for i in range(220):
        m.step(t, {'vision': frame, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1
    id2cid = {}
    for cid, oc in cm.concepts.items():
        iid = id_of(oc)
        if iid:
            id2cid[iid] = cid
    names = [('circle', f'color_{i+1}') for i in range(n)]
    if not all(nm in id2cid for nm in names):
        print(f'seed={seed} 概念不齐 {sorted(id2cid)}', flush=True)
        return
    # (标签, 起点idx, 终点idx, 方向, 期望子序列)
    tests = [
        ('正向全程', 0, n - 1, 'right_of', names[:]),
        ('反向全程', n - 1, 0, 'left_of', names[::-1]),
        ('中间起止', 1, 3, 'right_of', names[1:4]),
        ('中间反向', 3, 1, 'left_of', names[1:4][::-1]),
    ]
    npass = 0
    for tag, si, ti, rel, expect in tests:
        inner.chain_reasoner.start(id2cid[names[si]], id2cid[names[ti]],
                                   max_steps=n + 1, rel=rel)
        for i in range(400):
            m.step(t, {}, credit=0); t += 1
            if inner.chain_reasoner.done:
                break
        path_ids = [id_of(cm.concepts[c]) for c in inner.chain_reasoner.path]
        ok = (path_ids == expect) and inner.chain_reasoner.done
        npass += 1 if ok else 0
        print(f'  [{tag}] 期望{len(expect)}节点 实得{path_ids} '
              f'steps={inner.chain_reasoner.steps} {"OK" if ok else "误"}', flush=True)
    print(f'RESULT seed={seed} 通用链式 {npass}/{len(tests)}', flush=True)


if __name__ == '__main__':
    for s in (1, 3):
        main(s, 5)
