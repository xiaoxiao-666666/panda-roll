# -*- coding: utf-8 -*-
"""probe_698_long_chain.py —— 突破 3 步上限：5 圆空间链，4 步链式推理。

5 个同形不同色圆排一列，训练后链式推理 4 步（> 旧 max_depth=3）。
判据：path 身份序列 == 真实空间链 5 节点顺序，4 步正确到达末端、不跑偏。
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
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_698'),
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
    chans = [(nm, cm.concepts[id2cid[nm]].get('vis_channel')) for nm in names if nm in id2cid]
    print(f'seed={seed} 概念数={len(id2cid)} 身份={sorted(id2cid)}', flush=True)
    print(f'  vis_channel={[(nm[1], None if v is None else round(v,1)) for nm,v in chans]}', flush=True)
    if not all(nm in id2cid for nm in names):
        print('  概念不齐，无法测长链', flush=True)
        return
    # 4 步（n=5）
    nstep = n - 1
    inner.chain_reasoner.start(id2cid[names[0]], id2cid[names[-1]], max_steps=nstep + 1)
    for i in range(400):
        m.step(t, {}, credit=0); t += 1
        if inner.chain_reasoner.done:
            break
    path_ids = [id_of(cm.concepts[c]) for c in inner.chain_reasoner.path]
    ok = (path_ids == names) and inner.chain_reasoner.done
    print(f'  {nstep}步长链: 实得{path_ids}', flush=True)
    print(f'        steps={inner.chain_reasoner.steps} done={inner.chain_reasoner.done} '
          f'{"OK" if ok else "误"}', flush=True)
    print(f'RESULT seed={seed} nstep={nstep} {"PASS" if ok else "FAIL"}', flush=True)


if __name__ == '__main__':
    for s in (1, 3):
        main(s, 5)
