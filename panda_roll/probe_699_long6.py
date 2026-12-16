# -*- coding: utf-8 -*-
"""probe_699_long6.py —— 6 圆空间链，5 步链式推理（更长链 + 较密间距压力）。

6 个同形不同色圆排一列（间距较密，考验每步"选最近右邻"的证据 margin），
训练后链式 5 步。判据：path == 真实 6 节点链顺序，5 步正确、不跑偏、不断链。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, _make_frame, SCALES


def id_of(oc):
    sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
    return (sh, co) if sh is not None and co is not None else None


def main(seed=1):
    n = 6
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['ts_enabled'] = False
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_699'),
                   scale_name='small', seed=seed, core_overrides=ov)
    m = c.model; cm = m.contract.concept_mgr(); t = 0
    inner = m.contract.model
    xs = [1, 3, 6, 8, 11, 14]
    frame = _make_frame([('circle', i + 1, xs[i], 8, 2) for i in range(n)])
    for i in range(240):
        m.step(t, {'vision': frame, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1
    id2cid = {}
    for cid, oc in cm.concepts.items():
        iid = id_of(oc)
        if iid:
            id2cid[iid] = cid
    names = [('circle', f'color_{i+1}') for i in range(n)]
    chans = [(nm[1], cm.concepts[id2cid[nm]].get('vis_channel')) for nm in names if nm in id2cid]
    print(f'seed={seed} 概念数={len(id2cid)}', flush=True)
    print(f'  vis_channel={[(k, None if v is None else round(v,1)) for k,v in chans]}', flush=True)
    if not all(nm in id2cid for nm in names):
        print('  概念不齐', flush=True)
        return
    inner.chain_reasoner.start(id2cid[names[0]], id2cid[names[-1]], max_steps=n + 1, tau=8.0)
    for i in range(500):
        m.step(t, {}, credit=0); t += 1
        if inner.chain_reasoner.done:
            break
    path_ids = [id_of(cm.concepts[c]) for c in inner.chain_reasoner.path]
    ok = (path_ids == names) and inner.chain_reasoner.done
    print(f'  5步长链: 实得{path_ids}', flush=True)
    print(f'        steps={inner.chain_reasoner.steps} done={inner.chain_reasoner.done} '
          f'{"OK" if ok else "误"}', flush=True)
    print(f'RESULT seed={seed} nstep=5 {"PASS" if ok else "FAIL"}', flush=True)


if __name__ == '__main__':
    for s in (1, 3):
        main(s)
