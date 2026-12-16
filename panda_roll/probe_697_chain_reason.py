# -*- coding: utf-8 -*-
"""probe_697_chain_reason.py —— 长程多步链式推理实测（结论回注，脱离外部输入）。

4 个同形不同色圆排一列（真实空间链），训练后启动 ChainReasoner：
  从最左出发沿 right_of 多步推进，空输入（纯内部推理柱驱动）。
判据：path 身份序列 == 真实空间链顺序，步数正确、不跑偏、能到达目标。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, _make_frame, SCALES


def id_of(oc):
    sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
    return (sh, co) if sh is not None and co is not None else None


def main(seed=1):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['ts_enabled'] = False
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_697'),
                   scale_name='small', seed=seed, core_overrides=ov)
    m = c.model; cm = m.contract.concept_mgr(); t = 0
    inner = m.contract.model  # 内层 complete model（chain_reasoner 所在）
    frame = _make_frame([('circle', i + 1, 2 + i * 5, 8, 4) for i in range(4)])
    for i in range(200):
        m.step(t, {'vision': frame, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1
    id2cid = {}
    for cid, oc in cm.concepts.items():
        iid = id_of(oc)
        if iid:
            id2cid[iid] = cid
    names = [('circle', f'color_{i+1}') for i in range(4)]
    print(f'seed={seed} 概念身份={sorted(id2cid)}', flush=True)
    if not all(nm in id2cid for nm in names):
        print('  概念不齐，无法测链', flush=True)
        return
    # 测试：1/2/3 步
    for nstep in (1, 2, 3):
        start = id2cid[names[0]]
        target = id2cid[names[nstep]]
        inner.chain_reasoner.start(start, target, max_steps=nstep + 1)
        for i in range(200):
            m.step(t, {}, credit=0); t += 1
            if inner.chain_reasoner.done:
                break
        path_ids = [id_of(cm.concepts[c]) for c in inner.chain_reasoner.path]
        expect = names[:nstep + 1]
        ok = (path_ids == expect) and inner.chain_reasoner.done
        print(f'  {nstep}步: 期望{expect}', flush=True)
        print(f'        实得{path_ids} steps={inner.chain_reasoner.steps} done={inner.chain_reasoner.done} '
              f'{"OK" if ok else "误"}', flush=True)
        print(f'RESULT seed={seed} nstep={nstep} {"PASS" if ok else "FAIL"}', flush=True)


if __name__ == '__main__':
    for s in (1, 3):
        main(s)
