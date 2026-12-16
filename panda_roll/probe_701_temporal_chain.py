# -*- coding: utf-8 -*-
"""probe_701_temporal_chain.py —— 时序/因果后继链：不受同帧对象数限制的任意长链推理。

5 个同位置不同色圆，串行时段轮换（A段→B段→…→E段），不靠空间位置，只靠事件先后
共现派生 succ 后继边。训练后：① succ 账本相邻后继正确；② 链式推理沿 succ 边走 A→…→E
多步，脱离外部输入，验证任意长链迁移。判据：path 身份序列 == 时序链顺序，步数正确。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, _make_frame, SCALES


def id_of(oc):
    sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
    return (sh, co) if sh is not None and co is not None else None


def cid_color(cm, cid):
    return cm.concepts.get(cid, {}).get('attrs', {}).get('vision_color')


def main(seed=1, n=5, seg=28, rounds=3):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['ts_enabled'] = False
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_701'),
                   scale_name='small', seed=seed, core_overrides=ov)
    m = c.model; cm = m.contract.concept_mgr(); t = 0
    inner = m.contract.model
    # 串行时序课程：每个对象一个时段，循环 rounds 轮；段间无静默，保证先后衔接。
    for r in range(rounds):
        for k in range(n):
            frame = _make_frame([('circle', k + 1, 8, 8, 2)])
            for i in range(seg):
                m.step(t, {'vision': frame, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1
    # 按颜色身份映射（形状以账本前端判定为准，时序链不依赖形状）
    id2cid = {}
    for cid, oc in cm.concepts.items():
        co = oc['attrs'].get('vision_color')
        if co:
            id2cid[co] = cid
    colors = [f'color_{i+1}' for i in range(n)]
    print(f'seed={seed} 概念数={len(id2cid)} 颜色={sorted(id2cid)}', flush=True)
    if not all(co in id2cid for co in colors):
        print('  概念不齐，无法测时序链', flush=True)
        return
    expect = [id_of(cm.concepts[id2cid[co]]) for co in colors]
    # ① succ 账本相邻后继核对
    succ = cm.succ
    succ_ok = True
    for i in range(n - 1):
        a = id2cid[colors[i]]; b = id2cid[colors[i+1]]
        row = succ.get(a, {})
        top = max(row, key=lambda k: row[k]) if row else None
        ok = top == b
        succ_ok &= ok
        rowp = {cid_color(cm, k): round(v, 2) for k, v in row.items()}
        got = None if top is None else cid_color(cm, top)
        print(f'  后继 {colors[i]} -> {got} (期望 {colors[i+1]}) 边={rowp} '
              f'{"OK" if ok else "误"}', flush=True)
    # ② 沿 succ 边多步链式推理（空输入，脱离刺激）
    inner.chain_reasoner.start(id2cid[colors[0]], id2cid[colors[-1]],
                                max_steps=n, rel='succ')
    for i in range(400):
        m.step(t, {}, credit=0); t += 1
        if inner.chain_reasoner.done:
            break
    path_ids = [id_of(cm.concepts[c]) for c in inner.chain_reasoner.path]
    ok = succ_ok and (path_ids == expect) and inner.chain_reasoner.done
    print(f'  时序链 {n-1}步: 实得{path_ids}', flush=True)
    print(f'        steps={inner.chain_reasoner.steps} done={inner.chain_reasoner.done} '
          f'{"OK" if ok else "误"}', flush=True)
    print(f'RESULT seed={seed} succ_ok={succ_ok} {"PASS" if ok else "FAIL"}', flush=True)


if __name__ == '__main__':
    for s in (1, 3):
        main(s, 5)
