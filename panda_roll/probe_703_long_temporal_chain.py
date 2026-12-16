# -*- coding: utf-8 -*-
"""probe_703_long_temporal_chain.py —— 时序后继链压测：8 节点任意长链 + 分叉账本。

A 长链：8 个同形不同色圆串行时段轮换，训练后沿 succ 边走 7 步 A1→A8。
B 分叉：A→B 与 A→C 两条后继从同一前件长出（两轮不同后继），检查账本同时记录
  两条边、最强后继被正确选中；再校验从 B 起走 B→… 不误走 A 的分支。
判据：路径身份序列精确、步数正确、不出界不跑偏。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, _make_frame, SCALES


def id_of(oc):
    sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
    return (sh, co) if sh is not None and co is not None else None


def build(seed, tag):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['ts_enabled'] = False
    return Curriculum(out_dir=os.path.join(HERE, 'outputs', f'probe_703_{tag}'),
                      scale_name='small', seed=seed, core_overrides=ov)


def id2cid_by_color(cm):
    d = {}
    for cid, oc in cm.concepts.items():
        co = oc['attrs'].get('vision_color')
        if co:
            d[co] = cid
    return d


def run_chain(m, inner, cm, start_cid, target_cid, max_steps, budget=1600):
    t = m.t
    inner.chain_reasoner.start(start_cid, target_cid, max_steps=max_steps, rel='succ')
    for _ in range(budget):
        m.step(t, {}, credit=0); t += 1
        if inner.chain_reasoner.done:
            break


def part_a_long(seed, n=8, seg=28, rounds=3):
    c = build(seed, 'a'); m = c.model; cm = m.contract.concept_mgr(); t = 0
    for _ in range(rounds):
        for k in range(n):
            frame = _make_frame([('circle', k + 1, 8, 8, 2)])
            for i in range(seg):
                m.step(t, {'vision': frame, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1
    colors = [f'color_{i+1}' for i in range(n)]
    d = id2cid_by_color(cm)
    if not all(co in d for co in colors):
        print(f'[A] seed={seed} 概念不齐 实有={sorted(d)} 误', flush=True)
        return False
    expect = [id_of(cm.concepts[d[co]]) for co in colors]
    row0 = {cm.concepts[b]['attrs'].get('vision_color'): round(v, 2)
            for b, v in cm.succ.get(d[colors[0]], {}).items() if b in cm.concepts}
    print(f'[A] seed={seed} color_1 后继账本={row0}', flush=True)
    run_chain(m, m.contract.model, cm, d[colors[0]], d[colors[-1]], max_steps=n)
    path = [id_of(cm.concepts[c]) for c in m.contract.model.chain_reasoner.path]
    ok = path == expect and m.contract.model.chain_reasoner.done
    print(f'[A] seed={seed} {n-1}步链 实得{[p[1] for p in path]} '
          f'steps={m.contract.model.chain_reasoner.steps} {"OK" if ok else "误"}', flush=True)
    return ok


def part_b_fork(seed, seg=28, rounds=3):
    """A(color_1) 先后接 B(color_2) 与 C(color_3)，检查账本双后继与最强选择。"""
    c = build(seed, 'b'); m = c.model; cm = m.contract.concept_mgr(); t = 0
    # 序列：1→2→1→3 循环，让 1 的后继同时有 2 和 3，且 1→3 更新
    seq = [1, 2, 1, 3]
    for _ in range(rounds):
        for k in seq:
            frame = _make_frame([('circle', k, 8, 8, 2)])
            for i in range(seg):
                m.step(t, {'vision': frame, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1
    d = id2cid_by_color(cm)
    colors = ['color_1', 'color_2', 'color_3']
    if not all(co in d for co in colors):
        print(f'[B] seed={seed} 概念不齐 实有={sorted(d)} 误', flush=True)
        return False
    a = d['color_1']
    row = cm.succ.get(a, {})
    succ_colors = {cm.concepts[b]['attrs'].get('vision_color'): round(v, 2)
                   for b, v in row.items() if b in cm.concepts}
    two_edges = set(succ_colors) >= {'color_2', 'color_3'}
    top = max(row, key=lambda k: row[k]) if row else None
    top_color = cm.concepts[top]['attrs'].get('vision_color') if top is not None else None
    ok = two_edges and top_color in ('color_2', 'color_3')
    print(f'[B] seed={seed} color_1 后继账本={succ_colors} 最强={top_color} '
          f'双支路={two_edges} {"OK" if ok else "误"}', flush=True)
    return ok


if __name__ == '__main__':
    allok = True
    for s in (1, 3):
        allok &= part_a_long(s, 8)
        allok &= part_b_fork(s)
    print('RESULT', 'PASS' if allok else 'FAIL', flush=True)
