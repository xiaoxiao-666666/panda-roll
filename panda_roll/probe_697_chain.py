# -*- coding: utf-8 -*-
"""probe_697_chain.py —— 长程链式推理实测（结论回注多步串联）。

4 对象同场建立空间链（位置安全不出界）。ChainReasoner 从起点沿空间序向右，
每步脉冲推理柱 A/B 竞争选后继、结论回注，串联多步到目标。
  - 全链：最左→最右 = 3 步（突破原 max_steps=3 上限）。
  - 部分链：最左→第 3 个 = 2 步。
判据：success=True 且路径身份与真实空间序一致。双 seed。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, _make_frame, SCALES
from chain_reasoning import ChainReasoner

# 4 对象，形状交替、颜色区分，位置 x=3,6,9,12 半径 3（安全不出界）
OBJS = [('square', 1, 3, 8, 3), ('triangle', 2, 6, 8, 3),
        ('square', 3, 9, 8, 3), ('triangle', 4, 12, 8, 3)]
EXPECT = [('square', 'color_1'), ('triangle', 'color_2'),
          ('square', 'color_3'), ('triangle', 'color_4')]


def id_of(oc):
    sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
    return (sh, co) if sh is not None and co is not None else None


def main(seed=1):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['ts_enabled'] = False
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_697'),
                   scale_name='small', seed=seed, core_overrides=ov)
    m = c.model; cm = m.contract.concept_mgr(); t = 0
    frame = _make_frame(OBJS)
    for i in range(180):
        m.step(t, {'vision': frame, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1
    id2cid = {}
    for cid, oc in cm.concepts.items():
        iid = id_of(oc)
        if iid:
            id2cid[iid] = cid
    print(f'seed={seed} 概念身份={sorted(id2cid)} vis_channel='
          f'{[(iid, round(cm.concepts[cid].get("vis_channel") or -1, 1)) for iid, cid in sorted(id2cid.items())]}', flush=True)
    if len(id2cid) < 4:
        print(f'  概念不足4，链式前置未满足', flush=True)
        return
    m.reasoning.stage = 'idle'  # 复位推理柱

    def run_chain(start_id, target_id, label):
        cr = ChainReasoner(m.reasoning, cm)
        m.reasoning.stage = 'idle'
        cr.start(id2cid[start_id], id2cid[target_id], 'right', max_steps=8)
        tb = 100000
        for tt in range(tb, tb + 400):
            cr.step(tt)
            if not cr.active:
                break
        path_ids = [id_of(cm.concepts[cid]) for cid in cr.path]
        i0 = EXPECT.index(start_id); i1 = EXPECT.index(target_id)
        expect_path = EXPECT[i0:i1 + 1]
        ok = bool(cr.success) and path_ids == expect_path
        print(f'  [{label}] 步数={len(cr.path)-1} success={cr.success} 路径={path_ids} '
              f'期望={expect_path} {"OK" if ok else "误"}', flush=True)
        return ok

    n = 0; tot = 0
    tot += 1; n += 1 if run_chain(EXPECT[0], EXPECT[3], '全链3步') else 0
    tot += 1; n += 1 if run_chain(EXPECT[0], EXPECT[2], '部分2步') else 0
    tot += 1; n += 1 if run_chain(EXPECT[1], EXPECT[3], '中起2步') else 0
    print(f'RESULT seed={seed} chain {n}/{tot}', flush=True)


if __name__ == '__main__':
    for s in (1, 3):
        main(s)
