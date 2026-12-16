# -*- coding: utf-8 -*-
"""probe_696_chain.py —— 空间链地基：N 个同形不同色圆同场，概念独立 + 真实位置有序。

N 个 circle/color_i 排一列（不同色避免前端连通域合并），训练后：
  - 应形成 N 个独立概念（每色一个）。
  - vis_channel 应随真实 x 递增。
这是多步空间链推理（沿 right_of 走）的概念与位置地基。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, _make_frame, SCALES


def id_of(oc):
    sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
    return (sh, co) if sh is not None and co is not None else None


def run(seed, n):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['ts_enabled'] = False
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_696'),
                   scale_name='small', seed=seed, core_overrides=ov)
    m = c.model; cm = m.contract.concept_mgr(); t = 0
    objs = [('circle', i + 1, 2 + i * 5, 8, 4) for i in range(n)]
    frame = _make_frame(objs)
    for i in range(200):
        m.step(t, {'vision': frame, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1
    got = {}
    for cid, oc in cm.concepts.items():
        iid = id_of(oc)
        if iid:
            got[iid] = oc.get('vis_channel')
    expect = [('circle', f'color_{i+1}') for i in range(n)]
    have = [e for e in expect if e in got]
    chans = [got[e] for e in expect if e in got and got[e] is not None]
    ordered = all(chans[i] < chans[i + 1] for i in range(len(chans) - 1)) if len(chans) > 1 else False
    print(f'[N={n}] seed={seed} 概念数={len(got)} 身份={sorted(got)}', flush=True)
    for e in expect:
        print(f'    {e}: vis_channel={got.get(e)}', flush=True)
    print(f'    齐={len(have)==n} 位置有序={ordered} chans={[round(x,1) for x in chans]}', flush=True)
    print(f'RESULT [N={n}] seed={seed} complete={len(have)==n} ordered={ordered}', flush=True)


if __name__ == '__main__':
    for n in (3, 4):
        for s in (1, 3):
            run(s, n)
