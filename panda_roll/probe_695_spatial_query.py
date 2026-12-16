# -*- coding: utf-8 -*-
"""probe_695_spatial_query.py —— 开放域语义：空间关系查询实测。

多对象同场（不同色避免前端连通域合并），训练后用 concept.spatial_query 查询：
  2 对象：leftmost/rightmost。
  3 对象：leftmost/rightmost + 中间对象的 left_of/right_of 邻居。
判据：查询返回的概念身份与真实摆放一致。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, _make_frame, SCALES


def run(seed, objs, checks, tag):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['ts_enabled'] = False
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_695'),
                   scale_name='small', seed=seed, core_overrides=ov)
    m = c.model; cm = m.contract.concept_mgr(); t = 0
    frame = _make_frame(objs)
    for i in range(150):
        m.step(t, {'vision': frame, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1
    # 身份→cid（颜色统一为原始字符串 'color_N'，与 spatial_query 返回的 _identity_of 一致）
    def id_of(oc):
        sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
        return (sh, co) if sh is not None and co is not None else None
    id2cid = {}
    for cid, oc in cm.concepts.items():
        iid = id_of(oc)
        if iid:
            id2cid[iid] = cid
    print(f'[{tag}] seed={seed} 概念身份={sorted(id2cid)}', flush=True)
    npass = 0
    for desc, kind, cidkey, expect in checks:
        cid = id2cid.get(cidkey) if cidkey else None
        got = cm.spatial_query(kind, cid)
        ok = (got == expect)
        npass += 1 if ok else 0
        print(f'  {desc}: 期望{expect} 实得{got} {"OK" if ok else "误"}', flush=True)
    print(f'RESULT [{tag}] seed={seed} {npass}/{len(checks)}', flush=True)


if __name__ == '__main__':
    two = [('circle', 1, 4, 8, 4), ('square', 2, 11, 8, 3)]
    checks2 = [('最左', 'leftmost', None, ('circle', 'color_1')),
               ('最右', 'rightmost', None, ('square', 'color_2'))]
    for s in (1, 3):
        run(s, two, checks2, '2obj')
    three = [('circle', 1, 4, 8, 4), ('square', 2, 8, 8, 3), ('triangle', 3, 12, 8, 3)]
    checks3 = [('最左', 'leftmost', None, ('circle', 'color_1')),
               ('最右', 'rightmost', None, ('triangle', 'color_3')),
               ('方的左邻', 'left_of', ('square', 'color_2'), ('circle', 'color_1')),
               ('方的右邻', 'right_of', ('square', 'color_2'), ('triangle', 'color_3'))]
    for s in (1, 3):
        run(s, three, checks3, '3obj')
