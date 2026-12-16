# -*- coding: utf-8 -*-
"""probe_693_spatial.py —— 真实空间关系验证（_vision_channel_of 用真实质心 channel）。

左圆(circle/1, 小 x) 与 右方(square/2, 大 x) 同场，训练后：
  - 两概念 vis_channel 应反映真实左右（circle < square）。
  - left_of/right_of 关系方向应与真实摆放一致。
对照旧实现（标签哈希%24 伪空间序）。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, _make_frame, SCALES


def id_of(oc):
    sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
    return (sh, int(str(co).split('_')[-1])) if sh is not None and co is not None else None


def main(seed=1):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['ts_enabled'] = False
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_693'),
                   scale_name='small', seed=seed, core_overrides=ov)
    m = c.model; cm = m.contract.concept_mgr(); t = 0
    # 左圆 x=2、右方 x=13（同一水平带 y=8），不同色避免前端连通域合并
    frame = _make_frame([('circle', 1, 2, 8, 4), ('square', 2, 13, 8, 3)])
    for i in range(120):
        m.step(t, {'vision': frame, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1
    print(f'seed={seed} 训练后概念：', flush=True)
    rows = []
    for cid, oc in cm.concepts.items():
        iid = id_of(oc)
        vc = oc.get('vis_channel')
        rows.append((iid, vc, dict(oc.get('relations', {}))))
    for iid, vc, rel in sorted(rows, key=lambda r: (r[1] is None, r[1])):
        print(f'  身份={iid} vis_channel={None if vc is None else round(vc,2)} relations={rel}', flush=True)
    cs = {iid: vc for iid, vc, _r in rows if iid and vc is not None}
    if ('circle', 1) in cs and ('square', 2) in cs:
        ok = cs[('circle', 1)] < cs[('square', 2)]
        print(f'  真实左右序: circle/1={cs[("circle",1)]:.2f} < square/2={cs[("square",2)]:.2f} ? {ok}', flush=True)
        print(f'RESULT seed={seed} spatial_order={"PASS" if ok else "FAIL"}', flush=True)
    else:
        print('  两对象 vis_channel 未都取得', cs, flush=True)


if __name__ == '__main__':
    for s in (1, 3):
        main(s)
