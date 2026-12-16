# -*- coding: utf-8 -*-
"""probe_combo_608.py — dump 实测签名键、组合标签部件、概念属性，定位映射断点。"""
from train_curriculum import Curriculum, SCALES


def main():
    cur = Curriculum(out_dir='outputs/curriculum', seed=20261209,
                     scale_name='small',
                     core_overrides=SCALES['small']['core_overrides'])
    stages = [
        ('S1', 18, cur._ev_s1_blue, None),
        ('S2', 16, cur._ev_s2_square, None),
        ('S3', 16, cur._ev_s3_triangle, None),
        ('S4', 28, cur._ev_s4_spaced1, None),
        ('S5', 24, cur._ev_s5_trio, None),
    ]
    for label, steps, ev_fn, credit_fn in stages:
        cur.run_stage(label, steps, ev_fn, credit_fn)

    print('=== 概念账本 attrs / active ===')
    for cid, oc in cur.model.contract.concepts().items():
        print(' cid=%s attrs=%s active=%.3f' % (cid, oc.get('attrs'), oc.get('active', 0.0)))
        print('    sig.vision=%s' % oc.get('sig', {}).get('vision'))

    print('=== open_perception combos ===')
    for tg in cur.model.open_perception.combos():
        print(' ', tg)


if __name__ == '__main__':
    main()
