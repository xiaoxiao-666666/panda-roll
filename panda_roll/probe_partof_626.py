# -*- coding: utf-8 -*-
"""probe_partof_626.py —— part_of 临时边/共现证据/combination 标签只读压实。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_curriculum import Curriculum, SCALES  # noqa: E402


def main(scale='large'):
    ov = SCALES[scale]['core_overrides']
    cur = Curriculum(out_dir='outputs/curriculum', seed=20261209,
                     scale_name=scale, core_overrides=ov)
    cur.run(1)
    m = cur.model
    rel = m.concept_rel
    sm = rel.summary()
    print('=' * 76)
    print('规模=%s 末拍 part_of 链路' % scale)
    print('phase_s=%.4f theta=%.3f seg_n=%d' % (
        rel.phase_s, 0.5 + 0.5 * rel.phase_s,
        len(m.contract.core().replay_segments())))
    print('part_of 正式边=%s' % sm['part_of'])
    print('临时边 n_prov=%d 过期=%d' % (sm['n_prov'], sm['expired']))
    print('combo_evidence=%s' % sm['combo_evidence'])
    print('combos 标签数=%d' % len(m.open_perception.combos()))
    for tg in m.open_perception.combos()[:6]:
        print('  combo parts=%s' % tg['parts'])
    # 统计各阶段 combination 标签累计：复用 open_tags 仅末拍，读 combo_evidence 即历史累加
    print('概念身份映射:')
    for cid, oc in m.contract.concepts().items():
        print('  cid=%d attrs=%s' % (cid, oc.get('attrs', {})))
    print('=' * 76)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'large')
