# -*- coding: utf-8 -*-
"""
probe_sibling_diag_617.py —— 同源回并匹配诊断（只读，不改主链状态）。

跑完 small 课程后，逐对概念拆解 _sibling_match 判定：
  - 匹配：same_code / same_labels 哪一路成立；
  - 不匹配：身份不一致 / 标签实质不足 / 成员重叠过高。
并在结尾手动调一次 _merge_siblings（仅诊断，不回写课程产物），统计实际被并对数。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_curriculum import Curriculum, SCALES  # noqa: E402


def _dom(cm, oc):
    return cm._dominant_labels(oc['sig'])


def main():
    cur = Curriculum(out_dir=os.path.join('outputs', 'curriculum'),
                     seed=20261209, scale_name='small',
                     core_overrides=SCALES['small']['core_overrides'])
    cur.run(rounds=1)
    cm = cur.model.contract.concept_mgr()
    concepts = list(cm.concepts.items())
    n0 = len(concepts)
    print('=' * 76)
    print('概念总数 = %d' % n0)
    for ca, oc in sorted(cm.concepts.items()):
        la = _dom(cm, oc)
        vis = oc['sig'].get('vision', {})
        aud = oc['sig'].get('audio', {})
        print('cid=%3d code=%s 成员=%d 主导=(%s,%s,%s)'
              % (ca, oc.get('code'), len(oc['cluster_ids']), la[0], la[1], la[2]))
        print('      vis=%s' % {k: round(v, 2) for k, v in vis.items()})
        print('      aud=%s' % {k: round(v, 2) for k, v in aud.items()})

    matched = []
    reasons = {'code': 0, 'labels': 0}
    reject = {'id_diff': 0, 'thin': 0, 'overlap': 0}
    for i, (ca, a) in enumerate(concepts):
        for cb, b in concepts[i + 1:]:
            la, lb = _dom(cm, a), _dom(cm, b)
            same_code = a.get('code') is not None and a['code'] == b.get('code')
            same_labels = all(la[k] is not None and la[k] == lb[k] for k in range(3))
            if not (same_code or same_labels):
                reject['id_diff'] += 1
                continue
            thin = (sum(len(d) for d in a['sig'].values()) < 2 or
                    sum(len(d) for d in b['sig'].values()) < 2)
            if thin:
                reject['thin'] += 1
                continue
            inter = len(a['cluster_ids'] & b['cluster_ids'])
            ov = inter / float(max(1, min(len(a['cluster_ids']), len(b['cluster_ids']))))
            if ov > 0.8:
                reject['overlap'] += 1
                continue
            matched.append((ca, cb, la, lb, ov))
            if same_code:
                reasons['code'] += 1
            if same_labels:
                reasons['labels'] += 1

    print('同源可回并对 = %d（code 路 %d / labels 路 %d）'
          % (len(matched), reasons['code'], reasons['labels']))
    print('拒绝 = %d（身份不一致 %d / 标签薄 %d / 重叠过高 %d）'
          % (sum(reject.values()), reject['id_diff'], reject['thin'], reject['overlap']))
    print('-' * 76)
    for ca, cb, la, lb, ov in matched[:20]:
        print('  cid %s<->%s 身份=(%s,%s,%s) 重叠=%.2f' % (ca, cb, la[0], la[1], la[2], ov))

    # code 相同对单独列（诊断身份码同源路径是否被门槛误拦）
    print('-' * 76)
    by_code = {}
    for ca, oc in cm.concepts.items():
        by_code.setdefault(oc.get('code'), []).append(ca)
    for code, ids in by_code.items():
        if len(ids) > 1:
            for i, ca in enumerate(ids):
                for cb in ids[i + 1:]:
                    a, b = cm.concepts[ca], cm.concepts[cb]
                    inter = len(a['cluster_ids'] & b['cluster_ids'])
                    ov = inter / float(max(1, min(len(a['cluster_ids']), len(b['cluster_ids']))))
                    la, lb = _dom(cm, a), _dom(cm, b)
                    print('code=%s cid=%s<->%s 成员=%d/%d 重叠=%.2f 主导=(%s,%s,%s)vs(%s,%s,%s)'
                          % (code, ca, cb, len(a['cluster_ids']), len(b['cluster_ids']), ov,
                             la[0], la[1], la[2], lb[0], lb[1], lb[2]))

    # labels 同源对单独列（诊断主导标签一致路径的重叠分布）
    print('-' * 76)
    for i, (ca, a) in enumerate(concepts):
        for cb, b in concepts[i + 1:]:
            la, lb = _dom(cm, a), _dom(cm, b)
            same_labels = all(la[k] is not None and la[k] == lb[k] for k in range(3))
            if not same_labels:
                continue
            inter = len(a['cluster_ids'] & b['cluster_ids'])
            ov = inter / float(max(1, min(len(a['cluster_ids']), len(b['cluster_ids']))))
            print('labels同 cid=%s<->%s 成员=%d/%d 重叠=%.2f'
                  % (ca, cb, len(a['cluster_ids']), len(b['cluster_ids']), ov))

    # 手动诊断性回并（不写回课程产物），看实际并掉多少
    before = len(cm.concepts)
    merged = cm._merge_siblings()
    after = len(cm.concepts)
    print('=' * 76)
    print('诊断回并：前 %d → 后 %d，实际并掉 %d 对' % (before, after, len(merged)))
    for ca, cb in merged[:20]:
        print('  并 cid %s ← %s' % (ca, cb))


if __name__ == '__main__':
    main()
