# -*- coding: utf-8 -*-
"""
probe_concept_split_616.py —— 概念分裂现状只读探针（不写任何状态）。

跑一遍 small 基线课程后，逐概念 dump：成员数 / 签名标签 / 属性 / 活性 / 状态，
并计算概念内部分化度（成员两两近窗共现，判断是否存在低共现的两个子集）。
用于定位「混绑成少数概念」还是「碎成多个小概念」，为合规分裂切口取证据。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_curriculum import Curriculum, SCALES, BLUE_CIRCLE_ID, RED_SQUARE_ID  # noqa: E402


def _cofire_split(members, l1_win):
    """成员近窗两两共现矩阵 → 粗略二分分化度。

    返回 (组内平均共现, 组间平均共现, 组A大小, 组B大小)。
    共现 = 两成员同拍发放次数 / 窗口长度；分化强时组内高、组间低。
    """
    mem = list(members)
    if len(mem) < 4:
        return None
    n = len(l1_win)
    if n == 0:
        return None
    fire = {m: sum(1 for s in l1_win if m in s) / n for m in mem}
    # 按近窗发放率中位数二分（高发放组 vs 低发放组）
    order = sorted(mem, key=lambda m: fire[m], reverse=True)
    half = len(order) // 2
    grp_a, grp_b = set(order[:half]), set(order[half:])

    def cof(x, y):
        c = 0
        for s in l1_win:
            if x in s and y in s:
                c += 1
        return c / n

    within, between = [], []
    for i, x in enumerate(mem):
        for y in mem[i + 1:]:
            v = cof(x, y)
            if (x in grp_a and y in grp_a) or (x in grp_b and y in grp_b):
                within.append(v)
            else:
                between.append(v)
    wi = sum(within) / max(1, len(within))
    bi = sum(between) / max(1, len(between))
    return round(wi, 3), round(bi, 3), len(grp_a), len(grp_b)


def main():
    cur = Curriculum(out_dir=os.path.join('outputs', 'curriculum'),
                      seed=20261209, scale_name='small',
                      core_overrides=SCALES['small']['core_overrides'])
    cur.run(rounds=1)
    cm = cur.model.contract.concept_mgr()
    concepts = cm.concepts
    win = list(cm.core.repr.l1_window)

    print('=' * 76)
    print('概念总数 = %d；集群数 = %d；窗口长度 = %d'
          % (len(concepts), len(cm.core.clusters()), len(win)))
    print('-' * 76)
    for cid, oc in sorted(concepts.items()):
        attrs = oc.get('attrs', {})
        sig = oc.get('sig', {})
        sig_tags = {m: list(d.keys()) for m, d in sig.items()}
        split = _cofire_split(oc['cluster_ids'], win)
        print('概念 cid=%s 成员=%d 状态=%s 活性=%.3f 名=%s'
              % (cid, len(oc['cluster_ids']), oc.get('status'),
                 oc.get('active', 0.0), oc.get('name')))
        print('    属性: 形状=%s 颜色=%s' % (attrs.get('vision_shape'), attrs.get('vision_color')))
        print('    签名标签: %s' % sig_tags)
        if split is not None:
            print('    内部分化 组内共现=%.3f 组间共现=%.3f (A=%d B=%d)'
                  % (split[0], split[1], split[2], split[3]))
        print('-' * 76)

    # 身份真值对照
    print('真值: 蓝圆=%s 红方=%s' % (BLUE_CIRCLE_ID, RED_SQUARE_ID))
    for cid, oc in sorted(concepts.items()):
        attrs = oc.get('attrs', {})
        ident = (attrs.get('vision_shape'), attrs.get('vision_color'))
        if ident[0] is not None:
            mark = ''
            if ident == BLUE_CIRCLE_ID:
                mark = ' <== 蓝圆'
            elif ident == RED_SQUARE_ID:
                mark = ' <== 红方'
            print('  cid=%s 身份=%s%s' % (cid, ident, mark))


if __name__ == '__main__':
    main()
