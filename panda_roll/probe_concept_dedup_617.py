# -*- coding: utf-8 -*-
"""
probe_concept_dedup_617.py —— 概念同源回并 / 混绑取证只读探针（不写状态）。

跑一遍 small 基线课程后，逐概念 dump：身份码 code、成员数、三模态主导标签、
签名标签集；并计算概念对之间的签名距离与身份码一致性，判断：
  - 碎裂概念是否同源（code 相同/三模态主导一致，可回并到同一锚点）；
  - 混绑概念内部是否压着互斥标签（不同对象被平均）。
为合规分化切口（收紧合并防混绑 + 同源回并防碎裂）取证据。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_curriculum import Curriculum, SCALES  # noqa: E402

SHAPE_TAGS = {'circle', 'square', 'blob', 'triangle', 'quad'}


def _dominant(sig, mod):
    d = sig.get(mod, {})
    if not d:
        return None
    return max(d.items(), key=lambda kv: kv[1])[0]


def _mod_dominant(oc, mod):
    """模态主导：形状/颜色分列（与 concept 属性提取同口径）。"""
    vis = oc['sig'].get('vision', {})
    if mod == 'vision_shape':
        sh = ((t, v) for t, v in vis.items() if t in SHAPE_TAGS)
        return max(sh, key=lambda kv: kv[1], default=(None, 0.0))[0]
    if mod == 'vision_color':
        co = ((t, v) for t, v in vis.items() if t.startswith('color_'))
        return max(co, key=lambda kv: kv[1], default=(None, 0.0))[0]
    return _dominant(oc['sig'], mod)


def main():
    cur = Curriculum(out_dir=os.path.join('outputs', 'curriculum'),
                     seed=20261209, scale_name='small',
                     core_overrides=SCALES['small']['core_overrides'])
    cur.run(rounds=1)
    cm = cur.model.contract.concept_mgr()
    concepts = cm.concepts

    rows = []
    print('=' * 76)
    print('概念总数 = %d' % len(concepts))
    print('-' * 76)
    for cid, oc in sorted(concepts.items()):
        code = oc.get('code')
        shape = _mod_dominant(oc, 'vision_shape')
        color = _mod_dominant(oc, 'vision_color')
        audio = _mod_dominant(oc, 'audio')
        vis_tags = list(oc['sig'].get('vision', {}).keys())
        aud_tags = list(oc['sig'].get('audio', {}).keys())
        rows.append({'cid': cid, 'code': code, 'shape': shape, 'color': color,
                     'audio': audio, 'n': len(oc['cluster_ids']),
                     'vis': vis_tags, 'aud': aud_tags})
        print('cid=%s code=%s 成员=%d 形状=%s 颜色=%s 音高=%s'
              % (cid, code, len(oc['cluster_ids']), shape, color, audio))
        print('    视觉标签=%s' % vis_tags)
        print('    音频标签=%s' % aud_tags)
        print('-' * 76)

    # 概念对：同源（code 一致或形状+颜色+音高全同）vs 混绑（互斥标签共存）
    print('=' * 76)
    print('概念对同源/混绑核查')
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            same_code = a['code'] is not None and a['code'] == b['code']
            same_id = (a['shape'] == b['shape'] and a['color'] == b['color']
                       and a['audio'] == b['audio'])
            # 混绑：同一概念视觉标签里同时出现两套互斥形状或颜色
            vis_conflict = len({t for t in a['vis'] if t in SHAPE_TAGS}) > 1 or \
                len({t for t in a['vis'] if t.startswith('color_')}) > 1
            mark = []
            if same_code or same_id:
                mark.append('同源可回并')
            if vis_conflict:
                mark.append('视觉混绑')
            if mark:
                print('  cid %s<->%s: %s | 身份=(%s,%s,%s) vs (%s,%s,%s)'
                      % (a['cid'], b['cid'], '、'.join(mark),
                         a['shape'], a['color'], a['audio'],
                         b['shape'], b['color'], b['audio']))


if __name__ == '__main__':
    main()
