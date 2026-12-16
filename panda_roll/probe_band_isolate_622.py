# -*- coding: utf-8 -*-
"""probe_band_isolate_622.py —— #622 分段隔离对照只读取证。

先纯 LOW 段、再纯 HIGH 段，分别 dump 各概念 raw audio 三档桶，判断跨档
混绑是前端误标 / 签名窗口跨段累积 / 核心簇不纯。只读账本，不改状态。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import TENNGeneralModel  # noqa: E402
from train_curriculum import (SCALES, LOW, HIGH, WEAK,  # noqa: E402
                              FRAME_CIRCLE, FRAME_SQUARE, FRAME_TRIANGLE)


def dump(tag, m):
    cm = m.contract.concept_mgr()
    concepts = m.contract.concepts()
    print('-' * 88)
    print(tag, '| 概念数=', len(concepts))
    print('%-5s %-24s %-9s %-9s %-9s' % ('cid', 'identity', 'low', 'mid', 'high'))
    for cid, oc in sorted(concepts.items()):
        attrs = oc.get('attrs', {})
        ident = (attrs.get('vision_shape'), attrs.get('vision_color'))
        raw = oc.get('raw', {}).get('audio', {})
        print('%-5d %-24s %-9.2f %-9.2f %-9.2f' % (
            cid, str(ident),
            float(raw.get('low', 0.0)), float(raw.get('mid', 0.0)),
            float(raw.get('high', 0.0))))


def main():
    ov = SCALES['small']['core_overrides']
    m = TENNGeneralModel(out_dir='outputs/curriculum', seed=20261209,
                         core_overrides=ov)
    # 段 A：纯 LOW（蓝圆）24 拍
    for t in range(24):
        m.step(t, {'vision': FRAME_CIRCLE, 'audio': LOW[t % len(LOW)]})
    dump('段A 纯LOW(蓝圆)', m)
    # 段 B：纯 HIGH（红方）24 拍
    for t in range(24, 48):
        m.step(t, {'vision': FRAME_SQUARE, 'audio': HIGH[t % len(HIGH)]})
    dump('段B 纯HIGH(红方)', m)
    # 段 C：纯 WEAK（三角）24 拍
    for t in range(48, 72):
        m.step(t, {'vision': FRAME_TRIANGLE, 'audio': WEAK[t % len(WEAK)]})
    dump('段C 纯WEAK(三角)', m)


if __name__ == '__main__':
    main()
