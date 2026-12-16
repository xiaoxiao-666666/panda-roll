# -*- coding: utf-8 -*-
"""probe_abstain_flag_612.py —— 只读诊断：核对 abstain_flag 是否每拍复位（#612）。

跑 S1 蓝圆连贯段，逐拍打印 model.abstain_flag / rc.last_decision /
conf / margin / 活跃概念数；只读不改主链状态。
"""

from train_curriculum import FRAME_CIRCLE, LOW
from model import TENNGeneralModel


def main():
    model = TENNGeneralModel(out_dir='outputs/probe612', seed=20261211)
    sticky = 0
    for i in range(18):
        ext = {'vision': FRAME_CIRCLE, 'audio': LOW[i % len(LOW)]}
        model.step(i, ext, credit=0)
        rc = model.reasoning_core
        flag = bool(getattr(model.model, 'abstain_flag', False))
        conf = getattr(model.model, 'reasoning_confidence', 0.0)
        active = len(model.contract.concept_mgr().active_concepts())
        if flag and rc.last_decision != 'abstain':
            sticky += 1
        print('t=%2d flag=%-5s decision=%-10s conf=%.3f margin=%.4f active=%d'
              % (i, flag, rc.last_decision, conf, rc.last_margin, active))
    print('--- 粘滞拍（flag=True 但本拍非 abstain）=%d' % sticky)


if __name__ == '__main__':
    main()
