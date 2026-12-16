# -*- coding: utf-8 -*-
"""probe_concl_sync_625.py —— 逐拍跟踪 model/reasoning 两层结论字段同步（只读）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_curriculum import Curriculum, SCALES  # noqa: E402


def main(scale='large'):
    ov = SCALES[scale]['core_overrides']
    cur = Curriculum(out_dir='outputs/curriculum', seed=20261209,
                     scale_name=scale, core_overrides=ov)
    m = cur.model
    base = m.model
    orig_step = m.step
    seen = {}

    def wrapped(t, ext, credit=0):
        orig_step(t, ext, credit)
        rl = base.reasoning.last_conclusion
        ml = base.last_conclusion
        key_r = rl['t'] if rl is not None else None
        if credit == -1:
            print('t=%d credit=-1 回滚 | stage=%s reasoning.last=%s model.last=%s'
                  % (t, base.reasoning.stage,
                     key_r, 'None' if ml is None else ml['t']))
        if key_r != seen.get('r'):
            print('t=%d stage=%s reasoning 新结论 t=%s winner=%s | model.last=%s'
                  % (t, base.reasoning.stage, key_r,
                     rl['winner'] if rl else None,
                     'None' if ml is None else ml['t']))
        elif ml != seen.get('m'):
            print('t=%d model.last=%s' % (t, 'None' if ml is None else ml['t']))
        seen['r'] = key_r
        seen['m'] = ml

    m.step = wrapped
    cur.run(1)
    print('=' * 76)
    print('末拍 model.last_conclusion=%s' % base.last_conclusion)
    print('末拍 reasoning.last_conclusion=%s' % base.reasoning.last_conclusion)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'large')
