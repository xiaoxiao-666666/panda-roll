# -*- coding: utf-8 -*-
"""probe_692_crosstalk_diag.py —— 复现串扰激活来源只读插桩（_assign_concept 级）。"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, WEAK, _make_frame, SCALES

SHAPES = ['circle', 'square', 'triangle']
AUDIOS = [LOW, HIGH, WEAK]
PAIRS = [('circle', 1), ('square', 2), ('triangle', 3), ('circle', 2),
         ('square', 1), ('circle', 4), ('triangle', 2), ('square', 4),
         ('triangle', 1), ('circle', 3), ('square', 3), ('triangle', 4)]
FRAMES = {(sh, co): _make_frame([(sh, co, 4 + (i % 3) * 4, 8, 4 if sh == 'circle' else 3)])
          for i, (sh, co) in enumerate(PAIRS)}


def id_of(oc):
    if not oc:
        return None
    sh = oc.get('attrs', {}).get('vision_shape'); co = oc.get('attrs', {}).get('vision_color')
    return (sh, int(str(co).split('_')[-1])) if sh is not None and co is not None else None


def main(seed=3):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['ts_enabled'] = False
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_692'),
                   scale_name='small', seed=seed, core_overrides=ov)
    m = c.model; cm = m.contract.concept_mgr(); t = 0
    for pair in PAIRS:
        audio = AUDIOS[SHAPES.index(pair[0])]
        for i in range(36):
            m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0); t += 1

    cur_pair = [None]
    log = []
    orig = cm._assign_concept

    def wrap(members, sig, raw):
        r = orig(members, sig, raw)
        if r is None:
            return r
        act, cid, mem = r
        iid = id_of(cm.concepts.get(cid))
        if cur_pair[0] and act in ('merge', 'bind') and iid and iid != cur_pair[0]:
            cpv = cm._current_period_vision_raw(members)
            log.append({'act': act, 'wrong_id': iid, 't': cm.t,
                        'sig_vision': (sig.get('vision') or {}),
                        'cur_period_vision': cpv})
        return act, cid, mem

    cm._assign_concept = wrap
    target = ('circle', 4)
    cur_pair[0] = target
    audio = AUDIOS[SHAPES.index(target[0])]
    for i in range(12):
        m.step(t, {'vision': FRAMES[target], 'audio': audio[i % len(audio)]}, credit=0); t += 1
    cm._assign_concept = orig
    print(f'复现{target} 错误身份归属事件数={len(log)}', flush=True)
    for e in log[:12]:
        print('  ', e, flush=True)
    if not log:
        print('  _assign_concept 无错误归属 → 串扰来自其他 last_active 推进路径', flush=True)


if __name__ == '__main__':
    main(3)
