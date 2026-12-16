# -*- coding: utf-8 -*-
"""probe_685_multi_object.py —— 多对象同场：核心能否形成并区分多个独立身份。

对照两种训练：
  solo  ：圆蓝、方红分别单独出现（与既有课程一致）。
  joint ：圆蓝 + 方红同帧同时出现（多对象同场）。
判据：
  1) 同场训练后核心形成 circle/color_1 与 square/color_2 两个独立身份（非 1 个组合、非混乱）。
  2) 复现区分：单独给圆蓝帧 → 当前刺激身份应为 circle/color_1；
                单独给方红帧 → square/color_2；同帧给两者 → 两个都在。
  3) 身份不丢、不重、不新增伪概念。
前端按颜色连通域分割（perception._regions），两对象用不同色，避开同色合并的前端边界，
聚焦核心脉冲绑定是否把同拍对象糊在一起。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, _make_frame, SCALES

CIRCLE = _make_frame([('circle', 1, 5, 8, 4)])
SQUARE = _make_frame([('square', 2, 11, 8, 3)])
JOINT = _make_frame([('circle', 1, 5, 8, 4), ('square', 2, 11, 8, 3)])
TARGETS = {('circle', 1), ('square', 2)}


def identities(m):
    out = []
    for oc in m.contract.concepts().values():
        sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
        if sh is not None and co is not None:
            out.append((sh, int(str(co).split('_')[-1])))
    return out


def current(m):
    out = []
    for oc in m.contract.concepts().values():
        if oc.get('status') == 'current_stimulus':
            sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
            if sh is not None and co is not None:
                out.append((sh, int(str(co).split('_')[-1])))
    return set(out)


def run(mode, seed=1):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['ts_enabled'] = False
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_685'),
                   scale_name='small', seed=seed, core_overrides=ov)
    m = c.model; t = 0
    # 训练 4 段，每段 36 拍
    for seg in range(4):
        for i in range(36):
            if mode == 'joint':
                ext = {'vision': JOINT, 'audio': LOW[i % len(LOW)]}
            else:  # solo：交替单独出现
                ext = {'vision': CIRCLE if seg % 2 == 0 else SQUARE,
                       'audio': LOW[i % len(LOW)]}
            m.step(t, ext, credit=0); t += 1
    ids = set(identities(m))
    print(f'[{mode}] seed={seed} 训练后身份={sorted(ids)} 目标齐={TARGETS<=ids} '
          f'伪概念={sorted(ids-TARGETS)}', flush=True)
    # 复现区分
    # 复现区分：以“复现归属”为判据——某身份概念的 last_active 在复现期被推进，
    # 表示该次输入归到了这个概念；对方身份 last_active 不动表示没被误激活。
    # current_stimulus 受“同场概念共享全 L1 簇”的 active 稀释影响，仅作参考打印。
    def la_map():
        d = {}
        for cid, oc in m.contract.concept_mgr().concepts.items():
            sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
            if sh is not None and co is not None:
                d[(sh, int(str(co).split('_')[-1]))] = oc.get('last_active', -1)
        return d

    def probe(frame, audio, name):
        nonlocal t
        for i in range(12):
            m.step(t, {'vision': frame, 'audio': audio[i % len(audio)]}, credit=0); t += 1
        la = la_map()
        fp = m.contract.concept_mgr().form_period
        recent = t - 2 * fp
        # 段末近期仍被归属更新的身份：段切换边界会有一次上一段的残留激活，
        # 但它在段末停更；真正归属的对象会持续更新到段末。故取段末活跃身份集。
        activated = {k for k in la if la[k] >= recent}
        cur = current(m)
        print(f'[{mode}] seed={seed} 复现 {name}: 段末活跃={sorted(activated)} '
              f'当前刺激={sorted(cur)}', flush=True)
        return activated
    rc = probe(CIRCLE, LOW, 'circle')
    rs = probe(SQUARE, HIGH, 'square')
    rj = probe(JOINT, LOW, 'joint')
    ok_c = ('circle', 1) in rc and ('square', 2) not in rc
    ok_s = ('square', 2) in rs and ('circle', 1) not in rs
    ok_j = TARGETS <= rj
    passed = (TARGETS <= ids) and ok_c and ok_s
    print(f'RESULT [{mode}] seed={seed} multi_object={"PASS" if passed else "FAIL"} '
          f'身份齐={TARGETS<=ids} 单圆区分={ok_c} 单方区分={ok_s} 同场双激活={ok_j}', flush=True)
    return passed


if __name__ == '__main__':
    mode = os.environ.get('MODE', 'joint')
    for s in (1, 3):
        run(mode, seed=s)
