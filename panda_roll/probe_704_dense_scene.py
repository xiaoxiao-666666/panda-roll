# -*- coding: utf-8 -*-
"""probe_704_dense_scene.py —— >4 对象密集同场：N 个不同色同形对象同帧能否身份独立。

N = 4 / 6 / 8，全部为圆（同形状），仅靠颜色区分（前端按颜色连通域分割）。
判据：① 训练后身份集合 == 期望 N 个；② 无伪概念；③ 单对象复现归属唯一命中、他者不动。
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, _make_frame, SCALES


def build(seed, tag):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov['ts_enabled'] = False
    return Curriculum(out_dir=os.path.join(HERE, 'outputs', f'probe_704_{tag}'),
                      scale_name='small', seed=seed, core_overrides=ov)


def layout(n):
    """n 个圆在 16x16 里均匀铺开且互不接触（避免连通域合并/贴边截断）。"""
    if n <= 4:
        xs, ys, rad = [4, 11], [4, 11], 2
    elif n <= 6:
        xs, ys, rad = [3, 8, 13], [5, 11], 2
    else:
        xs, ys, rad = [2, 7, 12], [2, 7, 12], 2
    objs = []
    for k in range(n):
        r, c = divmod(k, len(xs))
        objs.append(('circle', k + 1, xs[c], ys[r], rad))
    return objs


def id_map(cm):
    d = {}
    for cid, oc in cm.concepts.items():
        sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
        if sh is not None and co is not None:
            d[(sh, co)] = (cid, oc.get('last_active', -1))
    return d


def run(n, seed):
    c = build(seed, f'dense{n}'); m = c.model; cm = m.contract.concept_mgr(); t = 0
    frame = _make_frame(layout(n))
    for _ in range(4):
        for i in range(36):
            m.step(t, {'vision': frame, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1
    ids = id_map(cm)
    got = sorted([co for (sh, co) in ids])
    expect = sorted([f'color_{k+1}' for k in range(n)])
    formed = got == expect
    print(f'[N={n}] seed={seed} 身份数={len(ids)} 实得={got}', flush=True)
    # 单对象复现：逐个颜色单独给帧，看归属。
    # 复现帧带 1 像素注视微动（每拍 x 交错 ±1）：真实视觉总有微眼动，且固定帧
    # 连续注入同一 L0 通道会让 L1 亚群被稳态阈值压熄（实测 5 拍后 L1 发放 0），
    # 这时归属窗口内没有新证据可判，属测量装置问题而非归属缺陷。微动同时压测
    # “位置变化不影响身份归属”（身份由形状+颜色派生，位置不进判据）。
    sel_ok = True
    for k in range(n):
        lay = layout(n)[k]
        # 复现帧保持静止：持续性由感知层注视刷新（refresh_period=3 拍重发满强度
        # 事件）维持，模拟真实视觉的微眼动/视网膜刷新。抖动方案不可用——交替帧
        # 会让刷新计数分散到两个通道键上，两边都攒不满间隔，驱动反而更弱。
        one = _make_frame([('circle', lay[1], lay[2], lay[3], lay[4])])
        for i in range(14):
            m.step(t, {'vision': one, 'audio': LOW[i % len(LOW)]}, credit=0); t += 1
        recent = t - 2 * cm.form_period
        hit = [co for (sh, co), (cid, ts) in id_map(cm).items() if ts >= recent]
        good = hit == [f'color_{k+1}']
        sel_ok &= good
        if not good:
            print(f'    [N={n}] seed={seed} 复现 color_{k+1} 命中={hit} 误', flush=True)
    print(f'[N={n}] seed={seed} 单对象复现选择={"OK" if sel_ok else "误"} '
          f'身份齐={"OK" if formed else "误"} 伪概念={sorted(set(got)-set(expect))}', flush=True)
    return formed and sel_ok


if __name__ == '__main__':
    allok = True
    for s in (1, 3):
        for n in (4, 6, 8):
            allok &= run(n, s)
    print('RESULT', 'PASS' if allok else 'FAIL', flush=True)
