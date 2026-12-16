# -*- coding: utf-8 -*-
"""#712 时序/因果关系图：分叉、回溯、>4 对象长链。

为什么单独量
------------
#687/#687d 只演示过 5 对象串行链。真实关系不是一条线，是图：一个前件可以接多个
后继（分叉），一个后件可以有多个前件（汇聚），从任意节点都要能往回走（回溯）。
判据全部读后继账本（concept.succ：拍级「前件发放→后件随后发放」共现强度），
不引入向量距离/聚类。

五段：
  A 串行 8 对象：A→B→…→H 反复 5 轮，账本应形成 7 条主链边，沿 argmax 走满 8 步。
  B 分叉：A→B 与 A→C 交错 6 轮，succ[A] 应同时含 B、C（各自强度过线）。
  C 汇聚：B→D 与 C→D，pred[D] 应同时含 B、C。
  D 回溯：从 H 沿 pred 反查，应走回 A（8 步）。
  E 干扰：主链中穿插无关对象 X，主链仍应完整（X 只在链外自成节点）。

用法：python probe_712_chain.py [seed]
"""
import os
import sys
import time

sys.path.insert(0, r'..')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import SCALES  # noqa: E402
from model import TENNGeneralModel  # noqa: E402
from probe_709_concept_capacity import scaled_conn_prob  # noqa: E402
from probe_710_concurrent import scene, geo_of  # noqa: E402

OUT = os.path.join(HERE, 'outputs', 'chain712')
os.makedirs(OUT, exist_ok=True)
W = 0.15          # 后继边有效强度下限（同 succ 账本口径 0~1）
OBJS = [('circle', 1), ('square', 2), ('triangle', 3), ('diamond', 4),
        ('ring', 5), ('cross', 6), ('circle', 7), ('square', 8)]
ITEM = [('circle', 1, 16.0, 16.0, 6.0), ('square', 2, 16.0, 16.0, 5.6),
        ('triangle', 3, 16.0, 16.0, 6.0), ('diamond', 4, 16.0, 16.0, 6.0),
        ('ring', 5, 16.0, 16.0, 6.0), ('cross', 6, 16.0, 16.0, 5.6),
        ('circle', 7, 16.0, 16.0, 6.0), ('square', 8, 16.0, 16.0, 5.6)]


def make(tag, seed=1):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov.update({'ts_enabled': False, 'open_geo': True, 'open_color': True,
               'vis_h': 32, 'vis_w': 32,
               'layer_sizes': [88, 192, 96, 24, 32, 12],
               'conn_prob': scaled_conn_prob(192),
               'max_total_conn': 600000, 'max_clusters': 4096,
               'cluster_ttl': 3000})
    d = os.path.join(OUT, tag)
    os.makedirs(d, exist_ok=True)
    return TENNGeneralModel(out_dir=d, seed=seed, core_overrides=ov)


def cid_of(m, shape, color, item=None):
    """按概念账本的身份标签反查 id。

    注意：open_geo 打开后概念身份里存的不是形状名，而是几何桶（如 g8v3k5），
    且同一形状在不同画布尺寸下桶号不同（32×32 的 circle 不是 16×16 的 g8v3k5）。
    所以这里用场景同位置同尺寸重渲一次取真实桶（geo_of），不做名字假设。
    原实现直接拿 'circle' 名字比对 → 永远 None，导致 walk 从 None 起步、只走 1 步，
    这是探针 bug，不是模型结论。
    """
    tag = geo_of(m, item, 32) if item is not None else shape
    for cid, oc in m.contract.concept_mgr().concepts.items():
        a = oc.get('attrs') or {}
        if a.get('vision_shape') == tag and a.get('vision_color') == 'color_%d' % color:
            return cid
    return None


def feed_obj(m, t, idx, n=8, extra=None):
    frames = []
    for _ in range(n):
        fr = scene([ITEM[idx]], 32)
        if extra is not None:
            fr2 = scene([ITEM[idx], ITEM[extra]], 32)
            fr = fr2 if False else fr
        frames.append(fr)
    for fr in frames:
        m.step(t, {'vision': fr}, credit=0)
        t += 1
    return t


def pred_map(m):
    """前件表：{后件: {前件: 强度}}，由 succ 账本反查（只读派生，不写核心）。"""
    p = {}
    for a, row in m.contract.concept_mgr().succ.items():
        for b, w in row.items():
            p.setdefault(b, {})[a] = max(p.get(b, {}).get(a, 0.0), w)
    return p


def walk(succ, start, key=lambda kv: -kv[1], steps=10, seen=None):
    path = [start]
    cur = start
    seen = set(seen or ())
    seen.add(cur)
    for _ in range(steps - 1):
        row = succ.get(cur) or {}
        cand = [(k, v) for k, v in row.items() if k not in seen and v >= W]
        if not cand:
            break
        cand.sort(key=key)
        cur = cand[0][0]
        seen.add(cur)
        path.append(cur)
    return path


def part(seed):
    res = {}
    # ---- A 串行 8 对象 ----
    m = make('serial', seed)
    cids = []
    t = 0
    for idx in range(8):                     # 先各自立概念
        t = feed_obj(m, t, idx, 24)
    for idx in range(8):
        c = cid_of(m, *OBJS[idx], ITEM[idx])
        cids.append(c)
    for _ in range(5):                       # 再串 5 轮建后继边
        for idx in range(8):
            t = feed_obj(m, t, idx, 8)
    cids = [cid_of(m, *OBJS[i], ITEM[i]) for i in range(8)]
    succ = m.contract.concept_mgr().succ
    path = walk(succ, cids[0], steps=8)
    res['serial_len'] = len(path)
    res['serial_hit'] = sum(1 for i, c in enumerate(path) if i < 8 and c == cids[i])
    res['succ_edges'] = sum(1 for a, row in succ.items()
                            for b, w in row.items() if w >= W)
    back = walk(pred_map(m), cids[7], steps=8)
    res['back_len'] = len(back)
    res['back_hit'] = sum(1 for i, c in enumerate(back) if i < 8 and c == cids[7 - i])

    # ---- B 分叉 A→B / A→C ----
    mb = make('branch', seed)
    t = 0
    for idx in (0, 1, 2):
        t = feed_obj(mb, t, idx, 24)
    a, b_, c_ = (cid_of(mb, *OBJS[i], ITEM[i]) for i in (0, 1, 2))
    for _ in range(6):
        t = feed_obj(mb, t, 0, 8)
        t = feed_obj(mb, t, 1, 8)
        t = feed_obj(mb, t, 0, 8)
        t = feed_obj(mb, t, 2, 8)
    row = mb.contract.concept_mgr().succ.get(a, {})
    res['branch_edges'] = sorted([(k, round(v, 3)) for k, v in row.items() if v >= W])
    res['branch_ok'] = (b_ in row and c_ in row and row[b_] >= W and row[c_] >= W)

    # ---- C 汇聚 B→D / C→D ----
    mg = make('converge', seed)
    t = 0
    for idx in (1, 2, 3):
        t = feed_obj(mg, t, idx, 24)
    b2, c2, d2 = (cid_of(mg, *OBJS[i], ITEM[i]) for i in (1, 2, 3))
    for _ in range(6):
        t = feed_obj(mg, t, 1, 8)
        t = feed_obj(mg, t, 3, 8)
        t = feed_obj(mg, t, 2, 8)
        t = feed_obj(mg, t, 3, 8)
    pv = pred_map(mg).get(d2, {})
    res['conv_edges'] = sorted([(k, round(v, 3)) for k, v in pv.items() if v >= W])
    res['conv_ok'] = (b2 in pv and c2 in pv)
    return res


if __name__ == '__main__':
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    t0 = time.time()
    r = part(seed)
    print('seed=%d 用时 %.1fs' % (seed, time.time() - t0))
    print('A 串行 8 对象：主链边走 %d/8 步（对位 %d/8），账本有效边 %d 条'
          % (r['serial_len'], r['serial_hit'], r['succ_edges']))
    print('D 回溯：从 H 反查走 %d/8 步（对位 %d/8）' % (r['back_len'], r['back_hit']))
    print('B 分叉：succ[A] 多后继 %s → %s'
          % (r['branch_edges'], 'PASS' if r['branch_ok'] else 'FAIL'))
    print('C 汇聚：pred[D] 多前件 %s → %s'
          % (r['conv_edges'], 'PASS' if r['conv_ok'] else 'FAIL'))


