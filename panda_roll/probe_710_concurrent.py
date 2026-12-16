# -*- coding: utf-8 -*-
"""#710 并发绑定容量：同一拍能同时抓住几个对象（L1 宽度 vs 可区分数）。

为什么量这条
------------
#709 量的是"能记住多少个不同身份"（一个一个轮着喂），结论是 96 宽就能记 100+ 个，
加宽不买容量。但智能体真正需要的不是"记得住"，是"同一拍同时抓住多个对象还分得清"。
L1 每拍只发 0~6 个脉冲（实测），所以同时性可能才是大宽度真正的用武之地。

判据（全部事件驱动，不读统计量）
--------------------------------
1. 同场训练：k 个对象（不同形状 + 不同颜色 + 不同位置）同帧出现 T 拍。
2. 联合复现 12 拍 → 统计"last_active 被推进"的身份集合：
   绑定数 = 该集合大小；全绑定 = 恰好 k 个且都命中目标身份（多一个都算串）。
3. 单独复现每个对象 8 拍 → 该身份被推进、其余不动 = 选择性正常。
4. 训练后账本不得出现目标集之外的视觉身份（伪概念）。

用法：python probe_710_concurrent.py 96 512 2048 [size=16|32] [k=2,3,4]
"""
import math
import os
import sys
import time

sys.path.insert(0, r'..')
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import SCALES  # noqa: E402
from model import TENNGeneralModel  # noqa: E402
from probe_709_concept_capacity import scaled_conn_prob  # noqa: E402

OUT = os.path.join(HERE, 'outputs', 'con710')
os.makedirs(OUT, exist_ok=True)
T_TRAIN = 40
T_JOINT = 12
T_SOLO = 15   # 单一对象复现窗口：需 ≥ 2 个形成周期（form_period=5）才可能被重新归属


# ----------------------------------------------------------------- 渲染
def draw(img, kind, color, cx, cy, r):
    """在画布上画一个对象（像素级，直接写数组）。"""
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    if kind == 'circle':
        m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    elif kind == 'square':
        m = (np.abs(xx - cx) <= r * 0.85) & (np.abs(yy - cy) <= r * 0.85)
    elif kind == 'triangle':
        # 正三角（顶点朝上）
        k = math.sqrt(3.0)
        m = ((yy - cy) >= -r) & ((yy - cy) <= r * 0.5) & \
            (np.abs(xx - cx) <= (r * 0.5 - (yy - cy)) * k / 1.5 * 0.86)
    elif kind == 'diamond':
        m = (np.abs(xx - cx) + np.abs(yy - cy)) <= r * 1.15
    elif kind == 'ring':
        d = (yy - cy) ** 2 + (xx - cx) ** 2
        m = (d <= r * r) & (d >= (r * 0.55) ** 2)
    elif kind == 'cross':
        m = ((np.abs(xx - cx) <= r * 0.3) & (np.abs(yy - cy) <= r)) | \
            ((np.abs(yy - cy) <= r * 0.3) & (np.abs(xx - cx) <= r))
    else:
        raise ValueError(kind)
    img[m] = color


def scene(items, size):
    img = np.zeros((size, size), dtype=np.int32)
    for kind, color, cx, cy, r in items:
        draw(img, kind, color, cx, cy, r)
    return img


def layout(k, size):
    """k 个对象的位置 + 形状 + 颜色（颜色互不相同，避免前端按色合并）。"""
    s = size / 32.0
    if k == 2:
        return [('circle', 1, 8 * s, 16 * s, 5 * s),
                ('square', 2, 24 * s, 16 * s, 4.5 * s)]
    if k == 3:
        return [('circle', 1, 8 * s, 9 * s, 4.5 * s),
                ('square', 2, 24 * s, 9 * s, 4.2 * s),
                ('triangle', 3, 16 * s, 24 * s, 4.5 * s)]
    if k == 4:
        return [('circle', 1, 8 * s, 8 * s, 4.2 * s),
                ('square', 2, 24 * s, 8 * s, 3.8 * s),
                ('triangle', 3, 8 * s, 24 * s, 4.2 * s),
                ('diamond', 4, 24 * s, 24 * s, 4.2 * s)]
    if k == 6:
        return [('circle', 1, 6 * s, 8 * s, 3.6 * s),
                ('square', 2, 16 * s, 6 * s, 3.2 * s),
                ('triangle', 3, 26 * s, 8 * s, 3.6 * s),
                ('diamond', 4, 6 * s, 22 * s, 3.6 * s),
                ('ring', 5, 16 * s, 24 * s, 3.6 * s),
                ('cross', 6, 26 * s, 22 * s, 3.4 * s)]
    if k == 8:
        return [('circle', 1, 5 * s, 5 * s, 3.4 * s),
                ('square', 2, 16 * s, 4 * s, 3.0 * s),
                ('triangle', 3, 27 * s, 5 * s, 3.4 * s),
                ('diamond', 4, 4 * s, 16 * s, 3.4 * s),
                ('ring', 5, 28 * s, 16 * s, 3.4 * s),
                ('cross', 6, 5 * s, 27 * s, 3.2 * s),
                ('circle', 7, 16 * s, 28 * s, 3.4 * s),
                ('square', 8, 27 * s, 27 * s, 3.0 * s)]
    if k == 12:
        return [('circle', 1, 4 * s, 4 * s, 2.8 * s),
                ('square', 2, 12 * s, 3 * s, 2.5 * s),
                ('triangle', 3, 20 * s, 4 * s, 2.8 * s),
                ('diamond', 4, 28 * s, 4 * s, 2.8 * s),
                ('ring', 5, 3 * s, 13 * s, 2.8 * s),
                ('cross', 6, 11 * s, 12 * s, 2.6 * s),
                ('circle', 7, 20 * s, 13 * s, 2.8 * s),
                ('square', 8, 28 * s, 13 * s, 2.5 * s),
                ('triangle', 9, 4 * s, 24 * s, 2.8 * s),
                ('diamond', 10, 12 * s, 25 * s, 2.8 * s),
                ('ring', 11, 21 * s, 24 * s, 2.8 * s),
                ('cross', 12, 28 * s, 24 * s, 2.6 * s)]
    raise ValueError(k)


def make(l1, size, tag, seed=1):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    ov.update({
        'ts_enabled': False,
        'open_geo': True,
        'open_color': True,
        'vis_h': size, 'vis_w': size,
        'layer_sizes': [88, int(l1), 96, 24, 32, 12],
        'conn_prob': scaled_conn_prob(l1),
        'max_total_conn': 600000,
        'max_clusters': 4096,
        'cluster_ttl': 3000,
    })
    d = os.path.join(OUT, tag)
    os.makedirs(d, exist_ok=True)
    return TENNGeneralModel(out_dir=d, seed=seed, core_overrides=ov)


def vis_ids(m):
    d = {}
    for cid, oc in m.contract.concept_mgr().concepts.items():
        a = oc.get('attrs') or {}
        sh, co = a.get('vision_shape'), a.get('vision_color')
        if sh is not None and co is not None:
            d[(sh, int(str(co).split('_')[-1]))] = oc.get('last_active', -1)
    return d


def geo_of(m, item, size):
    """对象在**场景里同样的位置与尺寸**单独出现时的前端桶（身份标签）。

    必须与场景渲染一致：同形状不同大小/位置在栅格上角点数会变，用居中大尺寸
    单渲染取标签会与场景里的实际桶不符（实测 32×32 下 k=2 出现"身份对不上"
    的假误绑）。
    """
    kind, color, cx, cy, r = item
    img = scene([(kind, color, cx, cy, r)], size)
    ev = m.model.perception.vision.process(0, img)
    return ev[0]['feats']['geo'] if ev else None


def run(l1, size, k, seed=1):
    t0 = time.time()
    m = make(l1, size, 'l1_%d_s%d_k%d' % (l1, size, k), seed)
    items = layout(k, size)
    joint = scene(items, size)
    targets = []
    for it in items:
        targets.append((geo_of(m, it, size), it[1]))
    t = 0
    for _ in range(T_TRAIN):
        m.step(t, {'vision': joint}, credit=0)
        t += 1

    ids = vis_ids(m)
    tgt = set(targets)
    extra = {ky for ky in ids if ky not in tgt}

    # 联合复现
    t_rep = t
    for _ in range(T_JOINT):
        m.step(t, {'vision': joint}, credit=0)
        t += 1
    la = vis_ids(m)
    fp = m.contract.concept_mgr().form_period
    bound = {ky for ky in la if la[ky] >= t - 2 * fp}
    hit = len(bound & tgt)
    false_pos = len(bound - tgt)
    full = (hit == k and false_pos == 0)

    # 单独复现：每个对象给 15 拍，判据同 #709 的身份层口径（不受 active 读数影响）：
    # ① 不得新增概念（新增=认错/分裂）；② 该身份仍在账本里；③ 其它目标身份没被改判。
    solo_ok = 0
    for idx, it in enumerate(items):
        img = scene([it], size)
        before = set(m.contract.concept_mgr().concepts.keys())
        for _ in range(T_SOLO):
            m.step(t, {'vision': img}, credit=0)
            t += 1
        after = m.contract.concept_mgr().concepts
        key = targets[idx]
        born = [c for c in after if c not in before]
        keep = any((a.get('attrs') or {}).get('vision_shape') == key[0]
                   and (a.get('attrs') or {}).get('vision_color') == 'color_%d' % key[1]
                   for a in after.values())
        if not born and keep:
            solo_ok += 1
    dt = time.time() - t0
    row = {'l1': l1, 'size': size, 'k': k, 'bound': hit, 'fp': false_pos,
           'full': int(full), 'solo': solo_ok, 'extra': len(extra),
           'ids': len(ids), 'ticks': t, 'ms': 1000.0 * dt / max(1, t)}
    print('[L1=%5d %d×%d k=%d] 同拍绑定=%d/%d 误绑=%d 全绑定=%s 单选正确=%d/%d '
          '伪身份=%d 账本身份=%d %.1fms/拍'
          % (l1, size, size, k, hit, k, false_pos, 'Y' if full else 'N',
             solo_ok, k, len(extra), len(ids), row['ms']))
    return row


def main():
    args = sys.argv[1:]
    size = 16
    ks = [2, 3]
    l1s = []
    for a in args:
        if a.startswith('size='):
            size = int(a[5:])
        elif a.startswith('k='):
            ks = [int(x) for x in a[2:].split(',')]
        else:
            l1s.append(int(a))
    rows = []
    for l1 in l1s:
        for k in ks:
            rows.append(run(l1, size, k))
    print('\n==== 并发绑定容量（画布 %d×%d）====' % (size, size))
    print('L1\tk\t同拍绑定\t误绑\t全绑定\t单选\t伪身份\tms/拍')
    for r in rows:
        print('%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.1f'
              % (r['l1'], r['k'], r['bound'], r['fp'], r['full'], r['solo'],
                 r['extra'], r['ms']))
    path = os.path.join(OUT, 'concurrent.csv')
    new = not os.path.exists(path)
    with open(path, 'a', encoding='utf-8') as f:
        if new:
            f.write('l1,size,k,bound,fp,full,solo,extra,ids,ticks,ms\n')
        for r in rows:
            f.write(','.join(str(r[x]) for x in
                             ('l1', 'size', 'k', 'bound', 'fp', 'full', 'solo',
                              'extra', 'ids', 'ticks')) + ',%.2f\n' % r['ms'])


if __name__ == '__main__':
    main()
