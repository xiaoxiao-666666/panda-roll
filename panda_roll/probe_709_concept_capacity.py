# -*- coding: utf-8 -*-
"""#709 概念容量曲线：横轴 L1 宽度，纵轴"能稳定立住且不串的概念数"。

为什么量这条曲线
----------------
用户问"它只有这么几个神经元，能有多大体量"。L1 是装配层（概念 = 一簇同步发放的
L1 神经元），宽度决定能放多少个互不干扰的装配。本探针固定每个神经元的扇入
（工作量不变），只放大 L1 宽度，看概念容量在哪儿饱和、饱和时串扰多少。

统一配方（各宽度点共用，唯一变量是 L1 宽度）
--------------------------------------------
1. `(0,1)=0.22`：每个 L1 从 L0 拿 88×0.22≈19 个输入，与宽度无关。
2. `(1,1)=k/L1`（k=10）：每个 L1 平均 10 条侧向（与 96 宽基线 96×0.10≈10 条同档），
   总侧向突触随宽度线性增长，不是平方。
3. `(1,2)/(2,1)/(1,3)/(1,4)/(1,5)` 概率按 `96/L1` 缩放：下游每个神经元拿到的扇入
   条数与基线一致（否则宽度一涨，L2 被几万条输入轰死，比的就不是容量了）。
4. `max_clusters=4096`、`max_total_conn=600000`（容量参数，不是规则）。

课程（与 probe_708 段 C 同口径，已验证可用）
--------------------------------------------
对象 = `(形状, 颜色, 词)` 三元组，颜色取 i+1 递增（颜色标签不占通道，可无限扩），
每对象连续喂 10 拍、每 3 拍带一次词。全部喂完后逐个复现 3 拍（只给形状+颜色），
看活跃最高的概念身份是否就是它；另查一次"只给词→说形状"。

指标：立住概念数 / 唯一身份数 / 重复身份 / 复现 top1 命中率 / 串扰率 / 活跃概念数。

用法：python probe_709_concept_capacity.py 96 512 2048 8192
"""
import os
import sys
import time

sys.path.insert(0, r'..')
import numpy as np  # noqa: E402
from train_curriculum import SCALES  # noqa: E402
from model import TENNGeneralModel  # noqa: E402
from probe_708_open_world import shape_frame  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs', 'cap709')
DEMAND = 60
T_TRAIN = 10
T_PROBE = 3
SHAPES = ['circle', 'square', 'triangle', 'star5', 'ring', 'cross', 'lshape', 'diamond']
LATERAL_K = 10.0
TXT_DIM = 256


def scaled_conn_prob(l1):
    k = LATERAL_K
    p = {(0, 1): 0.22,
         (1, 1): k / l1,
         (1, 2): 0.18 * 96.0 / l1,
         (2, 1): 0.12,
         (2, 2): 0.10,
         (1, 3): 0.16 * 96.0 / l1,
         (1, 4): 0.14 * 96.0 / l1,
         (1, 5): 0.10 * 96.0 / l1,
         (3, 5): 0.25,
         (4, 4): 0.10,
         (4, 2): 0.08}
    return {kk: max(0.0, v) for kk, v in p.items()}


def make(l1, tag, seed=1, wide=False, banks=None, wtxt=False):
    ov = dict(SCALES['small'].get('core_overrides') or {})
    if banks is None:
        banks = 2 if wide else 1
    # 宽文本布局：txt 44..75 / shape 76..83 / color 84..(84+16*banks)
    l0 = (84 + 16 * banks) if wtxt else (88 + 16 * (banks - 1))
    ov.update({
        'ts_enabled': False,
        'open_geo': True,
        'open_color': True,
        'txt_anchor_dim': TXT_DIM,
        'layer_sizes': [l0, int(l1), 96, 24, 32, 12],
        'conn_prob': scaled_conn_prob(l1),
        'max_total_conn': 600000,
        'max_clusters': 4096,
        'cluster_ttl': 3000,
    })
    if banks > 1:
        # 宽色域：颜色 17.. 走尾部追加的 16 槽组（COLOR2/3/4_BASE），旧 0..87
        # 通道编号不动。身份空间 = 8 形状 × (16×banks) 色。
        ov['wide_color'] = banks
    if wtxt:
        # 宽文本：把 txt 通道 20→32、词改两槽组合码（C(32,2)=496 码字）
        ov['wide_txt'] = True
    d = os.path.join(OUT, tag)
    os.makedirs(d, exist_ok=True)
    return TENNGeneralModel(out_dir=d, seed=seed, core_overrides=ov)


def geo_of(m, name, color=1):
    ev = m.model.perception.vision.process(0, shape_frame(name, color))
    return ev[0]['feats']['geo'] if ev else None


def identity_of(oc):
    a = oc.get('attrs') or {}
    return (a.get('vision_shape'), a.get('vision_color'))


def build_objects(m, n):
    """对象 = 8 形状 × 最多 16 色（宽色域下 32 色）= 128 / 256 个唯一视觉身份。

    颜色上限是硬约束：COLOR 槽默认只有 16 个（`COLOR_BASE=72, COLOR_N=16`），
    第 17 色起 L0 槽越界被丢，颜色只剩标签不再有脉冲驱动——那样"容量"就变成
    标签容量的测量，不是神经元容量的测量。wide_color 打开后尾部追加 16 槽
    （COLOR2_BASE=88, L0 88→104），上限抬到 32 色 = 256 身份。
    """
    g = {sh: geo_of(m, sh) for sh in SHAPES}
    objs = []
    for i in range(n):
        sh = SHAPES[i % len(SHAPES)]
        color = (i // len(SHAPES)) + 1
        objs.append({'shape': sh, 'geo': g[sh], 'color': color,
                     'word': 'w%03d' % i})
    return objs


def run_point(l1, demand=DEMAND, seed=1, wide=False, banks=None):
    t0 = time.time()
    m = make(l1, 'l1_%d_n%d%s' % (l1, demand, '_w' if wide else ''), seed, wide, banks)
    objs = build_objects(m, demand)
    init_s = time.time() - t0
    syn0 = m.model.core.synapse_count()
    n_neu = m.model.core.topo.total_neurons

    t = 0
    for i, ob in enumerate(objs):
        fr = shape_frame(ob['shape'], ob['color'])
        for k in range(T_TRAIN):
            ext = {'vision': fr}
            if k % 3 == 0:
                ext['text'] = ob['word']
            m.step(t, ext, credit=0)
            t += 1
    train_s = time.time() - t0 - init_s

    cs = m.contract.concepts()
    formed = sum(1 for oc in cs.values() if identity_of(oc)[0] is not None)
    idmap = {}
    for cid, oc in cs.items():
        idmap.setdefault(identity_of(oc), []).append(cid)
    uniq = len([k for k in idmap if k[0] is not None and k[1] is not None])
    dup = sum(max(0, len(v) - 1) for k, v in idmap.items()
              if k[0] is not None and k[1] is not None)
    n_clu = len(m.model.core.clusters())

    # 复现判据（身份层，不依赖 active）：复现 3 拍后
    # ① 不得新增概念（新增 = 认错/分裂，即"串"）；② 该身份仍在账本里且未被改判。
    hit = 0
    xtalk = 0
    for ob in objs:
        fr = shape_frame(ob['shape'], ob['color'])
        before = set(m.contract.concepts().keys())
        for _ in range(T_PROBE):
            m.step(t, {'vision': fr}, credit=0)
            t += 1
        after = m.contract.concepts()
        want = (ob['geo'], 'color_%d' % ob['color'])
        born = [c for c in after if c not in before]
        keep = any(identity_of(after[c]) == want for c in after)
        if not born and keep:
            hit += 1
        if born:
            xtalk += 1
    probe_s = time.time() - t0 - init_s - train_s

    w_hit = 0
    for ob in objs:
        v, cid, sc = m.xm.translate('text', ob['word'], 'shape')
        if v == ob['geo']:
            w_hit += 1

    row = {
        'l1': l1, 'neurons': n_neu, 'synapses0': syn0,
        'synapses': m.model.core.synapse_count(),
        'demand': len(objs), 'formed': formed, 'unique': uniq, 'dup': dup,
        'clusters': n_clu,
        'hit': hit, 'hit_rate': hit / float(len(objs)),
        'whit': w_hit, 'whit_rate': w_hit / float(len(objs)),
        'xtalk': xtalk, 'xtalk_rate': xtalk / float(len(objs)),
        'clu_per_cpt': n_clu / float(max(1, formed)),
        'init_s': init_s, 'train_s': train_s, 'probe_s': probe_s,
        'ms_per_tick': 1000.0 * (time.time() - t0) / max(1, t),
        'ticks': t,
    }
    print('[L1=%5d N=%3d] 神经元=%5d 突触=%6d->%6d | 概念=%3d 唯一=%3d 重复=%2d 簇=%4d '
          '(%.1f簇/概念) | 复现不新增=%3d(%.0f%%) 串=%2d(%.0f%%) 词=%3d(%.0f%%) | '
          'init %.1fs train %.1fs %.1fms/拍'
          % (l1, demand, n_neu, syn0, row['synapses'], formed, uniq, dup, n_clu,
             row['clu_per_cpt'], hit, row['hit_rate'] * 100, xtalk,
             row['xtalk_rate'] * 100, w_hit, row['whit_rate'] * 100, init_s,
             train_s, row['ms_per_tick']))
    return row


def main():
    args = sys.argv[1:]
    demand = DEMAND
    l1s = []
    wide = False
    banks = None
    seed = 1
    for a in args:
        if a.startswith('n='):
            demand = int(a[2:])
        elif a.startswith('seed='):
            seed = int(a[5:])
        elif a.startswith('b='):
            banks = int(a[2:])
        elif a == 'wide=1':
            wide = True
        else:
            l1s.append(int(a))
    if not l1s:
        l1s = [96]
    if banks is not None:
        wide = banks > 1
    rows = []
    for l1 in l1s:
        rows.append(run_point(l1, demand, seed, wide, banks))
    print('\n==== 容量曲线（需求 %d 个对象）====' % demand)
    print('L1\t概念\t唯一\t重复\t簇\t簇/概念\t复现不新增%\t串%\t词%\t突触\tms/拍')
    for r in rows:
        print('%d\t%d\t%d\t%d\t%d\t%.1f\t%.0f\t%.0f\t%.0f\t%d\t%.1f'
              % (r['l1'], r['formed'], r['unique'], r['dup'], r['clusters'],
                 r['clu_per_cpt'], r['hit_rate'] * 100, r['xtalk_rate'] * 100,
                 r['whit_rate'] * 100, r['synapses'], r['ms_per_tick']))
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, 'capacity.csv')
    new = not os.path.exists(path)
    with open(path, 'a', encoding='utf-8') as f:
        if new:
            f.write('l1,neurons,synapses,demand,formed,unique,dup,clusters,hit,'
                    'hit_rate,whit,whit_rate,xtalk,xtalk_rate,clu_per_cpt,init_s,'
                    'train_s,probe_s,ms_per_tick,ticks\n')
        for r in rows:
            f.write(','.join(str(r[k]) for k in
                             ('l1', 'neurons', 'synapses', 'demand', 'formed', 'unique',
                              'dup', 'clusters', 'hit', 'hit_rate', 'whit', 'whit_rate',
                              'xtalk', 'xtalk_rate', 'clu_per_cpt', 'init_s', 'train_s',
                              'probe_s', 'ms_per_tick', 'ticks')) + '\n')


if __name__ == '__main__':
    main()
