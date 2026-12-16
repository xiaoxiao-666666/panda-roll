# -*- coding: utf-8 -*-
"""#709 概念容量曲线作图：横轴 L1 宽度，纵轴可稳定立住且不串的概念数/率。"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'outputs', 'cap709')
os.makedirs(OUT, exist_ok=True)

# 实测数据（唯一变量=L1 宽度；统一扇入配方；颜色码本 S(2,4,16)；seed=1）
# (l1, 立住概念数, 复现不新增%, 串扰%, 净单拍ms, 突触, 簇/概念)
D48 = [
    (96, 43, 90, 2, 9.3, 8417, 0.6),
    (512, 48, 100, 0, 23.9, 27563, 3.2),
    (1024, 46, 96, 0, 51.9, 52418, 4.9),
    (2048, 47, 98, 2, 99.6, 100191, 6.5),
    (4096, 47, 98, 2, 208.0, 187588, 7.0),
    (8192, 47, 98, 2, 571.4, 374132, 8.0),
]
D96 = [(96, 86, 89, 5, 61.3, 6466, 0.3)]
D128 = [
    (96, 109, 84, 3, 0, 0, 0.3),
    (512, 125, 97, 1, 0, 0, 1.7),
    (2048, 127, 98, 1, 0, 0, 4.4),
]

fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

ax = axes[0]
for data, lab, mk in ((D48, '需求 48', 'o'), (D96, '需求 96', 's'), (D128, '需求 128', '^')):
    xs = [d[0] for d in data]
    ys = [d[2] for d in data]
    ax.plot(xs, ys, marker=mk, lw=2, label=lab)
ax.set_xscale('log', base=2)
ax.set_xlabel('L1 宽度')
ax.set_ylabel('复现不新增率 %（= 稳定立住且不串）')
ax.set_title('容量曲线：加宽到哪儿就不涨了')
ax.set_ylim(80, 103)
ax.grid(alpha=.3, ls=':')
ax.axhline(96, color='gray', ls='--', lw=1)
ax.legend()

ax = axes[1]
ax.plot([d[0] for d in D48], [d[1] for d in D48], marker='o', lw=2, label='已立概念数（需求 48）')
ax.plot([d[0] for d in D128], [d[1] for d in D128], marker='^', lw=2, label='已立概念数（需求 128）')
ax.set_xscale('log', base=2)
ax.set_xlabel('L1 宽度')
ax.set_ylabel('概念数')
ax.set_title('概念账本：立住的数量')
ax.grid(alpha=.3, ls=':')
ax.legend()

ax = axes[2]
xs = [d[0] for d in D48]
ax.plot(xs, [d[4] for d in D48], marker='o', color='crimson', lw=2)
ax.set_xscale('log', base=2)
ax.set_yscale('log')
ax.set_xlabel('L1 宽度')
ax.set_ylabel('单拍耗时 ms（对数）', color='crimson')
ax.tick_params(axis='y', labelcolor='crimson')
ax.grid(alpha=.3, ls=':')
ax2 = ax.twinx()
ax2.plot(xs, [d[6] for d in D48], marker='s', color='steelblue', lw=2)
ax2.set_ylabel('簇/概念', color='steelblue')
ax2.tick_params(axis='y', labelcolor='steelblue')
ax.set_title('加宽的代价：延迟与簇支撑（需求 48）')

fig.suptitle('#709 概念容量曲线 · 唯一变量=L1 宽度（统一扇入配方）', fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.94))
p = os.path.join(OUT, 'capacity_curve_709.png')
fig.savefig(p, dpi=150)
print(p)
