# -*- coding: utf-8 -*-
"""probe_715_long_credit.py —— 长程信用分配（tag & capture）验证

A 段：机制决定性
  在 t=0 把"关键连接"反复命中 5 次（快迹越阈 → 打标、慢迹充电），
  把"无关连接"只擦 1 次（迹 0.2，不打标）。之后静默 60 拍，t=60 给 +1 信用。
  - 长程版：关键连接应明显涨（慢迹仍在），无关连接不动（不扩散）
  - 短窗版（long_credit=0）：60 拍 > credit_window=20，关键连接应几乎不涨

B 段：不同延迟长度扫描
  延迟 10 / 30 / 60 / 120 / 240 拍，看长程版增益随延迟的衰减曲线，
  并与短窗基线同图对照。

C 段：负信用也要能长程归因
  失败信号（credit=-1）在 60 拍后到达，关键连接应被压低，无关连接不动。
"""
import math
import os
import sys

sys.path.insert(0, r'..')
from tenn_complete_model.plasticity import FullPlasticity  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
os.makedirs(OUT, exist_ok=True)


def make(long_credit=1):
    return FullPlasticity({'fp_long_credit': long_credit})


def run(delay=60, credit=1.0, hits=5, long_credit=1):
    fp = make(long_credit)
    store = fp.output_links
    key_hot = ('act', 'up')      # 关键连接：反复命中
    key_cold = ('act', 'down')   # 无关连接：只擦一次

    fp.step_clock(0)
    for i in range(hits):
        fp.note_active(store, key_hot)
        fp.step_clock(i + 1)
        fp.eligibility_step()
    fp.note_active(store, key_cold)
    fp.eligibility_step()

    w_hot0 = store[key_hot]['w']
    w_cold0 = store[key_cold]['w']
    # 静默到 t = delay
    start = fp.t
    for t in range(start, delay):
        fp.step_clock(t + 1)
        fp.eligibility_step()
    tag_hot = fp.tagged.get(('output_links', key_hot))
    cred_count = fp.delayed_credit(credit, gate_gain=1.0)
    dw_hot = store[key_hot]['w'] - w_hot0
    dw_cold = store[key_cold]['w'] - w_cold0
    return {'delay': delay, 'credit': credit, 'long': long_credit,
            'dw_hot': round(dw_hot, 4), 'dw_cold': round(dw_cold, 4),
            'slow_hot': round(tag_hot['slow'], 3) if tag_hot else 0.0,
            'tagged_n': len(fp.tagged), 'credit_touched': cred_count,
            'w_hot': round(store[key_hot]['w'], 3)}


if __name__ == '__main__':
    print('==== A 段：60 拍延迟，关键 vs 无关 ====')
    a1 = run(delay=60, credit=1.0, long_credit=1)
    a0 = run(delay=60, credit=1.0, long_credit=0)
    print('  长程版 : dw_hot=%+.4f  dw_cold=%+.4f  slow_hot=%.3f  被打标连接数=%d'
          % (a1['dw_hot'], a1['dw_cold'], a1['slow_hot'], a1['tagged_n']))
    print('  短窗版 : dw_hot=%+.4f  dw_cold=%+.4f  被打标连接数=%d'
          % (a0['dw_hot'], a0['dw_cold'], a0['tagged_n']))
    ok_a = (a1['dw_hot'] > 0.2 and abs(a1['dw_cold']) < 1e-6
            and abs(a0['dw_hot']) < 1e-3)
    print('  判据：长程能归因 + 不扩散 + 短窗在 60 拍归不了因 →', 'PASS' if ok_a else 'FAIL')

    print('\n==== B 段：延迟扫描 ====')
    print('  延迟(拍)   长程 dw_hot   短窗 dw_hot   slow_hot')
    rows = []
    for d in (10, 30, 60, 120, 240):
        r1 = run(delay=d, credit=1.0, long_credit=1)
        r0 = run(delay=d, credit=1.0, long_credit=0)
        rows.append((d, r1['dw_hot'], r0['dw_hot'], r1['slow_hot']))
        print('  %8d   %+10.4f   %+10.4f   %.3f' % (d, r1['dw_hot'], r0['dw_hot'], r1['slow_hot']))
    # 10 拍那一行属于近因路径（长程与短窗应一致，都只有 0.012 量级），不作长程判据
    ok_b = all(r[1] > 0.15 for r in rows[1:]) and all(r[2] < 0.02 for r in rows[2:])
    print('  判据：120/240 拍长程仍能归因、短窗在 30 拍后基本失效 →', 'PASS' if ok_b else 'FAIL')

    print('\n==== C 段：负信用长程归因 ====')
    c1 = run(delay=60, credit=-1.0, long_credit=1)
    print('  dw_hot=%+.4f  dw_cold=%+.4f  （应为负、且无关不动）'
          % (c1['dw_hot'], c1['dw_cold']))
    ok_c = c1['dw_hot'] < -0.15 and abs(c1['dw_cold']) < 1e-6
    print('  判据 →', 'PASS' if ok_c else 'FAIL')

    print('\n总判:', 'PASS' if (ok_a and ok_b and ok_c) else 'FAIL')
