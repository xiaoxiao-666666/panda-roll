# -*- coding: utf-8 -*-
"""#731 原生结构可塑性：生长/修剪/欠应答稳态隔离正控与真实事件课程。"""
import json
import os
import torch
from native_event_core import NativeEventCore

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')


def core(n=256, f=8):
    return NativeEventCore(n=n, fanout=f, device='cuda', dtype=torch.float64,
                           seed=731, block=64, fused_plasticity=True,
                           structural=True, initial_occupancy=0.75, fused_structure=True)


def growth_control():
    c = core()
    pre = c.starts[1] + 1
    post = pre + 1
    c.t = 9
    c.history.zero_()
    c.history[:10, pre] = 1
    c.history[:10, post] = 1
    c.alive[pre] = False                 # 只清空被测前件的槽位，制造可生长空位
    c.grow_temp = 0.01
    spike = torch.zeros(c.n, dtype=torch.bool, device=c.device)
    spike[pre] = True
    n = c._grow(spike)
    hit = (c.alive[pre] & (c.post[pre] == post))
    ok = n == 1 and int(hit.sum()) == 1 and float(c.w[pre][hit].abs().min()) >= 0.05
    return {'grown': n, 'new_edge_alive': int(hit.sum()), 'pass': ok}


def prune_control():
    c = core()
    pre = c.starts[1] + 1
    c.t = 100
    c.last_active.fill_(c.t)
    c.alive[pre, 0] = True
    c.alive[pre, 1] = True
    c.w[pre, 0] = 0.01
    c.w[pre, 1] = 0.5
    c.last_active[pre, 0] = c.t - 61
    c.last_active[pre, 1] = c.t - 1000
    # 其他边不进入静默修剪集合，只观察弱边与强边。
    n = c._prune()
    ok = n >= 1 and not bool(c.alive[pre, 0]) and bool(c.alive[pre, 1])
    return {'pruned': n, 'weak_alive': bool(c.alive[pre, 0]),
            'strong_long_silent_alive': bool(c.alive[pre, 1]), 'pass': ok}


def scaling_control():
    c = core()
    pos = torch.nonzero(c.alive[:c.starts[1]], as_tuple=False)
    in_n = c._incoming_sum(c.alive.long())
    target_posts = c.post[:c.starts[1]][c.alive[:c.starts[1]]]
    chosen = int(in_n[target_posts].argmax())  # 多稳定入边，避免小预算组各自同幅恢复
    pre, slot = int(pos[chosen, 0]), int(pos[chosen, 1])
    post = int(c.post[pre, slot])
    pre2 = pre + 1 if pre + 1 < c.starts[1] else pre - 1
    slot2 = int((~c.alive[pre2]).to(torch.int8).argmax())
    c.post[pre2, slot2] = post
    c.alive[pre2, slot2] = True
    c.w[pre2, slot2] = 0.9
    c.w_birth[pre2, slot2] = 0.9
    c.t = 19
    c.history.zero_()
    c.history[:5, pre] = 1
    c.last_spike[pre] = c.t
    c.last_spike[pre2] = -10 ** 9
    before_a = float(c.w[pre, slot])
    before_d = float(c.w[pre2, slot2])
    c.w[pre, slot] *= 0.5
    c.w[pre2, slot2] *= 0.5
    wa = float(c.w[pre, slot]); wd = float(c.w[pre2, slot2])
    c.target_total = 0.0                # 隔离出生预算，不让小网固定3.0混淆对照
    n = c._homeostatic_scaling()
    ra = float(c.w[pre, slot]) / wa
    rd = float(c.w[pre2, slot2]) / wd
    ok = n > 0 and ra > 1.005 and ra > rd + 1e-4
    return {'scaled': n, 'active_gain': ra, 'dormant_gain': rd,
            'before_active_abs': abs(before_a), 'before_dormant_abs': abs(before_d), 'pass': ok}


def course(ticks=100):
    c = core(n=512, f=8)
    initial_in = c._incoming_sum(c.alive.long())
    group = torch.arange(c.starts[1], c.starts[1] + 20, device=c.device)
    external = torch.zeros(c.n, dtype=c.dtype, device=c.device)
    external[group] = 18.0
    rows = []
    for t in range(ticks):
        r = c.step(drive_rate=0.0, external_exc=external)
        rows.append(r)
        if not r['ok']:
            break
    final_in = c._incoming_sum(c.alive.long())
    required = initial_in.clamp(max=2)
    ok = (len(rows) == ticks and all(r['ok'] for r in rows) and c.total_grown > 0
          and bool((final_in >= required).all())
          and bool((c.alive.sum(dim=1)[c.layer != 5] >= 1).all())
          and bool(torch.isfinite(c.w).all() and torch.isfinite(c.trace_s).all()))
    return {'ticks': len(rows), 'grown': c.total_grown, 'pruned': c.total_pruned,
            'scaled': c.total_scaled, 'fired': c.total_fired, 'released': c.total_released,
            'alive_edges': int(c.alive.sum()), 'conn_epoch': c.conn_epoch,
            'min_degree_protected': bool((final_in >= required).all()),
            'finite': bool(torch.isfinite(c.w).all()), 'pass': ok}


if __name__ == '__main__':
    result = {'round': '#731', 'growth': growth_control(), 'prune': prune_control(),
              'scaling': scaling_control()}
    result['course'] = course()
    result['pass_all'] = all(result[k]['pass'] for k in ('growth', 'prune', 'scaling', 'course'))
    with open(os.path.join(OUT, 'native_731_structural.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if not result['pass_all']:
        raise AssertionError(result)
