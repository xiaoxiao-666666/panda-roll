# -*- coding: utf-8 -*-
"""#732：CPU/GPU 使用同一显式随机张量序列，验证完整随机事件链。"""
import json
import os
import torch
from native_event_core import NativeEventCore

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')


def run(n=64, ticks=100, drive=0.02):
    kw = dict(n=n, fanout=4, dtype=torch.float64, seed=732, block=16,
              plasticity=True, max_delay=2, random_mode='shared_cpu')
    cpu = NativeEventCore(device='cpu', **kw)
    gpu = NativeEventCore(device='cuda', **kw)
    assert torch.equal(cpu.post, gpu.post.cpu())
    assert torch.equal(cpu.w, gpu.w.cpu())
    bad = {'spike': 0, 'state': 0, 'released_count': 0, 'stdp_count': 0,
           'pending_exc_bit': 0, 'pending_inh_bit': 0}
    err = {k: 0.0 for k in ('v_exc', 'v_quiet', 'g_inh', 'trace_n', 'trace_s', 'w', 'theta',
                             'pending_exc', 'pending_inh')}
    rows = []
    for t in range(ticks):
        a = cpu.step(drive_rate=drive)
        b = gpu.step(drive_rate=drive)
        ca = {k: getattr(cpu, k) for k in err if not k.startswith('pending')}
        cb = {k: getattr(gpu, k).cpu() for k in ca}
        ca['pending_exc'], cb['pending_exc'] = cpu.pending_exc, gpu.pending_exc.cpu()
        ca['pending_inh'], cb['pending_inh'] = cpu.pending_inh, gpu.pending_inh.cpu()
        for k in err:
            err[k] = max(err[k], float((ca[k] - cb[k]).abs().max()))
        bad['spike'] += int((cpu.history[t % 100] != gpu.history[t % 100].cpu()).sum())
        bad['state'] += int((cpu.state != gpu.state.cpu()).sum())
        bad['released_count'] += int(a['released'] != b['released'])
        bad['stdp_count'] += int(a['stdp_changed'] != b['stdp_changed'])
        bad['pending_exc_bit'] += int(not torch.equal(cpu.pending_exc, gpu.pending_exc.cpu()))
        bad['pending_inh_bit'] += int(not torch.equal(cpu.pending_inh, gpu.pending_inh.cpu()))
        rows.append({'tick': t, 'cpu': a, 'gpu': b})
    # 在 shared_cpu 模式下，两端收到同一随机数，事件位置和延迟缓冲也应一致；
    # 并行浮点归约允许微小误差，但不允许脉冲/状态/事件计数分歧。
    ok = all(v == 0 for k, v in bad.items() if not k.endswith('_bit')) and max(err.values()) < 1e-9
    result = {'round': '#732', 'n': n, 'ticks': ticks, 'drive_rate': drive,
              'random_mode': 'shared_cpu', 'mismatch': bad, 'max_abs_error': err,
              'cpu_fired': cpu.total_fired, 'gpu_fired': gpu.total_fired,
              'cpu_released': cpu.total_released, 'gpu_released': gpu.total_released,
              'pass_full_chain': ok,
              'scope': 'CPU/GPU 同一 NativeEventCore 全事件链；含驱动、LIF、延迟释放、迹、STDP、阈值稳态。不是旧 Python 对象后端的逐位声明。'}
    path = os.path.join(OUT, 'native_732_full_chain_equiv.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if not ok:
        with open(os.path.join(OUT, 'native_732_full_chain_rows.json'), 'w', encoding='utf-8') as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
        raise AssertionError(result)
    return result


if __name__ == '__main__':
    run()
