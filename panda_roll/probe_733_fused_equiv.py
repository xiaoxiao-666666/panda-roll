# -*- coding: utf-8 -*-
"""#733 融合CUDA核与PyTorch原生路径逐拍对照。"""
import json
import os
import torch
from native_event_core import NativeEventCore

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')


def run(ticks=100):
    kw = dict(n=64, fanout=4, device='cuda', dtype=torch.float64, syn_dtype=torch.float32,
              seed=733, block=16, plasticity=True, random_mode='shared_cpu')
    ref = NativeEventCore(fused_plasticity=False, **kw)
    fus = NativeEventCore(fused_plasticity=True, **kw)
    bad = {'spike': 0, 'state': 0, 'released': 0, 'stdp': 0}
    err = {'w': 0.0, 'trace_s': 0.0, 'v_exc': 0.0}
    for t in range(ticks):
        a = ref.step(drive_rate=0.02)
        b = fus.step(drive_rate=0.02)
        bad['spike'] += int((ref.history[t % 100] != fus.history[t % 100]).sum())
        bad['state'] += int((ref.state != fus.state).sum())
        bad['released'] += int(a['released'] != b['released'])
        bad['stdp'] += int(a['stdp_changed'] != b['stdp_changed'])
        for k in err:
            err[k] = max(err[k], float((getattr(ref, k) - getattr(fus, k)).abs().max()))
    result = {'round': '#733', 'test': 'fused_vs_torch', 'ticks': ticks,
              'mismatch': bad, 'max_abs_error': err,
              'ref_fired': ref.total_fired, 'fused_fired': fus.total_fired,
              'ref_released': ref.total_released, 'fused_released': fus.total_released,
              'pass_functional': all(v == 0 for v in bad.values()) and max(err.values()) < 1e-6}
    with open(os.path.join(OUT, 'native_733_fused_equiv.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if not result['pass_functional']:
        raise AssertionError(result)


if __name__ == '__main__':
    run()
