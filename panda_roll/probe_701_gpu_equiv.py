# -*- coding: utf-8 -*-
"""probe_701：向量化 LIF 后端 vs 原 LIFNeuron 逐拍等价性 + 速度（单实例/批量）。"""
import os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tenn_core_v2.neuron import LIFNeuron, STATE_QUIET, STATE_EXCITED, STATE_INHIBITED
from gpu_lif import GpuLIFLayer
import torch

def make_neurons(n, rng):
    ns = []
    for i in range(n):
        x = LIFNeuron(i, 1, 'E', {})
        # 随机化初始状态（覆盖三态/不应期/电导）
        x.v_exc = float(rng.uniform(-75, -45))
        x.v_quiet = float(rng.uniform(-72, -66))
        x.g_inh = float(rng.uniform(0, 3))
        x.trace = float(rng.uniform(0, 1))
        x.theta = float(rng.uniform(-56, -50))
        x.refrac = int(rng.integers(0, 3))
        x.state = int(rng.integers(0, 3))
        x.last_spike_step = int(rng.integers(-20, 0))
        ns.append(x)
    return ns

def clone_into(dst, src):
    dst.v_exc, dst.v_quiet, dst.g_inh = src.v_exc, src.v_quiet, src.g_inh
    dst.trace, dst.theta = src.trace, src.theta
    dst.refrac, dst.state = src.refrac, src.state
    dst.last_spike_step = src.last_spike_step
    dst.v_at_spike = src.v_at_spike

def equivalence(device, n=64, T=400, seed=0):
    rng = np.random.default_rng(seed)
    base = make_neurons(n, rng)
    cpu_ns = make_neurons(n, np.random.default_rng(0))  # 占位
    for d, s in zip(cpu_ns, base):
        clone_into(d, s)
    gpu = GpuLIFLayer(base, device=device)
    max_ve = max_tr = 0.0
    spike_mismatch = state_mismatch = 0
    for t in range(T):
        exc = rng.uniform(0, 6, size=n) * (rng.random(n) < 0.4)
        inh = rng.uniform(0, 1.5, size=n) * (rng.random(n) < 0.3)
        gt = torch.tensor(exc, dtype=torch.float64, device=device)
        gi = torch.tensor(inh, dtype=torch.float64, device=device)
        gpu.now = t
        gspk = gpu.step(gt, gi).cpu().numpy()
        for i, x in enumerate(cpu_ns):
            x.now = t
            s = x.step((float(exc[i]), float(inh[i])))
            x.update_trace(exc[i] > 0.0, s == 1)
            if s != int(gspk[i]):
                spike_mismatch += 1
            if x.state != int(gpu.state[i].item()):
                state_mismatch += 1
            max_ve = max(max_ve, abs(x.v_exc - float(gpu.v_exc[i].item())))
            max_tr = max(max_tr, abs(x.trace - float(gpu.trace[i].item())))
    print(f'[{device}] equiv: spike_mismatch={spike_mismatch} state_mismatch={state_mismatch} '
          f'max|dv|={max_ve:.3e} max|dtrace|={max_tr:.3e}')
    return spike_mismatch == 0 and state_mismatch == 0 and max_ve < 1e-9 and max_tr < 1e-9

def speed(device, n, B, T=200):
    rng = np.random.default_rng(1)
    base = make_neurons(n * B, rng)
    gpu = GpuLIFLayer(base, device=device)
    exc = torch.tensor(rng.uniform(0, 6, size=(T, n * B)), dtype=torch.float64, device=device)
    inh = torch.tensor(rng.uniform(0, 1.5, size=(T, n * B)), dtype=torch.float64, device=device)
    if device == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for t in range(T):
        gpu.now = t
        gpu.step(exc[t], inh[t])
    if device == 'cuda':
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f'[{device}] B={B} n={n} neurons={n*B} T={T}: {dt:.3f}s = {dt/T*1000:.2f}ms/step')
    return dt

def cpu_speed(n, B, T=200):
    rng = np.random.default_rng(1)
    base = make_neurons(n * B, rng)
    exc = rng.uniform(0, 6, size=(T, n * B))
    inh = rng.uniform(0, 1.5, size=(T, n * B))
    t0 = time.perf_counter()
    for t in range(T):
        for i, x in enumerate(base):
            x.now = t
            s = x.step((float(exc[t, i]), float(inh[t, i])))
            x.update_trace(exc[t, i] > 0.0, s == 1)
    dt = time.perf_counter() - t0
    print(f'[py-cpu] B={B} n={n} neurons={n*B} T={T}: {dt:.3f}s = {dt/T*1000:.2f}ms/step')
    return dt

if __name__ == '__main__':
    has_cuda = torch.cuda.is_available()
    print('torch', torch.__version__, 'cuda_available=', has_cuda)
    ok_cpu = equivalence('cpu')
    print('CPU-torch equiv:', 'PASS' if ok_cpu else 'FAIL')
    if has_cuda:
        ok_gpu = equivalence('cuda')
        print('CUDA-torch equiv:', 'PASS' if ok_gpu else 'FAIL')
    n = 300
    cpu_speed(n, 1)
    speed('cpu', n, 1)
    if has_cuda:
        speed('cuda', n, 1)
        for B in (8, 32, 128):
            cpu_speed(n, B, T=60)
            speed('cuda', n, B, T=60)
