# -*- coding: utf-8 -*-
"""probe_697_resource_baseline.py —— 规模/耗时/内存工程化基线（只读测量，不改状态）。

三规模 small/large/xlarge 跑同一条「十二组合学习(432拍) → 500拍静默 → 逐组复现」，
逐阶段记录 wall time、进程工作集内存、突触数、概念数、L1 活性与身份保持，
给出每拍均时与资源增长基线。内存用 Windows psapi（免第三方依赖）。
"""
import os, sys, time, ctypes
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_curriculum import Curriculum, LOW, HIGH, WEAK, _make_frame, SCALES

SHAPES = ['circle', 'square', 'triangle']
AUDIOS = [LOW, HIGH, WEAK]
PAIRS = [('circle', 1), ('square', 2), ('triangle', 3), ('circle', 2),
         ('square', 1), ('circle', 4), ('triangle', 2), ('square', 4),
         ('triangle', 1), ('circle', 3), ('square', 3), ('triangle', 4)]
FRAMES = {(sh, co): _make_frame([(sh, co, 4 + (i % 3) * 4, 8, 4 if sh == 'circle' else 3)])
          for i, (sh, co) in enumerate(PAIRS)}


def _rss_mb():
    """当前进程工作集（MB），Windows psapi；失败返回 -1。"""
    try:
        class _PMC(ctypes.Structure):
            _fields_ = [('cb', ctypes.c_ulong)] + [('x', ctypes.c_ulong)] * 8
        counters = _PMC()
        counters.cb = ctypes.sizeof(_PMC)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(counters), counters.cb):
            return counters.x[1] / (1024.0 * 1024.0)  # PeakWorkingSetSize 之后第2项
    except Exception:
        pass
    return -1.0


def _rss_working_mb():
    try:
        class _PMC(ctypes.Structure):
            _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        c = _PMC(); c.cb = ctypes.sizeof(_PMC)
        h = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
            return c.WorkingSetSize / (1024.0 * 1024.0)
    except Exception:
        pass
    return -1.0


def identities(m):
    vals = []
    for oc in m.contract.concepts().values():
        sh = oc['attrs'].get('vision_shape'); co = oc['attrs'].get('vision_color')
        if sh is not None and co is not None:
            vals.append((sh, int(str(co).split('_')[-1])))
    return vals


def run_scale(scale, seed=1, sil=500):
    ov = dict(SCALES[scale].get('core_overrides') or {})
    ov['ts_enabled'] = False
    c = Curriculum(out_dir=os.path.join(HERE, 'outputs', 'probe_697'), scale_name=scale,
                   seed=seed, core_overrides=ov)
    m = c.model; core = m.contract.core(); t = 0
    rss0 = _rss_working_mb()
    t0 = time.perf_counter()
    for pair in PAIRS:
        audio = AUDIOS[SHAPES.index(pair[0])]
        for i in range(36):
            m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
            t += 1
    t_learn = time.perf_counter() - t0
    ids0 = set(identities(m))
    syn0 = core.topo.total_connections()
    rss1 = _rss_working_mb()

    t1 = time.perf_counter()
    for _ in range(sil):
        m.step(t, {}, credit=0); t += 1
    t_sil = time.perf_counter() - t1
    syn1 = core.topo.total_connections()

    t2 = time.perf_counter()
    bad = []
    for pair in PAIRS:
        audio = AUDIOS[SHAPES.index(pair[0])]
        for i in range(12):
            m.step(t, {'vision': FRAMES[pair], 'audio': audio[i % len(audio)]}, credit=0)
            t += 1
        ids = identities(m)
        lost = set(PAIRS) - set(ids); dup = len(ids) - len(set(ids))
        if lost or dup:
            bad.append((pair, sorted(lost), dup))
    t_repro = time.perf_counter() - t2
    rss2 = _rss_working_mb()
    n_concept = len(m.contract.concepts())
    n_neurons = len(core.topo.neuron_layer_of)
    print(f'RESOURCE scale={scale} seed={seed} 神经元={n_neurons} 学习末身份={len(ids0)} '
          f'复现异常段={len(bad)} 概念={n_concept} 突触 学习末={syn0} 静默后={syn1}', flush=True)
    print(f'  耗时(s) 学习432拍={t_learn:.2f}({t_learn/432*1000:.1f}ms/拍) '
          f'静默{sil}拍={t_sil:.2f}({t_sil/sil*1000:.1f}ms/拍) '
          f'复现144拍={t_repro:.2f}({t_repro/144*1000:.1f}ms/拍)', flush=True)
    print(f'  内存(MB) 初始={rss0:.0f} 学习末={rss1:.0f} 复现末={rss2:.0f} '
          f'净增={rss2-rss0:.0f}', flush=True)
    return {'scale': scale, 'bad': len(bad), 'ids': len(ids0),
            'learn_ms': t_learn / 432 * 1000, 'sil_ms': t_sil / sil * 1000,
            'repro_ms': t_repro / 144 * 1000, 'rss_gain': rss2 - rss0}


if __name__ == '__main__':
    scales = sys.argv[1].split(',') if len(sys.argv) > 1 else ['small', 'large', 'xlarge']
    sil = int(os.environ.get('SIL', '500'))
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    for sc in scales:
        run_scale(sc, seed=seed, sil=sil)
