# -*- coding: utf-8 -*-
"""#729 静默后继成员直接读取真实 LIF 属性：逐拍与全课程等价。"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_728_unused_buffer as B

BASE = os.path.dirname(os.path.abspath(__file__))


def make(n, flag):
    m = B.make(n, True, 'silent_direct_new' if flag else 'silent_direct_old')
    m.silent_leak.direct_neuron_read = flag
    return m


def unit():
    a, b = make(24, False), make(24, True)
    ta, _, sa = B.train(a, 24, True)
    tb, _, sb = B.train(b, 24, True)
    if sa != sb:
        for i, (x, y) in enumerate(zip(sa, sb)):
            if x != y:
                raise AssertionError('逐拍分歧 tick=%d' % i)
        raise AssertionError('逐拍状态分歧')
    aa, bb = B.snapshot(a), B.snapshot(b)
    aa['latent'] = a.silent_leak.summary()
    bb['latent'] = b.silent_leak.summary()
    if aa != bb:
        raise AssertionError('末态分歧 %s' % [k for k in aa if aa[k] != bb[k]])
    print('[A] 24 身份 %d 拍：静默关联、逐拍神经元状态及末态全部记录/突触完全等价 PASS' % ta, flush=True)


def one(n, flag):
    m = make(n, flag)
    t, secs, _ = B.train(m, n)
    r = B.snapshot(m)
    r['latent'] = m.silent_leak.summary()
    r.update(secs=secs, ms=1000 * secs / max(1, t), ticks=t)
    return r


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'unit'
    if mode == 'unit':
        unit()
    else:
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 128
        r = one(n, mode == 'new')
        with open(os.path.join(BASE, 'outputs', 'silent_direct_%s_%d.pkl' % (mode, n)), 'wb') as f:
            pickle.dump(r, f)
        print({k: r[k] for k in ('secs', 'ms', 'ticks', 'clusters')},
              'concepts', len(r['concepts']), 'synapses', len(r['synapses']),
              'latent', r['latent']['n_latent'], flush=True)
