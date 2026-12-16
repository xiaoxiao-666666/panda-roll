# -*- coding: utf-8 -*-
"""tenn_runtime.py —— TENN 端到端运行时（工程化接口层）

把“感知 → 脉冲核心 → 概念账本 → 记忆/推理 → 输出 → 信用回写”封成一个可嵌进
服务的对象，替代研究所用的散装 Curriculum/探针脚本。

约束（与主工程一致）：
- 不新增任何学习规则，只调度既有 `TENNGeneralModel.step`；核心仍是 LIF 脉冲主链。
- 输出层只读账本（概念/推理结论/闸门），不回灌权重；信用只经 `credit` 参数进入
  输出通路（环境层信号）。
- 延迟统计在运行时内做（perf_counter），不参与模型计算。

用法：
    rt = TENNRuntime(scale='small')
    rt.learn_episode([(frame, audio), ...], reps=2)
    r = rt.step(vision=frame, audio=wave)
    print(r['concept_winner'], r['latency_ms'])
"""
import os
import sys
import time
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
_ROOT = os.path.dirname(HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from train_curriculum import Curriculum, SCALES  # noqa: E402


class TENNRuntime:
    """单实例脉冲智能体运行时（线程不安全：一个实例一个执行线程）。"""

    def __init__(self, scale='small', seed=1, out_dir=None, core_overrides=None,
                 latency_window=256):
        ov = dict(SCALES[scale].get('core_overrides') or {})
        ov['ts_enabled'] = False
        if core_overrides:
            ov.update(core_overrides)
        self.out_dir = out_dir or os.path.join(HERE, 'outputs', 'runtime_%s_%d' % (scale, seed))
        os.makedirs(self.out_dir, exist_ok=True)
        self._cur = Curriculum(out_dir=self.out_dir, scale_name=scale, seed=seed,
                               core_overrides=ov)
        self.model = self._cur.model                 # 外层契约模型（step 入口）
        self.inner = self.model.contract.model       # 内层完整模型（感知/概念/推理）
        self.concept = self.model.contract.concept_mgr()
        self.scale = scale
        self.t = 0
        self._lat = deque(maxlen=latency_window)
        self._n_steps = 0

    # ------------------------------------------------------------------ #
    # 感知推进
    # ------------------------------------------------------------------ #
    def step(self, vision=None, audio=None, text=None, credit=0):
        """推进一拍。vision: 16x16 int 帧 | audio: 一帧波形 | text: 字符串。

        返回本拍观测：活跃概念、推理结论、闸门增益、延迟。**不抛异常**：任何
        模态输入格式错误都降级为“该模态本拍缺失”，并在 `degraded` 字段回报。
        """
        degraded = []
        inp = {}
        if vision is not None:
            v = np.asarray(vision)
            if v.shape != (16, 16):
                degraded.append('vision_shape')
            elif not np.isfinite(v).all():
                degraded.append('vision_nonfinite')
            else:
                inp['vision'] = v.astype(np.int32)
        if audio is not None:
            a = np.asarray(audio, dtype=np.float64).ravel()
            if a.size == 0:
                degraded.append('audio_empty')
            elif not np.isfinite(a).all():
                degraded.append('audio_nonfinite')
            else:
                inp['audio'] = a
        if text is not None:
            s = str(text).strip()
            if s:
                inp['text'] = s
        t0 = time.perf_counter()
        self.model.step(self.t, inp, credit=credit)
        dt = (time.perf_counter() - t0) * 1000.0
        self._lat.append(dt)
        self._n_steps += 1
        self.t += 1
        return {'t': self.t - 1, 'latency_ms': dt, 'degraded': degraded,
                'active': self.concept.active_concepts(),
                'conclusion': self.inner.reasoning.last_conclusion,
                'stats': self._quick_stats()}

    def learn_episode(self, pairs, reps=1, audio_cycle=None):
        """按“课程段”推进：pairs = [(vision_frame, audio_wave), ...] × reps。

        返回每段结束时的概念数（用于观察学习进度）。
        """
        hist = []
        for _ in range(max(1, int(reps))):
            for (frame, wave) in pairs:
                self.step(vision=frame, audio=wave)
                if self.t % 36 == 0:
                    hist.append((self.t, len(self.concept.concepts)))
        return hist

    # ------------------------------------------------------------------ #
    # 读出
    # ------------------------------------------------------------------ #
    def concepts(self):
        """概念账本快照：身份、属性、成员规模、活跃度、状态。"""
        cm = self.concept
        out = []
        for cid, oc in sorted(cm.concepts.items()):
            a = oc.get('attrs', {})
            out.append({'cid': cid,
                        'shape': a.get('vision_shape'),
                        'color': a.get('vision_color'),
                        'audio': a.get('audio'),
                        'timbre': a.get('timbre'),
                        'members': len(oc.get('cluster_ids') or ()),
                        'active': round(float(oc.get('active', 0.0)), 4),
                        'status': oc.get('status'),
                        'name': oc.get('name'),
                        'instances': sorted((oc.get('instances') or {}).keys())})
        return out

    def resolve(self, token):
        """开放域指代解析：'it'/'left'/'color_2'/显式名 → (cid, conf, reason)。"""
        return self.concept.resolve_reference(token)

    def chain(self, start_cid, target_cid=None, max_steps=6, rel='right_of'):
        """触发长程链式推理（结论回注逐步推进），返回推理轨迹 [winner, ...]。"""
        cr = self.inner.chain_reasoner
        cr.start(start_cid, target_cid=target_cid, max_steps=max_steps, rel=rel)
        trace = []
        for _ in range(max_steps * 8):
            self.step()
            c = self.inner.reasoning.last_conclusion
            trace.append(None if c is None else c.get('winner'))
            if not cr.active:
                break
        return trace

    def stats(self):
        """运行统计：每拍延迟分布、规模、资源占用。"""
        lat = list(self._lat)
        if lat:
            arr = np.asarray(lat)
            p50 = float(np.percentile(arr, 50))
            p95 = float(np.percentile(arr, 95))
            mx = float(arr.max())
            mean = float(arr.mean())
        else:
            p50 = p95 = mx = mean = 0.0
        core = self.model.contract.core()
        return {'scale': self.scale, 'steps': self._n_steps,
                'latency_ms': {'mean': round(mean, 2), 'p50': round(p50, 2),
                               'p95': round(p95, 2), 'max': round(mx, 2)},
                'neurons': len(core.topo.neuron_layer_of),
                'synapses': core.topo.total_connections(),
                'concepts': len(self.concept.concepts),
                'throughput_hz': round(1000.0 / mean, 2) if mean > 0 else 0.0}

    def _quick_stats(self):
        core = self.model.contract.core()
        return {'synapses': core.topo.total_connections(),
                'concepts': len(self.concept.concepts)}


if __name__ == '__main__':
    from train_curriculum import _make_frame

    rt = TENNRuntime(scale='small', seed=1)
    frame = _make_frame([('circle', 1, 4, 8, 4)])
    wave = 0.5 * np.sin(2 * np.pi * 300.0 * np.arange(200) / 8000.0)
    rt.learn_episode([(frame, wave)], reps=1)
    for _ in range(36):
        rt.step(vision=frame, audio=wave)
    print('概念:', rt.concepts())
    print('统计:', rt.stats())
