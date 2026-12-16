"""soa_backend.py — SoA（结构数组）张量化 LIF 后端原型（#707 规模化的地基）

为什么需要它：现有实现的每个 `Synapse` / `LIFNeuron` 都是 Python 对象，单拍成本
≈1.5ms/万突触（实测 probe_707_scale_curve），外推 10⁵ 神经元就是 10 秒/拍。
要做 10⁵~10⁷ 神经元，必须把状态放成连续数组，一拍变成若干个张量算子。

本文件只做**执行后端**：
    - 不新增、不修改任何学习规则 / 状态机判据；
    - 三态转换、泄漏、抑制分流、发放复位、越界截断，逐行照搬 `neuron.step_fast`；
    - 用 float64 + 同一运算顺序，使结果与标量实现**逐位可比**（等价性由
      `probe_707_soa_equiv.py` 用真实网络的参数与随机输入逐拍验证）。

用法：
    lif = SoaLIF.from_neurons(model.neurons)      # 从现有网络搬参数
    fired = lif.step(exc_array, inh_array, now=t)  # 一次算全部神经元
    lif.to_neurons(model.neurons)                  # 需要时回写（对照用）
"""
import numpy as np

from neuron import (STATE_QUIET, STATE_EXCITED, STATE_INHIBITED)  # noqa: E402


class SoaLIF:
    """向量化三态 LIF：全部状态/参数均为长度 N 的 float64 / int8 / int64 数组。"""

    # 与标量实现同名的参数表（缺省时从神经元对象读取）
    P = ('v_leak', '_k_leak', 'e_inh', '_k_inh', 'delta_quiet_exc',
         'jump_quiet_exc', 'offset_ratio', 'offset_margin', 'offset_gain',
         'g_quiet_thr', 'hyst_margin', 'g_coexist_max', 'exc_hold_v',
         'exc_hold_steps', 'v_thr0', 'theta_max', 'theta_min',
         'v_max', 'v_min', 'g_max', 'v_reset', 'refrac_dur', 'spike_times_cap',
         '_k_quiet')

    def __init__(self, n):
        self.n = int(n)
        self.par = {k: np.zeros(self.n, dtype=np.float64) for k in self.P}
        self.v_exc = np.zeros(self.n, dtype=np.float64)
        self.g_inh = np.zeros(self.n, dtype=np.float64)
        self.v_quiet = np.zeros(self.n, dtype=np.float64)
        self.theta = np.zeros(self.n, dtype=np.float64)
        self.state = np.full(self.n, STATE_QUIET, dtype=np.int8)
        self.refrac = np.zeros(self.n, dtype=np.int64)
        self.last_spike_step = np.full(self.n, -1, dtype=np.int64)
        self.fired = np.zeros(self.n, dtype=np.int8)

    # ------------------------------------------------------------------ #
    @classmethod
    def from_neurons(cls, neurons):
        lif = cls(len(neurons))
        for i, nb in enumerate(neurons):
            for k in cls.P:
                v = getattr(nb, k, 0.0)
                lif.par[k][i] = float(v) if v is not None else 0.0
            lif.v_exc[i] = float(nb.v_exc)
            lif.g_inh[i] = float(nb.g_inh)
            lif.v_quiet[i] = float(nb.v_quiet)
            lif.theta[i] = float(nb.theta)
            lif.state[i] = int(nb.state)
            lif.refrac[i] = int(nb.refrac)
            lif.last_spike_step[i] = int(getattr(nb, 'last_spike_step', -1))
        return lif

    def to_neurons(self, neurons):
        """把张量状态回写到神经元对象（只用于逐拍对照/需要混合调用时）。"""
        for i, nb in enumerate(neurons):
            nb.v_exc = float(self.v_exc[i])
            nb.g_inh = float(self.g_inh[i])
            nb.v_quiet = float(self.v_quiet[i])
            nb.theta = float(self.theta[i])
            nb.state = int(self.state[i])
            nb.refrac = int(self.refrac[i])
            nb.last_spike_step = int(self.last_spike_step[i])

    # ------------------------------------------------------------------ #
    def step(self, exc, inh, now=0):
        """一拍：与 `neuron.step_fast` 逐行等价（float64，同运算顺序）。

        exc / inh 为长度 N 的数组（可为 0）。
        """
        p = self.par
        v = self.v_exc.copy()
        g = self.g_inh.copy()
        vq = self.v_quiet.copy()
        th = self.theta.copy()
        st = self.state.copy()
        rf = self.refrac.copy()
        lss = self.last_spike_step.copy()

        vl = p['v_leak']
        k_leak = p['_k_leak']
        k_inh = p['_k_inh']
        k_quiet = p['_k_quiet']
        e_inh = p['e_inh']

        # (1) 不应期：只泄漏，其余状态不动
        in_ref = rf > 0
        v_ref = v + (vl - v) * k_leak
        rf = np.where(in_ref, rf - 1, rf)

        act = ~in_ref
        # (2)(3) 泄漏 + 兴奋 + 抑制电导积分/衰减/分流
        v1 = v + (vl - v) * k_leak + exc
        g1 = (g + inh) * (1.0 - k_inh)
        v1 = v1 - g1 * (v1 - e_inh)
        # (5) 静默基底自持
        vq1 = vq + (vl - vq) * k_quiet

        # (6) 三态转换（顺序同标量：先按原状态走各自的 if/elif 分支）
        # 注意：标量是 if/elif 链——一拍只走一个分支。因此三个分支的掩码必须
        # 基于**进入本步时的原始状态** st0；若用更新后的 st，QUIET→EXCITED 的
        # 神经元会在同一拍被再当成 EXCITED 处理一次（实测就是这里的偏差）。
        st0 = st.copy()
        # QUIET → EXCITED
        m_q = act & (st0 == STATE_QUIET)
        cond_q = m_q & ((v1 - vq1) >= p['delta_quiet_exc'])
        jump = vq1 + p['jump_quiet_exc']
        v1 = np.where(cond_q & (jump > v1), jump, v1)
        st = np.where(cond_q, STATE_EXCITED, st)

        # EXCITED → INHIBITED（对冲抵消）
        m_e = act & (st0 == STATE_EXCITED)
        exc_drive = np.maximum(v1 - vq1, 0.0)
        d = np.maximum(v1 - e_inh, 0.0)
        inh_drive = g1 * d
        cond_e = m_e & (inh_drive > p['offset_ratio'] * exc_drive + p['offset_margin'])
        v1 = np.where(cond_e, v1 - p['offset_gain'] * inh_drive, v1)
        st = np.where(cond_e, STATE_INHIBITED, st)

        # INHIBITED → QUIET
        m_i = act & (st0 == STATE_INHIBITED)
        cond_i = m_i & (g1 <= p['g_quiet_thr']) & (v1 <= vq1 + p['hyst_margin'])
        st = np.where(cond_i, STATE_QUIET, st)

        # 三条互斥边界（标量里是独立 if，用 g1/v1 的当前值判）
        st = np.where(act & (st == STATE_EXCITED) & (g1 > p['g_coexist_max']),
                      STATE_INHIBITED, st)
        st = np.where(act & (st == STATE_INHIBITED) & (g1 < p['g_quiet_thr'])
                      & ((v1 - vq1) > p['delta_quiet_exc']), STATE_EXCITED, st)
        st = np.where(act & (st == STATE_EXCITED) & (g1 < p['g_quiet_thr'])
                      & ((v1 - vq1) < p['exc_hold_v'])
                      & ((now - lss) > p['exc_hold_steps']), STATE_QUIET, st)

        # (7) 发放 + 复位 + 不应期
        fire = act & (st == STATE_EXCITED) & (v1 >= th)
        v1 = np.where(fire, p['v_reset'], v1)
        rf = np.where(fire, p['refrac_dur'].astype(np.int64), rf)
        lss = np.where(fire, now, lss)

        # 合并不应期路径（不应期神经元：只有 v 泄漏，g/vq/state/theta 不动）
        v = np.where(in_ref, v_ref, v1)
        g = np.where(in_ref, g, g1)
        vq = np.where(in_ref, vq, vq1)
        st = np.where(in_ref, st, st)
        fired = np.where(in_ref, 0, fire.astype(np.int64))

        # (9) 越界截断（与 _clamp_fast 同规则）
        bad = ~np.isfinite(v)
        v = np.where(bad, vl, np.clip(np.where(bad, vl, v), p['v_min'], p['v_max']))
        bad = ~np.isfinite(vq)
        vq = np.where(bad, vl, np.clip(np.where(bad, vl, vq), p['v_min'], p['v_max']))
        bad = ~np.isfinite(g)
        g = np.where(bad, 0.0, np.clip(np.where(bad, 0.0, g), 0.0, p['g_max']))
        bad = ~np.isfinite(th)
        th = np.where(bad, p['v_thr0'],
                      np.clip(np.where(bad, p['v_thr0'], th),
                              p['theta_min'], p['theta_max']))
        rf = np.where(rf < 0, 0, rf)

        self.v_exc, self.g_inh, self.v_quiet = v, g, vq
        self.theta, self.state, self.refrac = th, st.astype(np.int8), rf
        self.last_spike_step = lss
        self.fired = fired.astype(np.int8)
        return self.fired
