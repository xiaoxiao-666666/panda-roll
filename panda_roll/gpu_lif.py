# -*- coding: utf-8 -*-
"""
gpu_lif.py —— 三态 LIF 的向量化后端（torch，device 可切 cpu/cuda）。

定位：把 neuron.py 的**确定性数值部分**（膜电位积分、泄漏、抑制分流、三态转换、
发放判定、资格迹）按批向量化，用于批量并行加速。随机部分（囊泡量子释放、通路
放行）仍在原 _emit 由 CPU 顺序消耗 RNG，不在本模块内——只有保持 RNG 序列不变，
同 seed 的逐拍行为才可复现。

红线：本模块只用 torch 张量做数学运算，不使用 nn/optim/反传/梯度；所有公式与
neuron.py 逐步一一对应（float64），不是任何统计拟合或替代模型。
"""
import torch

STATE_QUIET = 0
STATE_EXCITED = 1
STATE_INHIBITED = 2


class GpuLIFLayer:
    """一批同参数三态 LIF 神经元的向量化状态与更新。"""

    def __init__(self, neurons, device='cpu', dtype=torch.float64):
        self.device = torch.device(device)
        self.dtype = dtype
        n = len(neurons)
        self.n = n
        proto = neurons[0]

        def T(x):
            return torch.tensor(x, dtype=dtype, device=self.device)

        def Ti(x):
            return torch.tensor(x, dtype=torch.long, device=self.device)

        # 参数（同层一致，取首个实例；如需逐神经元异参可改为向量）
        self.tau_m = float(proto.tau_m)
        self.tau_inh = float(proto.tau_inh)
        self.tau_quiet = float(proto.tau_quiet)
        self.v_leak = float(proto.v_leak)
        self.v_reset = float(proto.v_reset)
        self.e_inh = float(proto.e_inh)
        self.refrac_dur = int(proto.refrac_dur)
        self.tau_trace = float(proto.tau_trace)
        self.delta_quiet_exc = float(proto.delta_quiet_exc)
        self.jump_quiet_exc = float(proto.jump_quiet_exc)
        self.offset_ratio = float(proto.offset_ratio)
        self.offset_margin = float(proto.offset_margin)
        self.offset_gain = float(proto.offset_gain)
        self.g_quiet_thr = float(proto.g_quiet_thr)
        self.hyst_margin = float(proto.hyst_margin)
        self.g_coexist_max = float(proto.g_coexist_max)
        self.exc_hold_v = float(proto.exc_hold_v)
        self.exc_hold_steps = int(proto.exc_hold_steps)
        self.trace_inc = float(proto.trace_inc)
        self.trace_post_mod = float(proto.trace_post_mod)
        self.trace_post_add = float(proto.trace_post_add)
        self.v_min = float(proto.v_min)
        self.v_max = float(proto.v_max)
        self.g_max = float(proto.g_max)
        self.trace_max = float(proto.trace_max)
        self.theta_min = float(proto.theta_min)
        self.theta_max = float(proto.theta_max)
        self.v_thr0 = float(proto.v_thr0)
        # 常量系数
        import math
        self.k_leak = 1.0 - math.exp(-1.0 / self.tau_m)
        self.k_inh = 1.0 - math.exp(-1.0 / self.tau_inh)
        self.k_quiet = 1.0 - math.exp(-1.0 / self.tau_quiet)
        self.k_trace = 1.0 - math.exp(-1.0 / self.tau_trace)

        # 状态（向量）
        self.v_quiet = T([x.v_quiet for x in neurons])
        self.v_exc = T([x.v_exc for x in neurons])
        self.g_inh = T([x.g_inh for x in neurons])
        self.trace = T([x.trace for x in neurons])
        self.theta = T([x.theta for x in neurons])
        self.refrac = Ti([x.refrac for x in neurons])
        self.state = Ti([x.state for x in neurons])
        self.v_at_spike = T([x.v_at_spike for x in neurons])
        self.last_spike_step = Ti([x.last_spike_step for x in neurons])
        self.now = 0

    def _clamp(self):
        self.v_exc = torch.nan_to_num(self.v_exc, nan=self.v_leak)
        self.v_quiet = torch.nan_to_num(self.v_quiet, nan=self.v_leak)
        self.g_inh = torch.nan_to_num(self.g_inh, nan=0.0)
        self.trace = torch.nan_to_num(self.trace, nan=0.0)
        self.theta = torch.nan_to_num(self.theta, nan=self.v_thr0)
        self.v_exc = torch.clamp(self.v_exc, self.v_min, self.v_max)
        self.v_quiet = torch.clamp(self.v_quiet, self.v_min, self.v_max)
        self.g_inh = torch.clamp(self.g_inh, 0.0, self.g_max)
        self.trace = torch.clamp(self.trace, 0.0, self.trace_max)
        self.theta = torch.clamp(self.theta, self.theta_min, self.theta_max)
        self.refrac = torch.clamp(self.refrac, min=0)

    def step(self, exc_input, inh_input):
        """向量化单步：返回 spike（long 张量，0/1）。公式与 LIFNeuron.step 对应。"""
        exc = torch.nan_to_num(exc_input.to(self.dtype), nan=0.0)
        inh = torch.nan_to_num(inh_input.to(self.dtype), nan=0.0)

        ref = self.refrac > 0
        act = ~ref
        # 不应期分支：仅泄漏 + refrac-1 + spike 0
        self.refrac = torch.where(ref, self.refrac - 1, self.refrac)
        v_leak_ref = self.v_exc + (self.v_leak - self.v_exc) * self.k_leak

        # 主分支：泄漏 → +exc → 抑制电导积分衰减 → 分流抵消 → 静默自持
        v = self.v_exc + (self.v_leak - self.v_exc) * self.k_leak
        v = v + exc
        g = self.g_inh + inh
        g = g * (1.0 - self.k_inh)
        i_inh = g * (v - self.e_inh)
        v = v - i_inh
        # 静默自持仅主分支更新（原 refrac 分支提前 return，不动 v_quiet）
        vq_new = self.v_quiet + (self.v_leak - self.v_quiet) * self.k_quiet
        self.v_quiet = torch.where(ref, self.v_quiet, vq_new)
        # 合并：不应期神经元用仅泄漏电位，其余用主分支电位/电导
        self.v_exc = torch.where(ref, v_leak_ref, v)
        self.g_inh = torch.where(ref, self.g_inh, g)

        # 三态转换（仅主分支神经元；不应期保持原状态）
        # 原实现为 if/elif/elif：三个分支按“进入时 state”互斥，故用 st0 判定。
        st0 = self.state
        st = st0
        ve, vq, gi = self.v_exc, self.v_quiet, self.g_inh
        # QUIET → EXCITED
        m = act & (st0 == STATE_QUIET)
        cond = m & (ve - vq >= self.delta_quiet_exc)
        ve = torch.where(cond, torch.maximum(ve, vq + self.jump_quiet_exc), ve)
        st = torch.where(cond, torch.full_like(st, STATE_EXCITED), st)
        # EXCITED → INHIBITED（对冲抵消，仅进入时已兴奋者）
        m = act & (st0 == STATE_EXCITED)
        exc_drive = torch.clamp(ve - vq, min=0.0)
        inh_drive = gi * torch.clamp(ve - self.e_inh, min=0.0)
        cond = m & (inh_drive > self.offset_ratio * exc_drive + self.offset_margin)
        ve = torch.where(cond, ve - self.offset_gain * inh_drive, ve)
        st = torch.where(cond, torch.full_like(st, STATE_INHIBITED), st)
        # INHIBITED → QUIET（回落，仅进入时已抑制者）
        m = act & (st0 == STATE_INHIBITED)
        cond = m & (gi <= self.g_quiet_thr) & (ve <= vq + self.hyst_margin)
        st = torch.where(cond, torch.full_like(st, STATE_QUIET), st)
        gi = torch.where(cond, torch.minimum(gi, torch.full_like(gi, self.g_quiet_thr)), gi)
        # 互斥边界（顺序四判）
        cond = act & (st == STATE_EXCITED) & (gi > self.g_coexist_max)
        st = torch.where(cond, torch.full_like(st, STATE_INHIBITED), st)
        cond = act & (st == STATE_INHIBITED) & (gi < self.g_quiet_thr) & (ve - vq > self.delta_quiet_exc)
        st = torch.where(cond, torch.full_like(st, STATE_EXCITED), st)
        cond = (act & (st == STATE_EXCITED) & (gi < self.g_quiet_thr)
                & (ve - vq < self.exc_hold_v)
                & ((self.now - self.last_spike_step) > self.exc_hold_steps))
        st = torch.where(cond, torch.full_like(st, STATE_QUIET), st)
        self.state = st
        self.v_exc = ve
        self.g_inh = gi

        # 发放判定（仅兴奋态、主分支）
        fired = (act & (self.state == STATE_EXCITED) & (self.v_exc >= self.theta))
        self.v_at_spike = torch.where(fired, self.v_exc, self.v_at_spike)
        self.v_exc = torch.where(fired, torch.full_like(self.v_exc, self.v_reset), self.v_exc)
        self.refrac = torch.where(fired, torch.full_like(self.refrac, self.refrac_dur), self.refrac)
        self.last_spike_step = torch.where(fired, torch.full_like(self.last_spike_step, self.now),
                                           self.last_spike_step)
        spike = fired.to(torch.long)

        # 资格迹（pre=exc>0，post=fired；不应期 pre 依原 step 仍按 exc_in>0 记）
        pre = exc > 0.0
        self.trace = torch.where(pre, self.trace + self.trace_inc, self.trace)
        self.trace = torch.where(fired, self.trace * self.trace_post_mod + self.trace_post_add, self.trace)
        self.trace = self.trace * (1.0 - self.k_trace)
        self._clamp()
        return spike
