# -*- coding: utf-8 -*-
"""
neuron.py —— 底层神经元全状态实现（三态脉冲神经元）

模块功能：
    提供 LIFNeuron 类：静默态 / 兴奋态 / 抑制态三态互斥的脉冲神经元，
    显式实现膜电位积分、泄漏、抑制电导分流抵消、阈值发放、复位、不应期、
    资格迹、稳态阈值自适应全部数值计算。全链路（含重放层）的每一个神经元
    均为本类实例，主链核心表征完全由本类状态演化决定。

设计依据（万轮归档结论）：
    # ✅ 保留（实验验证：归档结论 A-01 —— 三态神经元消除兴奋抑制对冲，
        表征保持 +18%；VESICLE 系列校准确认双态 LIF 在强抑制下表征崩塌 43%）
    # ❌ 剔除（实验验证：归档结论 F-03 —— 双态 LIF 兴奋/抑制直接相加导致
        状态对冲衰减，被 A-01 证伪）
    # ❌ 剔除（实验验证：L40 归档 —— L7 疲劳/STP 有因果、无收益，本实现
        不引入短时疲劳项）
    # ✅ 保留（实验验证：归档结论 A-03 —— 窗口发放率稳态阈值调节可压制
        发放饱和；THRESHOLD_DRIFT 系列确认阈值漂移需死区保护）
"""

import math
from collections import deque

# ---- 三态常量 ----
STATE_QUIET = 0        # 静默态：基底电位自持，不参与发放
STATE_EXCITED = 1      # 兴奋态：可积分、可发放
STATE_INHIBITED = 2    # 抑制态：被分流抑制压制，不可发放

_STATE_NAMES = {STATE_QUIET: 'QUIET', STATE_EXCITED: 'EXCITED', STATE_INHIBITED: 'INHIBITED'}


class LIFNeuron:
    """三态 LIF 神经元：静默 / 兴奋 / 抑制三态互斥，全状态显式分步更新。"""

    def __init__(self, neuron_id, layer, ntype, params=None):
        p = {} if params is None else params
        self.id = neuron_id
        self.layer = layer
        self.ntype = ntype                       # 'E' 兴奋型 / 'I' 抑制型

        # ---------------- 显式参数（物理含义 | 单位 | 基准取值 | 合理范围） ----------------
        self.tau_m       = float(p.get('tau_m', 20.0))        # 膜时间常数 | ms | 20.0 | [5, 60]
        self.tau_inh     = float(p.get('tau_inh', 10.0))      # 抑制电导衰减常数 | ms | 10.0 | [5, 40]
        self.tau_quiet   = float(p.get('tau_quiet', 200.0))   # 静默基底自持时间常数 | ms | 200 | [100, 600]
        self.v_leak      = float(p.get('v_leak', -70.0))      # 泄漏电位 | mV | -70 | [-85, -55]
        self.v_thr0      = float(p.get('v_thr0', -52.0))      # 初始兴奋阈值 | mV | -52 | [-60, -45]
        self.v_reset     = float(p.get('v_reset', -65.0))     # 复位电位 | mV | -65 | [-80, -55]
        self.e_inh       = float(p.get('e_inh', -75.0))       # 抑制反转电位 | mV | -75 | [-90, -60]
        self.refrac_dur  = int(p.get('refrac_dur', 2))        # 不应期时长 | 步 | 2 | [1, 5]
        self.tau_trace   = float(p.get('tau_trace', 20.0))    # 资格迹衰减常数 | ms | 20 | [10, 60]
        self.theta_step  = float(p.get('theta_step', 0.005))  # 稳态调节步长 | mV/步 | 0.005 | [1e-4, 0.1]
        self.target_rate = float(p.get('target_rate', 0.05))  # 目标发放率 | 1/步 | 0.05 | [0.01, 0.2]
        self.rate_window = int(p.get('rate_window', 100))     # 稳态统计窗口 | 步 | 100 | [20, 500]
        self.rate_deadband   = float(p.get('rate_deadband', 0.01))   # 稳态调节死区 | 1/步 | 0.01
        self.saturation_rate = float(p.get('saturation_rate', 0.25)) # 发放饱和判线 | 1/步 | 0.25
        self.saturation_mult = float(p.get('saturation_step_mult', 2.0))  # 饱和时调节加速倍率 | 2.0
        self.min_homeo_samples = int(p.get('min_homeo_samples', 10))  # 稳态最小样本数 | 步 | 10
        # 三态转换参数
        self.delta_quiet_exc = float(p.get('delta_quiet_exc', 6.0))   # 静默→兴奋电位差阈值 | mV | 6.0
        self.jump_quiet_exc  = float(p.get('jump_quiet_exc', 3.0))    # 转换电位跳变量 | mV | 3.0
        self.offset_ratio    = float(p.get('offset_ratio', 1.2))      # 兴奋→抑制对冲抵消比例 | 1.2
        self.offset_margin   = float(p.get('offset_margin', 1.0))     # 对冲判定余量 | mV | 1.0
        self.offset_gain     = float(p.get('offset_gain', 0.8))       # 抵消增益 | 0.8
        self.g_quiet_thr     = float(p.get('g_quiet_thr', 0.5))       # 回落电导阈值 | nS | 0.5
        self.hyst_margin     = float(p.get('hyst_margin', 2.0))       # 回落滞回余量 | mV | 2.0
        self.g_coexist_max   = float(p.get('g_coexist_max', 2.5))     # 兴奋态共存电导上限 | nS | 2.5
        self.exc_hold_v      = float(p.get('exc_hold_v', 2.0))        # 兴奋态保持电位差 | mV | 2.0
        self.exc_hold_steps  = int(p.get('exc_hold_steps', 8))        # 兴奋态保持步数 | 步 | 8
        self.trace_inc       = float(p.get('trace_inc', 0.2))         # 资格迹上升增量 | 0.2
        self.trace_post_mod  = float(p.get('trace_post_mod', 1.1))    # 突触后迹调制倍率 | 1.1
        self.trace_post_add  = float(p.get('trace_post_add', 0.05))   # 突触后迹加性增量 | 0.05

        # ---------------- 状态边界配置（上下限截断 / 溢出保护） ----------------
        self.v_min     = float(p.get('v_min', -90.0))       # 膜电位下限 | mV
        self.v_max     = float(p.get('v_max', 30.0))        # 膜电位上限 | mV
        self.g_max     = float(p.get('g_inh_max', 6.0))     # 抑制电导上限 | nS
        self.trace_max = float(p.get('trace_max', 2.0))     # 资格迹上限
        self.theta_min = float(p.get('theta_min', -60.0))   # 稳态阈值下限 | mV
        self.theta_max = float(p.get('theta_max', -40.0))   # 稳态阈值上限 | mV

        # ---------------- 独立状态变量 ----------------
        self.v_quiet = self.v_leak          # 静默态电位（基底自持）
        self.v_exc   = self.v_leak          # 兴奋态电位（积分工作区）
        self.g_inh   = 0.0                  # 抑制态电导（分流抵消源）
        self.trace   = 0.0                  # 资格迹值
        self.theta   = self.v_thr0          # 稳态阈值（自适应）
        self.refrac  = 0                    # 不应期计数器（步）
        self.state   = STATE_QUIET          # 三态状态
        self.spike   = 0                    # 本步脉冲输出 0/1
        self.v_at_spike = self.v_reset      # 发放时刻膜电位（囊泡量子释放用）
        self.last_spike_step = -10 ** 9     # 最近发放时刻
        self.now = -1                       # 全局时间步（由网络主循环注入）
        self.history = deque(maxlen=self.rate_window)     # 发放史（稳态统计窗口）
        self.spike_times = []               # 发放时间戳（时序特征提取用）
        self.spike_times_cap = 2000         # 时间戳容量上限（防无界增长）

        # 时间常数系数预缓存（`step_fast` 热路径用）：k = 1 - exp(-1/tau)。
        # 若运行时改 tau_*，需调用 refresh_constants() 同步。
        self.refresh_constants()

    def refresh_constants(self):
        """重算泄漏 / 抑制 / 静默自持的离散化系数。"""
        self._k_leak = 1.0 - math.exp(-1.0 / max(self.tau_m, 1e-6))
        self._k_inh = 1.0 - math.exp(-1.0 / max(self.tau_inh, 1e-6))
        self._k_quiet = 1.0 - math.exp(-1.0 / max(self.tau_quiet, 1e-6))

    # ------------------------------------------------------------------ #
    def step(self, input_spikes):
        """单步膜电位积分、泄漏、阈值判断、发放、复位、不应期。

        参数 input_spikes：二元组 (exc_input, inh_input)；
            exc_input = 兴奋性输入电流和（mV 当量，已由延迟队列对齐后累加）；
            inh_input = 抑制性输入电导增量（nS，已由延迟队列对齐后累加）。
        返回：本步脉冲输出 0 或 1。
        """
        exc_input = self._safe(input_spikes[0])
        inh_input = self._safe(input_spikes[1])

        # (1) 不应期判断与倒计时：不应期内不积分、不发放，仅保留泄漏
        if self.refrac > 0:
            self.refrac -= 1
            self.spike = 0
            k_ref = 1.0 - math.exp(-1.0 / max(self.tau_m, 1e-6))
            self.v_exc = self._safe(self.v_exc + (self.v_leak - self.v_exc) * k_ref)
            self.history.append(0)
            self._clamp_state()
            return 0

        # (2) 膜电位泄漏项差分计算
        k_leak = 1.0 - math.exp(-1.0 / max(self.tau_m, 1e-6))
        dv_leak = (self.v_leak - self.v_exc) * k_leak
        self.v_exc = self._safe(self.v_exc + dv_leak)

        # (3) 兴奋性输入脉冲加权累加（外部已按突触权重求和）
        self.v_exc = self._safe(self.v_exc + exc_input)

        # (4) 抑制性输入电导抵消计算：电导积分 + 指数衰减 + 分流电流抵消
        self.g_inh = self._safe(self.g_inh + inh_input)
        k_inh = 1.0 - math.exp(-1.0 / max(self.tau_inh, 1e-6))
        self.g_inh = self._safe(self.g_inh * (1.0 - k_inh))
        i_inh = self.g_inh * (self.v_exc - self.e_inh)          # 分流抵消电流
        self.v_exc = self._safe(self.v_exc - i_inh)

        # (5) 静默态基底电位自持更新（慢时间常数追踪泄漏电位）
        k_quiet = 1.0 - math.exp(-1.0 / max(self.tau_quiet, 1e-6))
        self.v_quiet = self._safe(self.v_quiet + (self.v_leak - self.v_quiet) * k_quiet)

        # (6) 三态转换（静默/兴奋/抑制 互斥与边界判定）
        self.state_transition()

        # (7) 阈值发放判定与脉冲输出（仅兴奋态可发放）
        fired = 0
        if self.state == STATE_EXCITED and self.v_exc >= self.theta:
            fired = 1
            self.v_at_spike = self.v_exc          # 记录发放时刻电位（量子释放依据）
            # (8) 发放后复位、不应期置位
            self.v_exc = self.v_reset
            self.refrac = self.refrac_dur
            self.last_spike_step = self.now
            if self.now >= 0:
                self.spike_times.append(self.now)
                if len(self.spike_times) > self.spike_times_cap:
                    del self.spike_times[:len(self.spike_times) - self.spike_times_cap]
        self.spike = fired
        self.history.append(fired)

        # (9) 所有状态变量越界截断
        self._clamp_state()
        return fired

    # ------------------------------------------------------------------ #
    def step_fast(self, exc_input, inh_input):
        """单步更新（热路径内联版）：与 `step` 逐行等价，去掉逐项 `_safe` 的
        isfinite 调用、把四个时间常数系数预缓存到实例。

        等价性依据：
          * `_safe(x)` 只在 x 非有限时换成 0.0；本实现把所有中间量按同一
            IEEE 运算顺序算出，末尾统一做一次有限性检查 + 截断（`_clamp_state`
            的同一套规则），因此正常数值域内的结果逐位相同；只有"中间量已
            溢出到 inf/NaN"这种极端链才会在中间态上出现差异，而参数域
            （v_min/v_max、g_max、trace_max 每步截断）下不会发生。
          * 不应期分支提前返回：不推进状态机、不动 v_quiet / g_inh，与 `step` 一致。
        """
        now = self.now
        # (1) 不应期：仅泄漏 + 计数递减 + 发放记 0
        if self.refrac > 0:
            self.refrac -= 1
            self.spike = 0
            v = self.v_exc
            vl = self.v_leak
            self.v_exc = v + (vl - v) * self._k_leak
            self.history.append(0)
            self._clamp_fast()
            return 0
        vl = self.v_leak
        v = self.v_exc
        # (2) 泄漏 + (3) 兴奋输入
        v = v + (vl - v) * self._k_leak + exc_input
        # (4) 抑制电导：积分 → 衰减 → 分流抵消
        g = self.g_inh + inh_input
        g = g * (1.0 - self._k_inh)
        v = v - g * (v - self.e_inh)
        self.v_exc = v
        self.g_inh = g
        # (5) 静默基底自持
        vq = self.v_quiet
        self.v_quiet = vq + (vl - vq) * self._k_quiet
        # (6) 三态转换（与 state_transition 同序同判）
        st = self.state
        if st == STATE_QUIET:
            if v - self.v_quiet >= self.delta_quiet_exc:
                if self.v_quiet + self.jump_quiet_exc > v:
                    v = self.v_quiet + self.jump_quiet_exc
                self.v_exc = v
                st = STATE_EXCITED
        elif st == STATE_EXCITED:
            exc_drive = v - self.v_quiet
            if exc_drive < 0.0:
                exc_drive = 0.0
            d = v - self.e_inh
            if d < 0.0:
                d = 0.0
            inh_drive = g * d
            if inh_drive > self.offset_ratio * exc_drive + self.offset_margin:
                v = v - self.offset_gain * inh_drive
                self.v_exc = v
                st = STATE_INHIBITED
        elif st == STATE_INHIBITED:
            if g <= self.g_quiet_thr and v <= self.v_quiet + self.hyst_margin:
                st = STATE_QUIET
                if g > self.g_quiet_thr:
                    g = self.g_quiet_thr
                self.g_inh = g
        if st == STATE_EXCITED and g > self.g_coexist_max:
            st = STATE_INHIBITED
        if st == STATE_INHIBITED and g < self.g_quiet_thr \
                and (v - self.v_quiet) > self.delta_quiet_exc:
            st = STATE_EXCITED
        if st == STATE_EXCITED and g < self.g_quiet_thr \
                and (v - self.v_quiet) < self.exc_hold_v \
                and (now - self.last_spike_step) > self.exc_hold_steps:
            st = STATE_QUIET
        self.state = st
        # (7) 阈值发放 + 复位 + 不应期
        fired = 0
        if st == STATE_EXCITED and v >= self.theta:
            fired = 1
            self.v_at_spike = v
            self.v_exc = self.v_reset
            self.refrac = self.refrac_dur
            self.last_spike_step = now
            if now >= 0:
                self.spike_times.append(now)
                if len(self.spike_times) > self.spike_times_cap:
                    del self.spike_times[:len(self.spike_times) - self.spike_times_cap]
        self.spike = fired
        self.history.append(fired)
        # (9) 统一越界截断
        self._clamp_fast()
        return fired

    # ------------------------------------------------------------------ #
    def _clamp_fast(self):
        """越界截断（`_clamp_state` 的内联版，规则完全相同）。"""
        v = self.v_exc
        if not (-1e300 < v < 1e300):
            v = self.v_leak
        elif v > self.v_max:
            v = self.v_max
        elif v < self.v_min:
            v = self.v_min
        self.v_exc = v
        q = self.v_quiet
        if not (-1e300 < q < 1e300):
            q = self.v_leak
        elif q > self.v_max:
            q = self.v_max
        elif q < self.v_min:
            q = self.v_min
        self.v_quiet = q
        g = self.g_inh
        if not (-1e300 < g < 1e300):
            g = 0.0
        elif g > self.g_max:
            g = self.g_max
        elif g < 0.0:
            g = 0.0
        self.g_inh = g
        th = self.theta
        if not (-1e300 < th < 1e300):
            th = self.v_thr0
        elif th > self.theta_max:
            th = self.theta_max
        elif th < self.theta_min:
            th = self.theta_min
        self.theta = th
        if self.refrac < 0:
            self.refrac = 0

    # ------------------------------------------------------------------ #
    def state_transition(self):
        """三态转换逻辑：静默→兴奋 / 兴奋→抑制 / 抑制→静默 + 互斥边界判定。"""
        # 静默 → 兴奋：驱动电位高出静默基底达到跳变阈值
        if self.state == STATE_QUIET:
            if self.v_exc - self.v_quiet >= self.delta_quiet_exc:
                # 电位跳变规则：从静默基底跳到兴奋工作区
                self.v_exc = max(self.v_exc, self.v_quiet + self.jump_quiet_exc)
                self.state = STATE_EXCITED
        # 兴奋 → 抑制：对冲抵消公式（抑制分流电流超过兴奋超调的判定）
        elif self.state == STATE_EXCITED:
            exc_drive = max(self.v_exc - self.v_quiet, 0.0)
            inh_drive = self.g_inh * max(self.v_exc - self.e_inh, 0.0)
            if inh_drive > self.offset_ratio * exc_drive + self.offset_margin:
                # 抵消计算：抑制分流电流吃掉兴奋超调
                self.v_exc = self._safe(self.v_exc - self.offset_gain * inh_drive)
                self.state = STATE_INHIBITED
        # 抑制 → 静默：衰减回落规则（电导衰减至阈下且电位回落至基底附近）
        elif self.state == STATE_INHIBITED:
            if self.g_inh <= self.g_quiet_thr and self.v_exc <= self.v_quiet + self.hyst_margin:
                self.state = STATE_QUIET
                self.g_inh = min(self.g_inh, self.g_quiet_thr)

        # 三态互斥与共存边界判定
        if self.state == STATE_EXCITED and self.g_inh > self.g_coexist_max:
            self.state = STATE_INHIBITED                              # 兴奋态共存电导超限
        if self.state == STATE_INHIBITED and self.g_inh < self.g_quiet_thr \
                and (self.v_exc - self.v_quiet) > self.delta_quiet_exc:
            self.state = STATE_EXCITED                                # 抑制回落但驱动仍在 → 回兴奋
        if self.state == STATE_EXCITED and self.g_inh < self.g_quiet_thr \
                and (self.v_exc - self.v_quiet) < self.exc_hold_v \
                and (self.now - self.last_spike_step) > self.exc_hold_steps:
            self.state = STATE_QUIET                                  # 兴奋驱动消散 → 回静默
        if self.state not in (STATE_QUIET, STATE_EXCITED, STATE_INHIBITED):
            self.state = STATE_QUIET                                  # 状态字段合法性保护

    # ------------------------------------------------------------------ #
    def update_trace(self, pre_spike_flag, post_spike_flag):
        """资格迹更新与衰减：突触前脉冲触发累积、突触后脉冲触发调制、每步指数衰减。"""
        # 突触前脉冲触发的迹累积公式
        if pre_spike_flag:
            self.trace = self._safe(self.trace + self.trace_inc)
        # 突触后脉冲触发的迹调制（乘性 + 加性）
        if post_spike_flag:
            self.trace = self._safe(self.trace * self.trace_post_mod + self.trace_post_add)
        # 无脉冲时的指数衰减计算（每步无条件执行，保证迹总在衰减通道内）
        k_t = 1.0 - math.exp(-1.0 / max(self.tau_trace, 1e-6))
        self.trace = self._safe(self.trace * (1.0 - k_t))
        # 迹值上下限截断
        if self.trace > self.trace_max:
            self.trace = self.trace_max
        if self.trace < 0.0:
            self.trace = 0.0
        return self.trace

    # ------------------------------------------------------------------ #
    def homeostatic_adjust(self):
        """稳态阈值自适应：窗口发放率 → 目标偏差 → 阈值步长调整 → 上下限约束。"""
        # 窗口内发放率统计（首窗保护：样本不足不调节，避免首拍误调）
        if len(self.history) < self.min_homeo_samples:
            return self.theta
        rate = float(sum(self.history)) / float(len(self.history))
        # 目标发放率偏差计算
        err = rate - self.target_rate
        if abs(err) <= self.rate_deadband:
            return self.theta                                   # 死区：避免阈值抖动
        # 阈值自适应调整步长
        dtheta = self.theta_step * err
        # 发放饱和保护：接近饱和判线时加大调节步长快速降压
        if rate > self.saturation_rate:
            dtheta = dtheta * self.saturation_mult
        self.theta = self._safe(self.theta + dtheta)
        # 阈值调整上下限约束
        if self.theta > self.theta_max:
            self.theta = self.theta_max
        if self.theta < self.theta_min:
            self.theta = self.theta_min
        return self.theta

    # ------------------------------------------------------------------ #
    def state_name(self):
        return _STATE_NAMES.get(self.state, 'UNKNOWN')

    def _safe(self, x):
        """溢出保护：NaN / Inf 一律回落为安全值，杜绝状态污染。"""
        if x is None:
            return 0.0
        if not math.isfinite(x):
            return self.v_leak if False else 0.0
        return float(x)

    def _clamp_state(self):
        """所有状态变量越界截断（上下限）。"""
        if not math.isfinite(self.v_exc):
            self.v_exc = self.v_leak
        if not math.isfinite(self.v_quiet):
            self.v_quiet = self.v_leak
        if not math.isfinite(self.g_inh):
            self.g_inh = 0.0
        if not math.isfinite(self.trace):
            self.trace = 0.0
        if not math.isfinite(self.theta):
            self.theta = self.v_thr0
        if self.v_exc > self.v_max:
            self.v_exc = self.v_max
        if self.v_exc < self.v_min:
            self.v_exc = self.v_min
        if self.v_quiet > self.v_max:
            self.v_quiet = self.v_max
        if self.v_quiet < self.v_min:
            self.v_quiet = self.v_min
        if self.g_inh > self.g_max:
            self.g_inh = self.g_max
        if self.g_inh < 0.0:
            self.g_inh = 0.0
        if self.trace > self.trace_max:
            self.trace = self.trace_max
        if self.trace < 0.0:
            self.trace = 0.0
        if self.theta > self.theta_max:
            self.theta = self.theta_max
        if self.theta < self.theta_min:
            self.theta = self.theta_min
        if self.refrac < 0:
            self.refrac = 0
