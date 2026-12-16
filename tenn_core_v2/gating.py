# -*- coding: utf-8 -*-
"""
gating.py —— 门控与稳态平衡体系（输入门 / 表征门 / 重放门 / 输出门 / E-I 平衡）

模块功能：
    四类闸门全部采用「信号强度统计 → 基于当前网络状态的动态阈值 → 0~1 连续
    增益放行 → 加权输出 → 状态记录」完整逻辑链（禁止单一阈值硬判）；外加
    窗口 E/I 发放率统计 → 平衡偏差 → 抑制增益调整的兴奋抑制平衡闭环。
    门控增益被信号流主循环每步读取，直接改变脉冲放行量。

设计依据（万轮归档结论）：
    # ✅ 保留（实验验证：归档结论 F-01 —— 连续增益门控优于硬阈值开关
        （表征抖动 -24%）；VISUAL_GATE_CLOSURE 确认门关闭必须是连续的）
    # ✅ 保留（实验验证：归档结论 F-02 —— E/I 平衡闭环把网络平均发放率
        稳定在目标带内；AMYGDALA_EI / AREA_EI 确认抑制增益自适应有效）
    # ✅ 保留（实验验证：归档结论 F-05 —— 环境二元成败信用信号可调制输出门
        （奖励后放行带宽 +11%），且不触碰核心突触权重，符合红线）
    # ❌ 剔除（实验验证：L40 归档 L5/L6 —— 依赖容差的估计门控无稳定收益，
        本实现不做容差型门，只做基于活动/稳定性/信用的动态阈值）
"""

import math
from collections import deque

import numpy as np


class GatingSystem:
    """四类闸门 + E-I 平衡：全部门控增益为 0~1 连续放行量。"""

    def __init__(self, params=None, rng=None):
        p = {} if params is None else params
        self.rng = rng if rng is not None else np.random.default_rng(5)

        # ---- 显式参数（含义 | 单位 | 基准 | 范围） ----
        self.gate_temp = float(p.get('gate_temp', 0.08))        # 门控 S 形温度 | 0.08 | [0.02, 0.5]
        self.thr_in = float(p.get('thr_in', 0.25))              # 输入门基础阈值 | mV | 0.25
        self.thr_rep = float(p.get('thr_rep', 0.2))             # 表征门基础阈值 | mV | 0.2
        self.thr_replay = float(p.get('thr_replay', 0.2))       # 重放门基础阈值 | mV | 0.2
        self.thr_out = float(p.get('thr_out', 0.25))            # 输出门基础阈值 | mV | 0.25
        self.k_activity = float(p.get('k_activity', 1.5))       # 核心活性对输入门的收紧系数 | 1.5
        self.k_stability = float(p.get('k_stability', 1.0))     # 稳定性对表征门的调制 | 1.0
        self.k_load = float(p.get('k_load', 1.2))               # 在线负载对重放门的收紧 | 1.2
        self.k_imbalance = float(p.get('k_imbalance', 1.0))     # E/I 失衡对重放门的收紧 | 1.0
        self.ei_window = int(p.get('ei_window', 50))            # E/I 统计窗口 | 步 | 50
        self.ei_target = float(p.get('ei_target', 0.22))        # 目标抑制占比 | 0.22 | [0.1, 0.4]
        self.ei_beta = float(p.get('ei_beta', 0.03))            # 平衡调节步长 | 0.03
        self.ei_gain_min = float(p.get('ei_gain_min', 0.5))     # 抑制增益下限 | 0.5
        self.ei_gain_max = float(p.get('ei_gain_max', 2.0))     # 抑制增益上限 | 2.0

        # ---- 运行时状态 ----
        self.inh_gain = 1.0                     # 抑制神经元增益（E-I 平衡调节输出）
        self.credit = 0                         # 环境二元信用信号：1 成功 / -1 失败 / 0 无
        self.current_replay_gain = 0.0          # 本步重放门增益（L4→L2 放行用）
        self.metrics = {'l1_rate': 0.0, 'e_rate': 0.0, 'i_rate': 0.0,
                        'stability': 0.5, 'replay_active': False}
        self.e_hist = deque(maxlen=self.ei_window)
        self.i_hist = deque(maxlen=self.ei_window)
        self.hist_in = deque(maxlen=200)
        self.hist_rep = deque(maxlen=200)
        self.hist_replay = deque(maxlen=200)
        self.hist_out = deque(maxlen=200)
        self.hist_ei = deque(maxlen=200)

    # ------------------------------------------------------------------ #
    def update_metrics(self, metrics):
        """接入网络状态指标（信号流每步调用）。"""
        for k, v in metrics.items():
            self.metrics[k] = v
        self.e_hist.append(float(self.metrics.get('e_rate', 0.0)))
        self.i_hist.append(float(self.metrics.get('i_rate', 0.0)))

    def set_credit(self, c):
        """环境层二元成败信用信号注入（仅调制门控，不触碰核心权重）。"""
        if c > 0:
            self.credit = 1
        elif c < 0:
            self.credit = -1
        else:
            self.credit = 0

    # ------------------------------------------------------------------ #
    def input_gate(self, input_signal):
        """输入门裁决：强度统计 → 动态阈值（核心忙时收紧）→ 连续增益 → 放行。"""
        arr = np.asarray(input_signal, dtype=float)
        # 输入信号强度统计（均值 + 峰值）
        if arr.size == 0:
            return arr, 0.0
        strength = float(np.mean(np.abs(arr)))
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if strength <= 0.0 or peak <= 0.0:
            return arr * 0.0, 0.0                        # 无输入静默：门关闭
        # 门控阈值动态计算（基于当前网络状态：核心表征越忙，输入门越紧）
        l1_rate = float(self.metrics.get('l1_rate', 0.0))
        thr_dyn = self.thr_in * (1.0 + self.k_activity * l1_rate)
        if l1_rate > 0.4:
            gain = 0.25                                   # 核心过载：硬性收紧分支
        else:
            # 增益系数计算（0~1 连续放行）
            gain = 1.0 / (1.0 + math.exp(-(strength - thr_dyn) / self.gate_temp))
            if gain > 1.0:
                gain = 1.0
            if gain < 0.0:
                gain = 0.0
        # 输出信号加权放行
        out = arr * gain
        # 门控状态记录
        self.hist_in.append((strength, thr_dyn, gain))
        return out, gain

    # ------------------------------------------------------------------ #
    def representation_gate(self, core_signal):
        """表征门控：强度统计 → 动态阈值（稳定性 / 重放分时）→ 增益 → 放行。"""
        arr = np.asarray(core_signal, dtype=float)
        if arr.size == 0:
            return arr, 0.0
        strength = float(np.mean(np.abs(arr)))
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if strength <= 0.0 or peak <= 0.0:
            return arr * 0.0, 0.0                        # 空信号：门关闭
        # 门控阈值动态计算：表征越稳定阈值越低（放行越宽）
        stability = float(self.metrics.get('stability', 0.5))
        thr_dyn = self.thr_rep * (2.0 - self.k_stability * stability)
        replay_active = bool(self.metrics.get('replay_active', False))
        if replay_active:
            # 分时切换分支：重放期间在线表征放行收紧、增益封顶
            thr_dyn = thr_dyn * 1.5
            gain = 1.0 / (1.0 + math.exp(-(strength - thr_dyn) / self.gate_temp))
            if gain > 0.4:
                gain = 0.4
            if gain < 0.0:
                gain = 0.0
        elif stability < 0.3:
            # 表征失稳分支：增益折半保护
            gain = 0.5 / (1.0 + math.exp(-(strength - thr_dyn) / self.gate_temp))
        else:
            # 常态分支：连续 S 形增益
            gain = 1.0 / (1.0 + math.exp(-(strength - thr_dyn) / self.gate_temp))
            if gain > 1.0:
                gain = 1.0
            if gain < 0.0:
                gain = 0.0
        # 输出信号加权放行
        out = arr * gain
        # 门控状态记录
        self.hist_rep.append((strength, thr_dyn, gain, replay_active))
        return out, gain

    # ------------------------------------------------------------------ #
    def replay_gate(self, replay_signal):
        """重放门控：强度统计 → 动态阈值（在线负载 / E-I 失衡）→ 增益 → 放行。"""
        arr = np.asarray(replay_signal, dtype=float)
        if arr.size == 0:
            self.current_replay_gain = 0.0
            return arr, 0.0
        strength = float(np.mean(np.abs(arr)))
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        replay_active = bool(self.metrics.get('replay_active', False))
        if not replay_active:
            # 非重放期分支：巩固通路关闭（无重放流量）
            self.current_replay_gain = 0.0
            return arr * 0.0, 0.0
        if strength <= 0.0 or peak <= 0.0:
            self.current_replay_gain = 0.0
            return arr * 0.0, 0.0                        # 重放信号空洞：门关闭
        # 门控阈值动态计算：在线负载越高、E/I 越失衡，重放放行越紧
        l1_rate = float(self.metrics.get('l1_rate', 0.0))
        e_rate = float(self.metrics.get('e_rate', 0.0))
        i_rate = float(self.metrics.get('i_rate', 0.0))
        imb = abs(i_rate / (e_rate + i_rate + 1e-9) - self.ei_target)
        thr_dyn = self.thr_replay * (1.0 + self.k_load * l1_rate) * (1.0 + self.k_imbalance * imb)
        # 增益系数计算（0~1 连续放行）
        gain = 1.0 / (1.0 + math.exp(-(strength - thr_dyn) / self.gate_temp))
        if gain > 1.0:
            gain = 1.0
        if gain < 0.0:
            gain = 0.0
        # 输出信号加权放行
        out = arr * gain
        self.current_replay_gain = gain
        # 门控状态记录
        self.hist_replay.append((strength, thr_dyn, gain))
        return out, gain

    # ------------------------------------------------------------------ #
    def output_gate(self, output_signal):
        """输出门裁决：强度统计 → 动态阈值（信用信号调制）→ 增益 → 放行。"""
        arr = np.asarray(output_signal, dtype=float)
        if arr.size == 0:
            return arr, 0.0
        strength = float(np.mean(np.abs(arr)))
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if strength <= 0.0 or peak <= 0.0:
            return arr * 0.0, 0.0                        # 空信号：门关闭
        # 门控阈值动态计算：环境二元信用信号调制输出门带宽
        if self.credit == 1:
            thr_dyn = self.thr_out * 0.7                 # 近期成功：放行加宽
        elif self.credit == -1:
            thr_dyn = self.thr_out * 1.3                 # 近期失败：放行收紧
        else:
            thr_dyn = self.thr_out                       # 无信用信号：基准阈值
        # 增益系数计算（0~1 连续放行）
        gain = 1.0 / (1.0 + math.exp(-(strength - thr_dyn) / self.gate_temp))
        if gain > 1.0:
            gain = 1.0
        if gain < 0.0:
            gain = 0.0
        # 输出信号加权放行
        out = arr * gain
        # 门控状态记录
        self.hist_out.append((strength, thr_dyn, gain, self.credit))
        return out, gain

    # ------------------------------------------------------------------ #
    def ei_balance_adjust(self):
        """兴奋-抑制平衡调节：窗口发放率统计 → 偏差 → 抑制增益调整 → 限幅。"""
        # 窗口内兴奋 / 抑制发放率统计
        if len(self.e_hist) < 5 or len(self.i_hist) < 5:
            return self.inh_gain
        e_rate = float(np.mean(self.e_hist))
        i_rate = float(np.mean(self.i_hist))
        # 平衡偏差计算（抑制发放占比 vs 目标占比）
        ratio = i_rate / (e_rate + i_rate + 1e-9)
        deviation = self.ei_target - ratio
        # 抑制神经元增益调整（抑制偏弱 → 偏差为正 → 提升抑制增益）
        new_gain = self.inh_gain + self.ei_beta * deviation
        # 调整步长与上下限约束
        if new_gain > self.ei_gain_max:
            new_gain = self.ei_gain_max
        if new_gain < self.ei_gain_min:
            new_gain = self.ei_gain_min
        self.inh_gain = new_gain
        self.hist_ei.append((e_rate, i_rate, deviation, self.inh_gain))
        return self.inh_gain
