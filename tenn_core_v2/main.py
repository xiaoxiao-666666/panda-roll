# -*- coding: utf-8 -*-
"""
main.py —— 主入口与完整运行示例

运行示例（脚手架只做输入注入 / 数据采集 / 打印，绝不干预神经元与突触内部
动力学状态）：
    前 30 步：两个对象事件（A / B）交替输入感知层；
    中 40 步：无输入静默（测试表征自持与身份保持）；
    后 30 步：静默延续，自主重放触发（静默 + 能量 + 冷却三条件）并巩固；
    全程 100 步连续运行，每步记录脉冲 / 膜电位 / 权重 / 集群状态。

可观测扰动校验（需求 14）：
    代码内预留扰动点 perturb_recurrent()：在第 50 步人为小幅削弱 30% 的
    L1→L1 自环突触权重（×0.75）。对比基线运行与扰动运行的脉冲行为、表征
    自持时长、权重变化量 —— 网络对内部状态修改必须产生可观测的对应改变，
    证明状态是真实耦合的（禁止验证台式免疫）。

运行：
    python main.py
"""

import math
import sys

import numpy as np

# Windows 控制台 UTF-8 输出保护（失败时静默回退，不影响模型推演）
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

import topology as topo_mod
from neuron import LIFNeuron
from topology import NetworkTopology
from signal_flow import SignalFlow
from plasticity import PlasticityEngine
from replay import ReplayEngine
from gating import GatingSystem
from representation import RepresentationManager
from pathway import PathwayScheduler

# ===================================================================== #
# 全局配置：所有核心参数显式定义（物理含义 | 单位 | 基准 | 合理范围）
# ===================================================================== #
PARAMS = {
    'seed': 20261209,
    # ---- 神经元（三态 LIF） ----
    'tau_m': 35.0, 'tau_inh': 6.0, 'tau_quiet': 200.0,
    'hetero_tau': 0.2, 'hetero_thr': 3.0,
    'v_leak': -70.0, 'v_thr0': -52.0, 'v_reset': -65.0, 'e_inh': -75.0,
    'refrac_dur': 1, 'tau_trace': 20.0, 'theta_step': 0.01,
    'target_rate': 0.05, 'rate_window': 100, 'rate_deadband': 0.01,
    'saturation_rate': 0.25, 'saturation_step_mult': 2.0, 'min_homeo_samples': 10,
    'v_min': -90.0, 'v_max': 30.0, 'g_inh_max': 6.0, 'trace_max': 2.0,
    'theta_min': -60.0, 'theta_max': -40.0,
    'delta_quiet_exc': 6.0, 'jump_quiet_exc': 3.0, 'offset_ratio': 1.2,
    'offset_margin': 1.0, 'offset_gain': 0.8, 'g_quiet_thr': 0.5,
    'hyst_margin': 2.0, 'g_coexist_max': 2.5, 'exc_hold_v': 2.0, 'exc_hold_steps': 8,
    'trace_inc': 0.2, 'trace_post_mod': 1.1, 'trace_post_add': 0.05,
    # ---- 拓扑 ----
    'layer_sizes': [48, 64, 32, 24, 32, 12],
    'e_ratios': [1.0, 0.8, 0.8, 1.0, 0.8, 1.0],
    'conn_prob': {(0, 1): 0.8, (1, 1): 0.2, (1, 2): 0.5, (2, 1): 0.3, (2, 2): 0.2,
                  (1, 3): 0.5, (3, 5): 0.6, (1, 5): 0.5, (1, 4): 0.3, (4, 4): 0.1,
                  (4, 2): 0.2},
    'conn_delay': {(0, 1): 1, (1, 1): 1, (1, 2): 2, (2, 1): 2, (2, 2): 1,
                   (1, 3): 1, (3, 5): 1, (1, 5): 2, (1, 4): 1, (4, 4): 1, (4, 2): 2},
    'w_range': {(0, 1): (0.9, 1.0), (1, 1): (0.5, 0.9), (1, 2): (0.7, 1.0),
                (2, 1): (0.3, 0.6), (2, 2): (0.2, 0.4), (1, 3): (0.6, 0.9),
                (3, 5): (0.9, 1.0), (1, 5): (0.6, 0.9), (1, 4): (0.2, 0.5),
                (4, 4): (0.1, 0.25), (4, 2): (0.2, 0.4)},
    'grow_thresh': 0.5, 'grow_temp': 0.08, 'grow_w_lo': 0.05, 'grow_w_hi': 0.15,
    'i_weight_scale': 0.05,
    'sub_couple_dist': 24, 'max_total_conn': 6000, 'min_in_conn': 2, 'min_out_conn': 1,
    'prune_thresh': 0.05, 'prune_silent_limit': 200, 'prune_weak_grace': 60,
    'grow_mask': [(1, 1), (4, 4)],
    # ---- 信号流 ----
    'input_gain': 16.0, 'rate_min': 0.25, 'rate_max': 0.95, 'k_half': 0.5,
    'spatial_sigma': 13.0,
    'neighbor_p': 0.25, 'max_dup': 2,
    'sustain_noise_rate': 0.25, 'sustain_noise_amp': 1.2,
    'sustain_floor': 0.02, 'sustain_ceiling': 0.5, 'tau_sustain': 60.0,
    'alpha_max': 0.45, 'k_norm': 0.1, 'g_max_fusion': 1.5, 'k_gain': 5.0,
    'max_drive': 30.0, 'silence_onset': 2,
    'scaling_period': 20, 'homeo_period': 10, 'ei_period': 10,
    'grow_period': 10, 'prune_period': 20,
    # ---- 可塑性 ----
    'a_plus': 0.01, 'a_minus': 0.012, 'tau_plus': 20.0, 'tau_minus': 20.0,
    'lr_stdp': 0.5, 'w_e_max': 1.0, 'w_e_min': 0.001, 'w_i_max': -0.02, 'w_i_min': -1.0,
    'tau_e': 30.0, 'trace_inc_p': 0.2, 'post_mod': 1.1, 'post_add': 0.05,
    'trace_max_p': 2.0, 'stdp_window': 12, 'trace_floor': 0.01,
    'mod_gate_thresh': 0.35, 'consolidate_lr': 0.03, 'local_radius': 24,
    'target_total': 3.0, 'beta_scaling': 0.02, 'scale_min': 0.5, 'scale_max': 1.5,
    # ---- 重放 ----
    'replay_min_silence': 42, 'replay_energy_thresh': 5.0, 'replay_cooldown': 20,
    'replay_len': 12, 'replay_strength': 1.0, 'amp_min': 0.3, 'amp_max': 1.5,
    'w_energy': 0.6, 'w_rel': 0.4, 'min_event_age': 30, 'max_event_age': 120,
    'energy_norm': 12.0, 'cons_mult': 0.12, 'replay_trace_tau': 15.0,
    'replay_trace_inc': 0.3, 'recent_window': 5, 'replay_cons_lr': 0.02,
    # ---- 门控 ----
    'gate_temp': 0.08, 'thr_in': 0.25, 'thr_rep': 0.08, 'thr_replay': 0.2, 'thr_out': 0.25,
    'k_activity': 1.5, 'k_stability': 0.6, 'k_load': 1.2, 'k_imbalance': 1.0,
    'ei_window': 50, 'ei_target': 0.22, 'ei_beta': 0.03,
    'ei_gain_min': 0.5, 'ei_gain_max': 2.0,
    # ---- 表征 ----
    'l1_window_len': 20, 'sync_thresh': 0.3, 'recruit_thresh': 0.15,
    'boundary_thresh': 0.1, 'recruit_radius': 10, 'merge_thresh': 0.5,
    'min_cluster_size': 3, 'isi_bin': 5.0, 'drift_thresh': 0.7, 'fail_thresh': 0.45,
    'match_thresh': 0.75, 'weak_thresh': 0.5, 'sharpen_step': 0.02, 'theta_floor': -58.0,
    # ---- 通路 ----
    'T_comp': 1.5, 'cross_inh': 0.12, 'base_mix': 0.4, 'p_floor': 0.02, 'p_ceil': 0.9,
    'release_base': 0.75,
    'inhibit_p_thresh': 0.05, 'suspend_dur': 5, 'demote_factor': 0.5,
    'max_concurrent': 4, 'slot_width': 3, 'overlap_thresh': 0.4, 'stagger_min': 0.4,
    'p_rel_base': 1.2, 'v_half': -52.0, 'k_v': 6.0, 'p_rel_min': 0.05, 'p_rel_max': 0.95,
    'credit_boost': 0.5,
}

# 运行脚本参数
N_STEPS = 100          # 总步数（≥100）
INPUT_END = 30         # 前 30 步有感知输入
SILENT_END = 70        # 中 40 步无输入（自持测试）
CREDIT_STEP = 55       # 环境二元信用信号注入步
PERTURB_STEP = 50      # 扰动点（可观测扰动校验）
PERTURB_FRACTION = 0.3 # 扰动突触占比
PERTURB_FACTOR = 0.75  # 扰动倍率（小幅削弱）

# 感知事件（对象 A / B）
EVENTS = [
    {'position': 0.25, 'intensity': 0.9, 'onset': 0, 'duration': 15},
    {'position': 0.75, 'intensity': 0.8, 'onset': 15, 'duration': 15},
]


# ===================================================================== #
def build_network(seed=None):
    """模型全模块初始化：拓扑 → 神经元 → 五大引擎 → 信号流（全部真实耦合）。"""
    cfg = dict(PARAMS)
    if seed is not None:
        cfg['seed'] = int(seed)
    rng = np.random.default_rng(cfg['seed'])
    topo = NetworkTopology(cfg, rng)
    # 神经元参数异质性（初始化多样性：膜时间常数 ±20%、阈值 ±3 mV，去同步化）
    hetero_tau = float(cfg.get('hetero_tau', 0.2))
    hetero_thr = float(cfg.get('hetero_thr', 3.0))
    # 分层时间常数：深层（L2-L5）用长积分窗口跨 L1 的 E-I 振荡爆发累积
    # （皮层分级动力学：高层整合低层爆发包络）
    layer_tau_mult = {0: 1.0, 1: 1.0, 2: 2.0, 3: 2.0, 4: 2.0, 5: 2.0}
    # 分层初始阈值偏置：深层整合器阈值略低（初始配置，稳态阈值仍由自适应调节）
    layer_thr_shift = {0: 0.0, 1: 0.0, 2: -4.0, 3: -4.0, 4: -4.0, 5: -6.0}
    neurons = []
    for i in range(topo.total_neurons):
        lay = topo.neuron_layer(i)
        pn = dict(cfg)
        pn['tau_m'] = cfg['tau_m'] * layer_tau_mult[lay] * float(rng.uniform(1.0 - hetero_tau, 1.0 + hetero_tau))
        pn['v_thr0'] = cfg['v_thr0'] + layer_thr_shift[lay] + float(rng.uniform(-hetero_thr, hetero_thr))
        neurons.append(LIFNeuron(i, lay, topo.neuron_types[i], pn))
    plasticity = PlasticityEngine(topo, neurons, cfg, rng)
    replay = ReplayEngine(topo, neurons, cfg, rng)
    gating = GatingSystem(cfg, rng)
    repr_mgr = RepresentationManager(topo, neurons, cfg, rng)
    scheduler = PathwayScheduler(topo, cfg, rng)
    flow = SignalFlow(topo, neurons, plasticity, replay, gating, repr_mgr, scheduler, cfg, rng)
    return {'cfg': cfg, 'rng': rng, 'topo': topo, 'neurons': neurons,
            'plasticity': plasticity, 'replay': replay, 'gating': gating,
            'repr': repr_mgr, 'scheduler': scheduler, 'flow': flow}


def step_once(net):
    """单步运行接口（脚手架包装：只调用信号流单步）。"""
    net['flow'].forward_step()
    return net['flow'].records[-1] if net['flow'].records else None


def snapshot_weights(net):
    """突触权重快照（观测用）。"""
    return [s.w for s in net['topo'].iter_synapses()]


def perturb_recurrent(net, fraction=PERTURB_FRACTION, factor=PERTURB_FACTOR):
    """可观测扰动点：小幅削弱部分 L1→L1 自环突触权重（真实回写，无任何豁免）。"""
    syns = [s for s in net['topo'].iter_synapses()
            if s.from_layer == topo_mod.L1 and s.to_layer == topo_mod.L1]
    if not syns:
        return 0
    n = max(1, int(len(syns) * fraction))
    chosen = net['rng'].choice(np.arange(len(syns)), size=min(n, len(syns)), replace=False)
    for idx in chosen:
        syns[int(idx)].w *= factor
    return len(chosen)


def run_network(net, n_steps, events, credit_step=None, perturb=None):
    """连续运行接口：注入事件编码 → 逐步推进 → 信用 / 扰动注入 → 全程观测。"""
    flow = net['flow']
    flow.encode_input(events, duration=n_steps)
    w0 = snapshot_weights(net)
    n_perturbed = 0
    for t in range(int(n_steps)):
        # 扰动注入（需求 14：扰动点，运行时序循环读取被改权重）
        if perturb is not None and t == perturb.get('step', -1):
            n_perturbed = perturb_recurrent(net, perturb.get('fraction', PERTURB_FRACTION),
                                            perturb.get('factor', PERTURB_FACTOR))
        flow.forward_step()
        # 环境层二元成败信用信号注入（仅门控可用，不触碰核心权重）
        if credit_step is not None and t == credit_step:
            net['gating'].set_credit(1)
            net['scheduler'].set_credit(1)
    w1 = snapshot_weights(net)
    return {'w0': w0, 'w1': w1, 'n_perturbed': n_perturbed}


def compute_metrics(net, run):
    """运行结束后统计：发放率 / 自持时长 / 权重变化量 / 重放触发次数。"""
    flow = net['flow']
    cfg = net['cfg']
    recs = flow.records
    # ---- 各阶段层发放率 ----
    phases = {'输入期(0-29)': (0, 30), '静默期(30-69)': (30, 70), '重放期(70-99)': (70, 100)}
    rates = {}
    for ph, (a, b) in phases.items():
        rows = [r for r in recs if a <= r['t'] < b]
        for l in range(6):
            if rows:
                v = float(np.mean([r['counts'][l] for r in rows])) / flow.topo.layer_size[l]
            else:
                v = 0.0
            rates.setdefault(l, {})[ph] = v
    # ---- 表征自持时长：静默期内 L1 活性 ≥ 地板的最长连续块 ----
    sus = 0
    cur = 0
    for r in recs:
        if 30 <= r['t'] < 70:
            if r['l1_rate'] >= cfg['sustain_floor']:
                cur += 1
                if cur > sus:
                    sus = cur
            else:
                cur = 0
    # ---- 权重变化量 ----
    w0 = run['w0']
    w1 = run['w1']
    deltas = [abs(a - b) for a, b in zip(w0, w1)]
    n_changed = sum(1 for d in deltas if d > 1e-9)
    mean_dw = float(np.mean(deltas)) if deltas else 0.0
    max_dw = float(np.max(deltas)) if deltas else 0.0
    # ---- 重放触发次数 / 集群 / 身份决策 ----
    decisions = {}
    for _t, _cid, dec, _sim in net['repr'].decisions:
        decisions[dec] = decisions.get(dec, 0) + 1
    return {
        'rates': rates,
        'sustain_steps': sus,
        'n_changed': n_changed,
        'mean_dw': mean_dw,
        'max_dw': max_dw,
        'replay_count': net['replay'].replay_count,
        'n_clusters': len(net['repr'].clusters),
        'n_bindings': len(net['repr'].bindings),
        'decisions': decisions,
        'n_synapses_0': len(w0),
        'n_synapses_1': len(w1),
        'n_perturbed': run['n_perturbed'],
        'inh_gain': net['gating'].inh_gain,
    }


def print_metrics(title, m):
    """观测打印（脚手架：只读，不修改任何模型状态）。"""
    print('=' * 72)
    print('■ %s' % title)
    print('=' * 72)
    print('  [脉冲发放率（1/步，相对层规模）]')
    for l in range(6):
        row = m['rates'][l]
        print('    %s  %s | 输入期 %.4f | 静默期 %.4f | 重放期 %.4f'
              % (topo_mod.LAYER_NAMES[l], 'L%d' % l,
                 row['输入期(0-29)'], row['静默期(30-69)'], row['重放期(70-99)']))
    print('  [表征自持时长] 静默期(30-69)内 L1 活性 ≥ 地板的最长连续块 = %d 步' % m['sustain_steps'])
    print('  [权重变化量]   变更突触 %d 条 | 平均 |Δw| = %.5f | 最大 |Δw| = %.5f'
          % (m['n_changed'], m['mean_dw'], m['max_dw']))
    print('  [重放触发次数] %d 次' % m['replay_count'])
    print('  [对象集群] 集群 %d 个 | 身份绑定 %d 个 | 跨时间匹配决策 %s'
          % (m['n_clusters'], m['n_bindings'], m['decisions'] or '{}'))
    print('  [突触规模] 初始 %d → 结束 %d | [E-I 抑制增益] %.3f | [扰动突触] %d 条'
          % (m['n_synapses_0'], m['n_synapses_1'], m['inh_gain'], m['n_perturbed']))


def main():
    """主入口：基线运行 + 扰动运行，输出可验证结果。"""
    print('#' * 72)
    print('# TENN CORE V2 —— 纯类脑脉冲神经网络核心工程')
    print('# 纯 Python 标准库 + NumPy 原生实现；主链全部为同类脉冲神经元')
    print('# 运行脚本：%d 步（输入 30 / 静默 40 / 重放 30）' % N_STEPS)
    print('#' * 72)

    # ---------- 场景 1：基线运行（无扰动） ----------
    net_base = build_network(seed=PARAMS['seed'])
    run_base = run_network(net_base, N_STEPS, EVENTS, credit_step=CREDIT_STEP)
    m_base = compute_metrics(net_base, run_base)
    print_metrics('场景 1 · 基线运行（无扰动）', m_base)

    # ---------- 场景 2：扰动运行（第 50 步削弱 30% L1 自环 ×0.75） ----------
    net_pert = build_network(seed=PARAMS['seed'])
    run_pert = run_network(net_pert, N_STEPS, EVENTS, credit_step=CREDIT_STEP,
                           perturb={'step': PERTURB_STEP, 'fraction': PERTURB_FRACTION,
                                    'factor': PERTURB_FACTOR})
    m_pert = compute_metrics(net_pert, run_pert)
    print_metrics('场景 2 · 扰动运行（第 %d 步削弱 %.0f%% L1→L1 权重 ×%.2f）'
                  % (PERTURB_STEP, PERTURB_FRACTION * 100, PERTURB_FACTOR), m_pert)

    # ---------- 可观测扰动校验（需求 14：网络不得对内部修改免疫） ----------
    print('=' * 72)
    print('■ 可观测扰动校验（基线 vs 扰动，多观测面）')
    print('=' * 72)
    l1_size = net_base['topo'].layer_size[1]

    def phase_rate(recs, a, b, layer):
        rows = [r for r in recs if a <= r['t'] < b]
        if not rows:
            return 0.0
        return float(np.mean([r['counts'][layer] for r in rows])) / net_base['topo'].layer_size[layer]

    def phase_meanv(recs, a, b):
        rows = [r for r in recs if a <= r['t'] < b]
        if not rows:
            return 0.0
        return float(np.mean([r['mean_v_l1'] for r in rows]))

    recs_b = net_base['flow'].records
    recs_p = net_pert['flow'].records
    r_b = phase_rate(recs_b, PERTURB_STEP, 70, 1)   # 扰动后 20 步 L1 发放率
    r_p = phase_rate(recs_p, PERTURB_STEP, 70, 1)
    v_b = phase_meanv(recs_b, PERTURB_STEP, 70)     # 扰动后 20 步 L1 平均膜电位
    v_p = phase_meanv(recs_p, PERTURB_STEP, 70)
    rb_b = m_base['rates'][1]['重放期(70-99)']      # 重放期 L1 发放率
    rb_p = m_pert['rates'][1]['重放期(70-99)']
    print('  L1 扰动后发放率(50-69)：基线 %.4f | 扰动 %.4f | 变化 %+.2f%%'
          % (r_b, r_p, 100.0 * (r_p - r_b) / max(r_b, 1e-9)))
    print('  L1 扰动后膜电位(50-69)：基线 %.2f mV | 扰动 %.2f mV | 变化 %+.2f mV'
          % (v_b, v_p, v_p - v_b))
    print('  L1 重放期发放率(70-99)：基线 %.4f | 扰动 %.4f'
          % (rb_b, rb_p))
    print('  L1 表征自持时长：基线 %d 步 | 扰动 %d 步'
          % (m_base['sustain_steps'], m_pert['sustain_steps']))
    print('  权重变化量：基线 平均|Δw| %.5f | 扰动 平均|Δw| %.5f'
          % (m_base['mean_dw'], m_pert['mean_dw']))
    print('  重放触发：基线 %d 次 | 扰动 %d 次'
          % (m_base['replay_count'], m_pert['replay_count']))
    sensitive = (abs(r_b - r_p) > 1e-4) or (abs(v_b - v_p) > 0.05) or (abs(rb_b - rb_p) > 1e-4)
    print('  → 结论：网络对内部突触状态修改%s（可观测改变）'
          % ('敏感' if sensitive else '免疫（不合格）'))

    # ---------- 重放溯源戳记打印 ----------
    print('=' * 72)
    print('■ 自主重放溯源戳记（事件 ID / 能量 / 时间戳 / 关联度 / 优先级）')
    print('=' * 72)
    if net_base['replay'].segments:
        for seg in net_base['replay'].segments:
            print('  event_id=%d | energy=%.2f | source_t=%d | stamp_t=%d | '
                  'relevance=%.3f | priority=%.3f | pattern_size=%d'
                  % (seg['event_id'], seg['energy'], seg['source_t'], seg['stamp_t'],
                     seg['relevance'], seg['priority'], len(seg['pattern'])))
    else:
        print('  （本次运行未触发重放：检查静默/能量/冷却三条件）')

    # ---------- 每步状态摘要（前 10 步 + 重放窗口 + 末 5 步） ----------
    print('=' * 72)
    print('■ 每步状态摘要（脉冲计数 / L1 发放率 / L1 平均膜电位 / 突触数 / 集群数）')
    print('=' * 72)
    recs = net_base['flow'].records
    show = list(range(0, 10)) + list(range(65, 100, 5))
    for r in recs:
        if r['t'] in show:
            print('  t=%3d | 脉冲(L0..L5)=%s | L1率=%.3f | L1平均V=%.1f mV | 突触=%d | 集群=%d%s'
                  % (r['t'], str(r['counts']), r['l1_rate'], r['mean_v_l1'],
                     r['n_synapses'], r['n_clusters'],
                     ' | [重放中]' if r['replay_active'] else ''))


if __name__ == '__main__':
    main()
