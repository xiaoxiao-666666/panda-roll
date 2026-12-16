# -*- coding: utf-8 -*-
"""
base_memory.py —— 冻结保留已验证记忆基座（底座，不是成品）

职责：
    把 ./tenn_core_v2/ 中已验证成功的纯自生长脉冲记忆基座以「冻结」方式
    载入完整模型：不改写基座任何动力学，只通过别名加载器把基座模块载入
    独立命名空间，并按基座已验证的构建配方（异质性、分层时间常数、分层
    阈值偏置）以扩展规模重建实例。

本文件不是什么：
    - 不是普通缓存 / 字典记忆：真实状态全部在基座神经元、突触、引擎对象里；
    - 不是把基座重写为 LIF / RNN / 统计记忆模块的替代品；
    - 不是只返回日志的包装：下列「真实状态」会被上层（概念/工作记忆/推理/
      注意/输出）逐拍读取并反向注入事件。

基座向完整模型提供的真实状态（接口表）：
    1) neurons[t]: LIFNeuron 三态状态（v_exc/v_quiet/g_inh/trace/theta/refrac/spike）
    2) topo: 突触账本（w/delay/stype/silent_count/queue）+ 生长/修剪真实回写
    3) flow.records[t]: 每步层脉冲计数 / L1 发放率 / 平均膜电位（日志，只读）
    4) repr.clusters / repr.bindings: 脉冲群体集群与身份编码（真实状态 + 账本）
    5) replay.segments / event_buffer: 真实归档事件片段与溯源戳记
    6) gating.inh_gain / 四门增益历史: 门控真实状态
    7) scheduler.pathways: 通路概率 / 挂起 / 资源份额真实状态
    8) plasticity.traces / 突触权重: 学习状态，下一拍被网络读取

事件注入接口（上层 → 基座，走已验证通路）：
    step_inject(t, l0_map, intensity_total)：把感知事件与内生事件写入
    flow.input_schedule[t] / active_intensity[t]，基座 forward_step 下一拍
    按原有输入门与延迟队列真实消费。

✅ 保留（台账 A-01~A-03 / B-01~B-03 / C-01~C-02 / D-01~D-03 / E-01~E-04 /
    F-01~F-05 / G-01~G-03 / H-01~H-04，见 tenn_core_v2/EXPERIMENT_BASIS.md）
"""

import os
import sys
import types

import numpy as np

# ------------------------------------------------------------------ #
# 基座模块别名加载：冻结文件不动，仅替换跨模块 import 目标名后载入
# 独立命名空间（base_*），避免与完整模型同名模块（gating/pathway/...）冲突
# ------------------------------------------------------------------ #
_BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         '..', 'tenn_core_v2'))
_ALIASES = [
    ('import topology as topo_mod', 'import base_topology as topo_mod'),
    ('import topology', 'import base_topology'),
]


def _load_base_module(name, fname):
    """按冻结源文件载入基座模块（磁盘文件不被修改）。"""
    path = os.path.join(_BASE_DIR, fname)
    with open(path, 'r', encoding='utf-8') as fh:
        src = fh.read()
    for old, new in _ALIASES:
        src = src.replace(old, new)
    mod = types.ModuleType(name)
    mod.__file__ = path
    sys.modules[name] = mod
    exec(compile(src, path, 'exec'), mod.__dict__)
    return mod


base_topology = _load_base_module('base_topology', 'topology.py')
base_neuron = _load_base_module('base_neuron', 'neuron.py')
base_gating = _load_base_module('base_gating', 'gating.py')
base_plasticity = _load_base_module('base_plasticity', 'plasticity.py')
base_representation = _load_base_module('base_representation', 'representation.py')
base_pathway = _load_base_module('base_pathway', 'pathway.py')
base_replay = _load_base_module('base_replay', 'replay.py')
base_signal_flow = _load_base_module('base_signal_flow', 'signal_flow.py')

LIFNeuron = base_neuron.LIFNeuron
NetworkTopology = base_topology.NetworkTopology
PlasticityEngine = base_plasticity.PlasticityEngine
ReplayEngine = base_replay.ReplayEngine
GatingSystem = base_gating.GatingSystem
RepresentationManager = base_representation.RepresentationManager
PathwayScheduler = base_pathway.PathwayScheduler
SignalFlow = base_signal_flow.SignalFlow

# ------------------------------------------------------------------ #
# 冻结的基座已验证参数（与 tenn_core_v2/main.py PARAMS 逐项一致）
# ------------------------------------------------------------------ #
BASE_PARAMS = {
    'seed': 20261209,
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
    'layer_sizes': [88, 96, 48, 24, 32, 12],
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
    'sub_couple_dist': 24, 'max_total_conn': 20000, 'min_in_conn': 2, 'min_out_conn': 1,
    'prune_thresh': 0.05, 'prune_silent_limit': 200, 'prune_weak_grace': 60,
    'grow_mask': [(1, 1), (4, 4), (2, 1)],   # (2,1)=判别维→绑定层反向募集
    'recruit_gain': 1.0,
    'input_gain': 16.0, 'rate_min': 0.25, 'rate_max': 0.95, 'k_half': 0.5,
    'spatial_sigma': 13.0,
    'neighbor_p': 0.25, 'max_dup': 2,
    'sustain_noise_rate': 0.25, 'sustain_noise_amp': 1.2,
    'sustain_floor': 0.02, 'sustain_ceiling': 0.5, 'tau_sustain': 60.0,
    'alpha_max': 0.45, 'k_norm': 0.1, 'g_max_fusion': 1.5, 'k_gain': 5.0,
    'max_drive': 30.0, 'silence_onset': 2,
    'scaling_period': 20, 'homeo_period': 10, 'ei_period': 10,
    'grow_period': 10, 'prune_period': 20,
    'a_plus': 0.01, 'a_minus': 0.012, 'tau_plus': 20.0, 'tau_minus': 20.0,
    'lr_stdp': 0.5, 'w_e_max': 1.0, 'w_e_min': 0.001, 'w_i_max': -0.02, 'w_i_min': -1.0,
    'tau_e': 30.0, 'trace_inc_p': 0.2, 'post_mod': 1.1, 'post_add': 0.05,
    'trace_max_p': 2.0, 'stdp_window': 12, 'trace_floor': 0.01,
    'mod_gate_thresh': 0.35, 'consolidate_lr': 0.03, 'local_radius': 24,
    'target_total': 3.0, 'beta_scaling': 0.02, 'scale_min': 0.5, 'scale_max': 1.5,
    'replay_min_silence': 42, 'replay_energy_thresh': 5.0, 'replay_cooldown': 20,
    'replay_len': 12, 'replay_strength': 1.0, 'amp_min': 0.3, 'amp_max': 1.5,
    'w_energy': 0.6, 'w_rel': 0.4, 'min_event_age': 30, 'max_event_age': 120,
    'energy_norm': 12.0, 'cons_mult': 0.12, 'replay_trace_tau': 15.0,
    'replay_trace_inc': 0.3, 'recent_window': 5, 'replay_cons_lr': 0.02,
    'gate_temp': 0.08, 'thr_in': 0.25, 'thr_rep': 0.08, 'thr_replay': 0.2, 'thr_out': 0.25,
    'k_activity': 1.5, 'k_stability': 0.6, 'k_load': 1.2, 'k_imbalance': 1.0,
    'ei_window': 50, 'ei_target': 0.22, 'ei_beta': 0.03,
    'ei_gain_min': 0.5, 'ei_gain_max': 2.0,
    'l1_window_len': 20, 'sync_thresh': 0.3, 'recruit_thresh': 0.15,
    'boundary_thresh': 0.1, 'recruit_radius': 10, 'merge_thresh': 0.5,
    'min_cluster_size': 3, 'isi_bin': 5.0, 'drift_thresh': 0.7, 'fail_thresh': 0.45,
    'match_thresh': 0.75, 'weak_thresh': 0.5, 'sharpen_step': 0.02, 'theta_floor': -58.0,
    'T_comp': 1.5, 'cross_inh': 0.12, 'base_mix': 0.4, 'p_floor': 0.02, 'p_ceil': 0.9,
    'release_base': 0.75,
    'inhibit_p_thresh': 0.05, 'suspend_dur': 5, 'demote_factor': 0.5,
    'max_concurrent': 4, 'slot_width': 3, 'overlap_thresh': 0.4, 'stagger_min': 0.4,
    'p_rel_base': 1.2, 'v_half': -52.0, 'k_v': 6.0, 'p_rel_min': 0.05, 'p_rel_max': 0.95,
    'credit_boost': 0.5,
}


class BaseMemoryCore:
    """冻结基座实例：按基座已验证配方构建（规模扩展不改配方）。"""

    def __init__(self, overrides=None, seed=None):
        cfg = dict(BASE_PARAMS)
        if overrides:
            cfg.update(overrides)
        if seed is not None:
            cfg['seed'] = int(seed)
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg['seed'])
        self.topo = NetworkTopology(cfg, self.rng)
        # —— 与基座 build_network 完全一致的构建配方（冻结保留） ——
        hetero_tau = float(cfg.get('hetero_tau', 0.2))
        hetero_thr = float(cfg.get('hetero_thr', 3.0))
        layer_tau_mult = {0: 1.0, 1: 1.0, 2: 2.0, 3: 2.0, 4: 2.0, 5: 2.0}
        layer_thr_shift = {0: 0.0, 1: 0.0, 2: -4.0, 3: -4.0, 4: -4.0, 5: -6.0}
        neurons = []
        for i in range(self.topo.total_neurons):
            lay = self.topo.neuron_layer(i)
            pn = dict(cfg)
            pn['tau_m'] = cfg['tau_m'] * layer_tau_mult[lay] * \
                float(self.rng.uniform(1.0 - hetero_tau, 1.0 + hetero_tau))
            pn['v_thr0'] = cfg['v_thr0'] + layer_thr_shift[lay] + \
                float(self.rng.uniform(-hetero_thr, hetero_thr))
            neurons.append(LIFNeuron(i, lay, self.topo.neuron_types[i], pn))
        self.neurons = neurons
        self.plasticity = PlasticityEngine(self.topo, neurons, cfg, self.rng)
        self.replay = ReplayEngine(self.topo, neurons, cfg, self.rng)
        self.gating = GatingSystem(cfg, self.rng)
        self.repr = RepresentationManager(self.topo, neurons, cfg, self.rng)
        self.scheduler = PathwayScheduler(self.topo, cfg, self.rng)
        self.flow = SignalFlow(self.topo, neurons, self.plasticity, self.replay,
                               self.gating, self.repr, self.scheduler, cfg, self.rng)
        self.t = 0

    # ------------------------------------------------------------------ #
    def step_inject(self, t, l0_map, intensity_total=0.0):
        """事件注入接口：上层把感知/内生事件写入基座输入调度（下一拍真实消费）。"""
        self.flow.input_schedule[int(t)] = {int(k): int(v) for k, v in l0_map.items()}
        self.flow.active_intensity[int(t)] = float(intensity_total)

    def forward(self):
        """推进基座一拍（真实动力学，全链路）。"""
        self.flow.forward_step()
        self.t += 1

    # ------------------------------------------------------------------ #
    # 真实状态访问器（上层逐拍读取）
    # ------------------------------------------------------------------ #
    def layer_ids(self, layer):
        return self.topo.layer_ids(layer)

    def l1_fired_last(self):
        return set(self.flow.layer_fire_sets.get(1, []))

    def l2_fired_last(self):
        return set(self.flow.layer_fire_sets.get(2, []))

    def l5_fired_last(self):
        return set(self.flow.layer_fire_sets.get(5, []))

    def neuron_activity(self, ids, window=5):
        """近窗内指定神经元群的发放占比（真实发放史）。"""
        if not ids:
            return 0.0
        n = 0
        for i in ids:
            if self.t - self.neurons[i].last_spike_step <= window:
                n += 1
        return n / float(len(ids))

    def clusters(self):
        return self.repr.clusters

    def bindings(self):
        return self.repr.bindings

    def replay_segments(self):
        return self.replay.segments

    def event_buffer(self):
        return list(self.replay.event_buffer)

    def core_gate_gains(self):
        return {
            'inh_gain': self.gating.inh_gain,
            'replay_gain': self.gating.current_replay_gain,
            'credit': self.gating.credit,
        }

    def pathway_snapshot(self):
        return [(pw.name, round(pw.prob, 4), pw.boosted, pw.inhibit_until)
                for pw in self.scheduler.pathways]

    def synapse_count(self):
        return self.topo.total_connections()

    def weight_snapshot(self):
        return [s.w for s in self.topo.iter_synapses()]

    # ------------------------------------------------------------------ #
    def binding_reach(self, target_layer=2):
        """绑定层→判别层可达覆盖率（只读验证钩子，#606 模块一 V1 指标）。

        对每个绑定簇：从簇成员出发沿 out_conns BFS，统计可达 target_layer
        神经元占该层比例；返回各簇覆盖率均值（0~1）。无簇时返回 0.0。"""
        if not self.repr.clusters:
            return 0.0
        target_ids = set(self.topo.layer_ids(target_layer))
        covers = []
        for rec in self.repr.clusters.values():
            frontier = set(rec['members'])
            seen = set(frontier)
            reach = set()
            while frontier:
                nid = frontier.pop()
                for s in self.topo.out_conns[nid]:
                    if s.post in seen:
                        continue
                    seen.add(s.post)
                    if s.post in target_ids:
                        reach.add(s.post)
                    else:
                        frontier.add(s.post)
            if target_ids:
                covers.append(len(reach) / float(len(target_ids)))
        return sum(covers) / float(len(covers)) if covers else 0.0
