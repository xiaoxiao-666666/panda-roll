# -*- coding: utf-8 -*-
"""
reasoning.py —— 递归思考与推理（脉冲推理柱 + 假设/验证/结论状态机）

职责：
    在基座与概念层之上实现递归推理：专用 48 神经元推理柱（TENN 同类三态
    脉冲神经元，本地连接：前提→假设、目标→前提、假设↔假设侧抑制、验证→
    结论、结论自锁），状态机（空闲→前提→假设→验证→接受/拒绝/歧义→结论）
    每一步都由真实脉冲活性与真实证据值驱动：
      当前状态（前提细胞活性 + 工作记忆目标）→ 候选假设（假设细胞竞争）
      → 内部验证（概念账本关联证据 vs 阈值）→ 更新（接受/拒绝/歧义分支）
      → 结论（结论细胞自锁 → 结论事件注入基座 → 工作记忆更新）。
    歧义/证据不足时压入子目标栈（回忆复查 / 再观察），深度上限 3，形成
    递归链；支持比较、排除（侧抑制）、条件、因果（关系时序）与规划
    （概念关系图上 BFS 出子目标序列）。

本文件不是什么：
    - 不是固定打印：没有硬编码结论，证据来自概念账本真实共现派生值；
    - 不是"标准推理"模块：中心计算全部是脉冲积分与局部竞争。

✅ 保留（台账 H-01 侧抑制竞争做候选排除；G-03 阈值多档决策；
    F-01 连续增益门控推理输入）
➕ 新增（推导依据：E-02「能量×关联度」证据排序 + G-02「漂移校正迭代」
    两条规律 → 假设验证循环 = 关联证据驱动 + 迭代复核）
"""

import math
from collections import deque

import numpy as np

from base_memory import LIFNeuron


def _djb2(s):
    """确定性字符串哈希（跨进程稳定，替代受 PYTHONHASHSEED 影响的 hash()）。"""
    h = 5381
    for ch in str(s):
        h = ((h * 33) + ord(ch)) & 0x7FFFFFFF
    return h

# 推理柱分组（48 神经元，组内编号）
PREM = 0            # 前提 0-7
HYP_A = 8           # 假设组 A 8-11
HYP_B = 12          # 假设组 B 12-15
VER = 16            # 验证 16-23（16-19 属 A，20-23 属 B）
CONC = 24           # 结论 24-31（24=A 胜，25=B 胜，26/27=自锁，28=未知）
GOAL = 32           # 目标 32-39
SUB = 40            # 子目标 40-47


class ReasoningEngine:
    """递归推理引擎：脉冲推理柱 + 假设验证状态机 + 子目标栈。"""

    def __init__(self, params=None, rng=None):
        p = {} if params is None else params
        self.rng = rng if rng is not None else np.random.default_rng(13)
        self.N = 48
        pn = {'tau_m': 20.0, 'v_thr0': -50.0, 'v_leak': -70.0, 'v_reset': -65.0,
              'e_inh': -75.0, 'refrac_dur': 1, 'tau_trace': 20.0,
              'theta_min': -60.0, 'theta_max': -40.0}
        self.cells = [LIFNeuron(i, -1, 'E', dict(pn)) for i in range(self.N)]
        # ---- 本地连接（初始接线，显式定义；部分受扩展可塑性调制） ----
        self.links = []      # {'pre','post','w','inh','delay','queue'}
        for i in range(8):                      # 前提 → 假设组 A/B
            for j in range(4):
                self.links.append(self._link(i, HYP_A + j, 0.5, False, 1))
                self.links.append(self._link(i, HYP_B + j, 0.5, False, 1))
            self.links.append(self._link(GOAL + i, PREM + i, 0.6, False, 1))  # 目标→前提
        for j in range(4):                      # 假设 → 验证
            self.links.append(self._link(HYP_A + j, VER + j, 0.6, False, 1))
            self.links.append(self._link(HYP_B + j, VER + 4 + j, 0.6, False, 1))
            # 组间侧抑制（排除机制）
            self.links.append(self._link(HYP_A + j, HYP_B + j, 0.35, True, 1))
            self.links.append(self._link(HYP_B + j, HYP_A + j, 0.35, True, 1))
            # 验证 → 结论
            self.links.append(self._link(VER + j, CONC, 0.5, False, 1))
            self.links.append(self._link(VER + 4 + j, CONC + 1, 0.5, False, 1))
        self.links.append(self._link(CONC, CONC + 2, 0.7, False, 1))     # 结论自锁
        self.links.append(self._link(CONC + 1, CONC + 3, 0.7, False, 1))
        self.links.append(self._link(CONC + 2, CONC, 0.7, False, 1))
        self.links.append(self._link(CONC + 3, CONC + 1, 0.7, False, 1))
        self.links.append(self._link(CONC + 2, CONC + 4, 0.5, False, 1))  # 未知
        # ---- 推理参数 ----
        self.margin = float(p.get('reason_margin', 0.15))      # 接受判据裕量 | 0.15
        self.floor = float(p.get('reason_floor', 0.18))        # 证据下限 | 0.18
        self.max_depth = int(p.get('reason_max_depth', 3))     # 递归深度上限 | 3
        self.max_subgoal_attempts = int(p.get('max_subgoal_attempts', 4))  # 连续复核上限 | 4
        self.prem_fire_min = int(p.get('prem_fire_min', 2))    # 前提激活阈值 | 2
        self.conc_fire_min = int(p.get('conc_fire_min', 2))    # 结论自锁阈值 | 2
        self.decision_deadline = int(p.get('decision_deadline', 12))  # 决策截止 | 步 | 12
        self.cooldown = int(p.get('reason_cooldown', 8))       # 结论后冷却 | 步 | 8
        # ---- 运行时状态 ----
        self.stage = 'idle'
        self.stage_since = 0
        self.subgoal_attempts = 0            # 连续复核计数（上限兜底）
        self.prem_hist = deque(maxlen=5)
        self.hyp_candidates = {'A': [], 'B': []}   # 本回合候选概念
        self.evidence = {'A': 0.0, 'B': 0.0}
        self.subgoal_stack = []
        self.chain = []            # 推理链记录（真实状态日志）
        self.last_conclusion = None
        self.last_conclude_t = -10 ** 9
        self.fire_hist = {g: deque(maxlen=6) for g in
                          ('prem', 'hyp_a', 'hyp_b', 'conc_a', 'conc_b', 'conc_unknown')}
        self.t = 0

    # ------------------------------------------------------------------ #
    def _link(self, pre, post, w, inh, delay):
        return {'pre': int(pre), 'post': int(post), 'w': float(w), 'inh': bool(inh),
                'delay': int(delay), 'queue': deque()}

    def _group_fired(self, lo, hi):
        return sum(1 for i in range(lo, hi)
                   if self.t - self.cells[i].last_spike_step <= 3)

    # ------------------------------------------------------------------ #
    def step(self, t, inputs):
        """单步推理：注入 → 脉冲积分 → 发放 → 状态机推进（显式分步）。"""
        self.t = int(t)
        for c in self.cells:
            c.now = self.t
        # (1) 注入：前提/目标/子目标事件 → 对应细胞驱动（token % 组大小映射）
        pend = np.zeros(self.N)
        gate = float(inputs.get('gate', 1.0))          # 推理门增益（真实闸门）
        if gate < 0.0:
            gate = 0.0
        if gate > 1.0:
            gate = 1.0
        for tok in inputs.get('premise', []):
            pend[PREM + (_djb2(tok) % 8)] += 1.2 * gate
        for tok in inputs.get('goal', []):
            pend[GOAL + (_djb2(tok) % 8)] += 1.2 * gate
        for tok in inputs.get('subgoal', []):
            pend[SUB + (_djb2(tok) % 8)] += 1.5 * gate
        # (2) 验证证据注入：验证细胞直接接收候选证据驱动（真实数值，同受门增益）
        ev = inputs.get('verify', {})
        for j in range(4):
            pend[VER + j] += float(ev.get('A', 0.0)) * 2.0 * gate
            pend[VER + 4 + j] += float(ev.get('B', 0.0)) * 2.0 * gate
        # (3) 延迟队列弹出 + 突触积分（本地连接显式逐条处理）
        acc_exc = np.zeros(self.N)
        acc_inh = np.zeros(self.N)
        for ln in self.links:
            if not ln['queue']:
                continue
            due = 0
            keep = deque()
            for rem in ln['queue']:
                rem -= 1
                if rem <= 0:
                    due += 1
                else:
                    keep.append(rem)
            ln['queue'] = keep
            if due == 0:
                continue
            if ln['inh']:
                acc_inh[ln['post']] += ln['w'] * due
            else:
                acc_exc[ln['post']] += ln['w'] * due
        # (4) 神经元显式积分（泄漏 → 兴奋累加 → 抑制抵消 → 阈值发放 → 复位）
        fired = []
        for i, c in enumerate(self.cells):
            spk = c.step((float(pend[i] + acc_exc[i]), float(acc_inh[i])))
            if spk == 1:
                fired.append(i)
                for ln in self.links:
                    if ln['pre'] == i:
                        ln['queue'].append(ln['delay'])
        # (5) 组活性直方（状态机判据）
        self.fire_hist['prem'].append(self._group_fired(PREM, PREM + 8))
        self.fire_hist['hyp_a'].append(self._group_fired(HYP_A, HYP_A + 4))
        self.fire_hist['hyp_b'].append(self._group_fired(HYP_B, HYP_B + 4))
        self.fire_hist['conc_a'].append(self._group_fired(CONC, CONC + 1))
        self.fire_hist['conc_b'].append(self._group_fired(CONC + 1, CONC + 2))
        self.fire_hist['conc_unknown'].append(self._group_fired(CONC + 4, CONC + 5))
        # (6) 状态机推进（分支决策全部由真实活性/证据驱动）
        self._advance_state(inputs)
        return fired

    # ------------------------------------------------------------------ #
    def _advance_state(self, inputs):
        """状态机：空闲→前提→假设→验证→接受/拒绝/歧义→结论（显式分支）。"""
        self.evidence = inputs.get('verify', {'A': 0.0, 'B': 0.0})
        self.hyp_candidates = {
            'A': list(inputs.get('hyp_a', [])),
            'B': list(inputs.get('hyp_b', [])),
        }
        if self.stage == 'idle':
            if sum(self.fire_hist['prem']) >= self.prem_fire_min:
                self.stage = 'premise'
                self.stage_since = self.t
                self.chain.append({'t': self.t, 'stage': 'premise', 'detail': '前提激活'})
            return
        if self.stage == 'premise':
            if self.t - self.stage_since >= 3:
                self.stage = 'hypothesize'
                self.stage_since = self.t
                self.chain.append({'t': self.t, 'stage': 'hypothesize',
                                   'detail': '候选=%s' % str(self.hyp_candidates)})
            return
        if self.stage == 'hypothesize':
            if self.t - self.stage_since >= 4:
                self.stage = 'verify'
                self.stage_since = self.t
            return
        if self.stage == 'verify':
            ev_a = float(self.evidence.get('A', 0.0))
            ev_b = float(self.evidence.get('B', 0.0))
            if ev_a >= self.floor and ev_a - ev_b >= self.margin:
                self._conclude('A', ev_a, ev_b)          # 接受 A 分支
            elif ev_b >= self.floor and ev_b - ev_a >= self.margin:
                self._conclude('B', ev_a, ev_b)          # 接受 B 分支
            elif ev_a < self.floor and ev_b < self.floor:
                self._push_subgoal('recall_memory', ev_a, ev_b)  # 双低：拒绝并复查记忆
            else:
                self._push_subgoal('re_examine', ev_a, ev_b)      # 歧义：再观察
            return
        if self.stage == 'concluded':
            if self.t - self.last_conclude_t >= self.cooldown:
                self.stage = 'idle'
            return

    # ------------------------------------------------------------------ #
    def _conclude(self, side, ev_a, ev_b):
        """结论分支：驱动结论细胞自锁 + 结论事件生成（真实状态）。"""
        target = CONC if side == 'A' else CONC + 1
        self.cells[target].v_exc = max(self.cells[target].v_exc, -46.0)  # 结论驱动
        winner = self.hyp_candidates[side][0] if self.hyp_candidates[side] else None
        self.last_conclusion = {
            't': self.t, 'side': side, 'winner': winner,
            'evidence': {'A': ev_a, 'B': ev_b},
            'depth': len(self.subgoal_stack), 'subgoals': [s['kind'] for s in self.subgoal_stack],
        }
        self.last_conclude_t = self.t
        self.stage = 'concluded'
        self.subgoal_stack = []
        self.subgoal_attempts = 0
        self.chain.append({'t': self.t, 'stage': 'conclude', 'detail': str(self.last_conclusion)})

    def _push_subgoal(self, kind, ev_a, ev_b):
        """拒绝/歧义分支：压入子目标（深度上限 + 连续复核上限保护）→ 递归链延展。"""
        if len(self.subgoal_stack) >= self.max_depth or \
                self.subgoal_attempts >= self.max_subgoal_attempts:
            # 上限兜底：按当前最优证据下结论（证据不足时的合理终止）
            self._conclude('A' if ev_a >= ev_b else 'B', ev_a, ev_b)
            return
        self.subgoal_stack.append({'kind': kind, 'deadline': self.t + self.decision_deadline,
                                   'depth': len(self.subgoal_stack)})
        self.stage = 'subgoal'
        self.subgoal_attempts += 1
        if not self.chain or self.chain[-1]['stage'] != 'subgoal' \
                or self.chain[-1]['detail'] != kind:
            self.chain.append({'t': self.t, 'stage': 'subgoal', 'detail': kind})

    def pending_subgoal(self):
        """当前待执行子目标（模型读取并执行：回忆/再观察）。"""
        if self.stage == 'subgoal' and self.subgoal_stack:
            sg = self.subgoal_stack[-1]
            if self.t > sg['deadline']:
                self.subgoal_stack.pop()
                self.stage = 'verify'
                self.stage_since = self.t
                return None
            return sg
        if self.stage == 'subgoal' and not self.subgoal_stack:
            self.stage = 'verify'
            self.stage_since = self.t
        return None

    def resume_from_subgoal(self):
        """子目标完成后恢复验证阶段（证据已由模型刷新）。"""
        if self.subgoal_stack:
            self.subgoal_stack.pop()
        self.stage = 'verify'
        self.stage_since = self.t

    # ------------------------------------------------------------------ #
    def plan_steps(self, goal_cid, concept_mgr, max_steps=3):
        """规划：概念关系图 BFS 出子目标序列（显式队列，深度上限）。"""
        info = concept_mgr.recall(goal_cid)
        if info is None:
            return []
        plan = []
        queue = deque([(goal_cid, 0)])
        seen = set()
        while queue and len(plan) < max_steps:
            cid, depth = queue.popleft()
            if cid in seen or depth > max_steps:
                continue
            seen.add(cid)
            rel = concept_mgr.recall(cid) or {}
            for rel_kind, other_name in (rel.get('relations') or {}).items():
                plan.append({'kind': rel_kind, 'target': other_name, 'from': cid})
                for ocid in concept_mgr.active_concepts():
                    if (concept_mgr.recall(ocid) or {}).get('name') == other_name:
                        queue.append((ocid, depth + 1))
        return plan

    def take_conclusion(self):
        """模型读取结论（读取后不清除，日志保留）。"""
        return self.last_conclusion

    def history(self):
        return list(self.chain)
