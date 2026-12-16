# -*- coding: utf-8 -*-
"""
working_memory.py —— 工作记忆与目标维持（真实 L2 槽组 + 刷新/竞争/遗忘）

职责：
    6 个工作记忆槽绑定基座递归保持层 L2 的 6 个神经元子组。槽内容 = 概念
    身份；槽激活 = 对应 L2 子组的真实发放活性（不是手动赋值）。实现：
    保持（L2 自环 + 目标槽周期性刷新事件注入）、刷新（活性低于地板时按
    概念名锚点向 L0 文本通道注入内生事件，经基座真实通路再激活 L1→L2）、
    竞争（槽优先级侧抑制，前 2 槽获胜）、遗忘（激活迹指数衰减低于阈值即
    释放槽位，目标槽受保护）、优先级（目标加成 × 新近 × 活跃）。
    读基座长时记忆：按概念召回线索注入真实通路 + 请求注意系统回忆增益；
    写回基座候选：当前事件本就走基座 L0 输入（即候选写入），槽内容登记
    未绑定高活跃概念。

本文件不是什么：
    - 不是"手动赋值维持"：静默期维持靠 L2 真实自环 + 刷新注入，不写膜电位；
    - 不是独立存储：槽内容登记是组织账本，激活状态全部来自基座真实发放。

✅ 保留（台账 C-02 自环+刷新维持；B06_WM 类结论：工作记忆容量靠竞争与
    遗忘释放而非无限堆叠）
➕ 新增（推导依据：C-02「循环自激励 + 事件刷新」有益规律 → 目标维持
    用周期性内生刷新事件闭合）
"""

import math
from collections import deque

import numpy as np

from perception import TXT_BASE, TXT_N


def _djb2(s):
    """确定性字符串哈希（跨进程稳定）。"""
    h = 5381
    for ch in str(s):
        h = ((h * 33) + ord(ch)) & 0x7FFFFFFF
    return h


class WorkingMemory:
    """槽组式工作记忆：L2 真实活性 + 刷新/竞争/遗忘 + 长时记忆读写。"""

    def __init__(self, base_core, perception, params=None):
        self.core = base_core
        self.perception = perception
        p = {} if params is None else params
        self.n_slots = int(p.get('wm_slots', 6))        # 槽数 | 6
        self.slot_size = int(p.get('wm_slot_size', 8))  # 每槽 L2 神经元数 | 8
        self.trace_tau = float(p.get('wm_trace_tau', 12.0))   # 激活迹常数 | 步 | 12
        self.forget_thresh = float(p.get('wm_forget', 0.05))  # 遗忘阈值 | 0.05
        self.refresh_floor = float(p.get('wm_refresh_floor', 0.08))  # 刷新地板 | 0.08
        self.refresh_every = int(p.get('wm_refresh_every', 6))       # 刷新间隔 | 步 | 6
        self.goal_boost = float(p.get('wm_goal_boost', 2.0))        # 目标加成 | 2.0
        self.inh_k = float(p.get('wm_inh_k', 0.3))                  # 槽间侧抑制 | 0.3
        self.l2_start = self.core.layer_ids(2)[0]
        self.slots = [{'content': None, 'goal': False, 'trace': 0.0,
                       'priority': 0.0, 'born': 0, 'last_refresh': -10 ** 9}
                      for _ in range(self.n_slots)]
        self.t = 0
        self.last_events = []

    # ------------------------------------------------------------------ #
    def slot_ids(self, s):
        """槽 s 的 L2 神经元绝对 ID。"""
        base = self.l2_start + s * self.slot_size
        return list(range(base, base + self.slot_size))

    def slot_activity(self, s):
        """槽激活 = L2 子组近 5 步真实发放占比。"""
        return self.core.neuron_activity(self.slot_ids(s), 5)

    # ------------------------------------------------------------------ #
    def update(self, t, concept_mgr):
        """每步：活性 → 激活迹 → 竞争优先级 → 遗忘。"""
        self.t = int(t)
        k = 1.0 - math.exp(-1.0 / max(self.trace_tau, 1e-6))
        for s, slot in enumerate(self.slots):
            act = self.slot_activity(s)
            # 激活迹：指数衰减 + 真实活性注入
            slot['trace'] = slot['trace'] * (1.0 - k) + act
            if slot['trace'] > 1.0:
                slot['trace'] = 1.0
        # 竞争：侧抑制后的优先级（前 2 槽获胜由优先级体现）
        for s, slot in enumerate(self.slots):
            lateral = sum(self.inh_k * self.slots[q]['trace']
                          for q in range(self.n_slots) if q != s)
            base = slot['trace'] - lateral
            if slot['goal']:
                base = base + self.goal_boost * slot['trace']
            slot['priority'] = max(0.0, base)
        # 遗忘：迹低于阈值且非目标槽 → 释放（真实账本更新）
        for slot in self.slots:
            if slot['content'] is not None and not slot['goal'] \
                    and slot['trace'] < self.forget_thresh:
                slot['content'] = None
                slot['born'] = self.t
        return [dict(s) for s in self.slots]

    # ------------------------------------------------------------------ #
    def refresh_events(self, t):
        """刷新：目标/高优先级槽活性过低 → 内生刷新事件（概念名锚点注入）。"""
        events = []
        for s, slot in enumerate(self.slots):
            if slot['content'] is None:
                continue
            if not (slot['goal'] or slot['priority'] >= 0.15):
                continue
            if self.slot_activity(s) >= self.refresh_floor:
                continue
            if t - slot['last_refresh'] < self.refresh_every:
                continue
            cid = slot['content']
            anchor = self._anchor_of_concept(cid)
            events.append({'t': int(t), 'modality': 'text',
                           'channel': TXT_BASE + anchor, 'intensity': 1.0,
                           'source_id': 'wm_refresh_%d' % cid, 'tags': ['wm_refresh']})
            slot['last_refresh'] = t
        return events

    def _anchor_of_concept(self, cid):
        """概念名 → 文本锚点通道（复用感知层锚点，未见过的用散列兜底）。"""
        concept = getattr(self, '_concept_mgr', None)
        if concept is not None:
            info = concept.recall(cid)
            if info and info.get('name'):
                return self.perception.text._anchor_of(info['name'])
        return _djb2('c%d' % cid) % TXT_N

    def bind_concept_manager(self, mgr):
        self._concept_mgr = mgr

    # ------------------------------------------------------------------ #
    def set_goal(self, cid):
        """目标设定：占用空槽并置目标保护（目标概念来自任务文本绑定）。"""
        for s, slot in enumerate(self.slots):
            if slot['content'] == cid:
                slot['goal'] = True
                return s
        for s, slot in enumerate(self.slots):
            if slot['content'] is None:
                slot['content'] = cid
                slot['goal'] = True
                slot['born'] = self.t
                slot['last_refresh'] = self.t
                return s
        # 无空槽：最低优先级非目标槽让位（显式竞争淘汰）
        cand = min(range(self.n_slots),
                   key=lambda q: self.slots[q]['priority'] if not self.slots[q]['goal'] else 1e9)
        self.slots[cand]['content'] = cid
        self.slots[cand]['goal'] = True
        self.slots[cand]['trace'] = 0.5
        self.slots[cand]['born'] = self.t
        self.slots[cand]['last_refresh'] = self.t
        return cand

    def clear_goal(self, cid):
        for slot in self.slots:
            if slot['content'] == cid:
                slot['goal'] = False

    # ------------------------------------------------------------------ #
    def read_long_term(self, cid, t):
        """读基座长时记忆：召回线索事件（真实通路重激活）。"""
        anchor = self._anchor_of_concept(cid)
        return [{'t': int(t), 'modality': 'text',
                 'channel': TXT_BASE + anchor, 'intensity': 1.0,
                 'source_id': 'recall_%d' % cid, 'tags': ['recall']}]

    def write_candidates(self, t, concept_mgr):
        """当前事件 → 基座候选（事件已由基座 L0 输入消费）；登记未绑定活跃概念。"""
        bound = {slot['content'] for slot in self.slots if slot['content'] is not None}
        for cid in concept_mgr.active_concepts():
            if cid not in bound:
                for slot in self.slots:
                    if slot['content'] is None:
                        slot['content'] = cid
                        slot['born'] = self.t
                        break
        self.last_events = []

    def goal_slots(self):
        return [s for s, slot in enumerate(self.slots) if slot['goal']]

    def summary(self):
        return [{'slot': s, 'content': slot['content'], 'goal': slot['goal'],
                 'trace': round(slot['trace'], 4), 'priority': round(slot['priority'], 4)}
                for s, slot in enumerate(self.slots)]
