# -*- coding: utf-8 -*-
"""
cognitive_map.py —— 情境与关系结构（时空/因果/任务内在组织，可调用、可修正）

职责：
    在概念关系之上形成情境结构：节点 = 概念/事件；边 = 空间（通道相邻）、
    时序（Δt 窗口）、因果（先后 + 延迟信用）、任务（目标-子目标）。
    图账本由真实事件共现与信用派生；当前情境由 8 个情境细胞（三态脉冲
    神经元）的活性代表，输入消失后仍可按线索重激活（真实回路注入）；
    冲突证据（新边与旧边矛盾）→ 旧边衰减 + 修正标记。情境召回走概念/
    WM/推理真实接口（注入回忆线索），不是导航坐标表。

本文件不是什么：
    - 不是纯坐标表：情境活性由脉冲细胞承载，图结构是派生账本；
    - 不是只读地图：召回与修正都会改变后续注意/推理/记忆。

✅ 保留（基座延迟队列/再入机制承载情境重激活）
➕ 新增（推导依据：E-02「能量×关联度」→ 边强度按事件能量累积；
    G-02「漂移校正」→ 冲突证据触发边衰减修正）
"""

import math
from collections import deque

import numpy as np

from base_memory import LIFNeuron


def _djb2(s):
    """确定性字符串哈希（跨进程稳定）。"""
    h = 5381
    for ch in str(s):
        h = ((h * 33) + ord(ch)) & 0x7FFFFFFF
    return h


class CognitiveMap:
    """情境结构：图账本 + 情境细胞活性 + 冲突修正。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.spatial_dist = int(p.get('cm_spatial_dist', 8))    # 空间边判定距离 | 通道 | 8
        self.temporal_window = int(p.get('cm_temporal_window', 6))  # 时序边窗口 | 步 | 6
        self.causal_window = int(p.get('cm_causal_window', 10))     # 因果边窗口 | 步 | 10
        self.edge_decay = float(p.get('cm_edge_decay', 0.995))      # 边强度衰减 | 0.995
        self.credit_boost = float(p.get('cm_credit_boost', 1.0))    # 信用因果加成 | 1.0
        self.conflict_decay = float(p.get('cm_conflict_decay', 0.6))  # 冲突衰减 | 0.6
        self.cue_floor = float(p.get('cm_cue_floor', 0.1))          # 召回线索阈值 | 0.1
        self.nodes = {}          # node_id → {'kind', 'cid'/'tag', 'strength'}
        self.edges = {}          # (a, b) → {'kind', 'w'}
        self.conflict_log = []
        pn = {'tau_m': 25.0, 'v_thr0': -50.0, 'v_leak': -70.0, 'v_reset': -65.0,
              'refrac_dur': 1, 'theta_min': -60.0, 'theta_max': -40.0}
        self.context_cells = [LIFNeuron(i, -1, 'E', dict(pn)) for i in range(8)]
        self.t = 0

    # ------------------------------------------------------------------ #
    def update(self, t, events, credit):
        """每拍：节点/边累积（空间/时序/因果/任务）与衰减（显式分步）。"""
        self.t = int(t)
        # 节点：事件源登记
        for e in events:
            node = 'src_%s' % e['source_id']
            if node not in self.nodes:
                self.nodes[node] = {'kind': 'event', 'src': e['source_id'],
                                    'strength': 0.0, 'modality': e['modality']}
            self.nodes[node]['strength'] += e['intensity']
        # 空间边：同拍视觉事件通道相邻
        vis = [e for e in events if e['modality'] == 'vision']
        for i in range(len(vis)):
            for j in range(i + 1, len(vis)):
                if abs(vis[i]['channel'] - vis[j]['channel']) <= self.spatial_dist:
                    self._edge('src_%s' % vis[i]['source_id'],
                               'src_%s' % vis[j]['source_id'], 'spatial', 0.3)
        # 时序边：近窗事件源先后（Δt ≤ 窗口）
        recent = self.contract.model.perception.recent_events(2 * self.temporal_window)
        for e in events:
            for old in recent[-6:]:
                dt = e['t'] - old['t']
                if 0 < dt <= self.temporal_window:
                    self._edge('src_%s' % old['source_id'],
                               'src_%s' % e['source_id'], 'temporal', 0.2)
        # 因果边：结论事件（源）→ 后续概念激活，信用加成
        concl = self.contract.last_conclusion()
        if concl is not None and 0 <= self.t - concl.get('t', -10 ** 9) <= self.causal_window:
            winner = concl.get('winner')
            if winner is not None:
                self._edge('goal', 'concept_%d' % winner, 'causal',
                           0.4 + (self.credit_boost if credit == 1 else 0.0))
        # 任务边：WM 目标槽 → 内容概念
        for slot in self.contract.wm().slots:
            if slot['content'] is not None and slot['goal']:
                self._edge('task', 'concept_%d' % slot['content'], 'task', 0.5)
        # 全局衰减
        for key in list(self.edges.keys()):
            self.edges[key]['w'] *= self.edge_decay
            if self.edges[key]['w'] < 0.02:
                del self.edges[key]
        # 节点也得衰减淘汰（工程化 #706）：原先节点只登记不淘汰，每帧新 source_id
        # 会永久沉淀在 self.nodes（2000 拍量级即上万条），是长期稳态最大的单一泄漏源。
        # 强度与边同率衰减，低于同一阈值即遗忘——语义与「边遗忘」同构，不引入新规则。
        for node in list(self.nodes.keys()):
            rec = self.nodes[node]
            rec['strength'] *= self.edge_decay
            if rec['strength'] < 0.02:
                del self.nodes[node]

    def _edge(self, a, b, kind, w):
        key = (str(a), str(b))
        new = key not in self.edges
        if new:
            self.edges[key] = {'kind': kind, 'w': 0.0}
        rec = self.edges[key]
        rec['w'] = min(2.0, rec['w'] + w)
        # 冲突修正：同对节点出现矛盾边类型 → 旧边衰减 + 修正记录。
        # #706：原实现对每次 _edge 扫全表 edges（O(E)/边，E 上万即每拍数百万次比较），
        # 而条件 x==key[0] and y==key[1] 在 dict 键唯一下只可能命中 key 自身，
        # 故等价改写为直接取自身记录（O(1)，行为逐条等价）。
        if not new and rec['kind'] != kind and rec['kind'] in ('causal', 'task'):
            rec['w'] *= self.conflict_decay
            self.conflict_log.append({'t': self.t, 'edge': key,
                                      'old_kind': rec['kind'], 'new_kind': kind})
            if len(self.conflict_log) > 500:
                del self.conflict_log[:200]

    # ------------------------------------------------------------------ #
    def activate_context(self, cids):
        """情境激活：目标概念 → 情境细胞驱动（真实脉冲状态）。"""
        drive = np.zeros(8)
        for cid in cids:
            for (a, b), rec in self.edges.items():
                if b == 'concept_%d' % cid or a == 'concept_%d' % cid:
                    drive[_djb2(a) % 8] += rec['w']
        for i, c in enumerate(self.context_cells):
            c.now = self.t
            c.step((float(drive[i]), 0.0))

    def context_activity(self):
        return float(np.mean([1 if self.t - c.last_spike_step <= 5 else 0
                              for c in self.context_cells]))

    # ------------------------------------------------------------------ #
    def recall_cues(self):
        """情境召回：强边涉及的概念 → 回忆线索（真实通路，输入消失后可用）。"""
        cues = []
        strong = [(a, b) for (a, b), rec in self.edges.items()
                  if rec['w'] >= self.cue_floor and rec['kind'] in ('causal', 'task')]
        for a, b in strong:
            if b.startswith('concept_'):
                try:
                    cid = int(b.split('_')[1])
                except ValueError:
                    continue
                info = self.contract.concept_mgr().recall(cid)
                if info:
                    cues.append({'cid': cid, 'name': info.get('name'),
                                 'w': self.edges[(a, b)]['w']})
        return cues

    def summary(self):
        return {'n_nodes': len(self.nodes), 'n_edges': len(self.edges),
                'context_active': round(self.context_activity(), 3),
                'conflicts': len(self.conflict_log)}
