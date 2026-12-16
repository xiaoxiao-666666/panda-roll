# -*- coding: utf-8 -*-
"""
plasticity.py —— 学习与巩固（扩展连接：概念/工作记忆/推理/输出 + 延迟信用）

职责：
    基座核心突触的可塑性仍由冻结基座的 PlasticityEngine 负责；本类管理
    完整模型新增的四类连接（概念-集群、工作记忆槽-概念、推理假设-概念、
    概念-输出通道），全部实现：局部事件资格迹、时序因果窗、神经调质
    （门控增益）固化、延迟环境信用调制（只作用于信用窗口内曾活跃的迹，
    不逐突触监督答案）、稳态缩放、生长/修剪与冻结策略表。所有更新回写
    真实连接强度，下一拍被注意/推理/输出读取。

本文件不是什么：
    - 不是统计拟合中心：没有标签梯度；信用是延迟事件级二元信号；
    - 不是逐突触监督：信用只放大已发生事件的资格迹，不指定任何目标脉冲。

✅ 保留（台账 D-01 时序因果窗 / D-02 资格迹+调质门控 / D-03 乘性稳态；
    VESICLE_LOCK_TRACE 迹锁定稳定；E-04 巩固倍率低于在线）
➕ 新增（推导依据：F-05「信用只调制门控带宽」+ D-02「资格迹固化」两条
    有益规律 → 延迟信用通过「信用窗口内活跃迹 × 门增益」调制扩展连接，
    闭合完整模型的强化缺口）
"""

import math
from collections import deque

import numpy as np


class FullPlasticity:
    """扩展连接可塑性引擎：四类连接 + 明确策略表 + 延迟信用调制。"""

    def __init__(self, params=None):
        p = {} if params is None else params
        # ---- 显式参数（含义 | 单位 | 基准 | 范围） ----
        self.trace_inc = float(p.get('fp_trace_inc', 0.2))       # 迹上升增量 | 0.2
        self.tau_trace = float(p.get('fp_tau_trace', 25.0))     # 迹衰减常数 | ms | 25
        self.trace_max = float(p.get('fp_trace_max', 2.0))      # 迹上限 | 2.0
        self.w_min = float(p.get('fp_w_min', 0.02))             # 连接强度下限 | 0.02
        self.w_max = float(p.get('fp_w_max', 1.0))              # 连接强度上限 | 1.0
        self.timing_window = int(p.get('fp_timing_window', 10)) # 时序因果窗 | 步 | 10
        self.a_plus = float(p.get('fp_a_plus', 0.02))           # 因果增强幅值 | 0.02
        self.a_minus = float(p.get('fp_a_minus', 0.015))        # 因果减弱幅值 | 0.015
        self.gate_lr = float(p.get('fp_gate_lr', 0.05))         # 门控固化学习率 | 0.05
        self.credit_lr = float(p.get('fp_credit_lr', 0.06))     # 延迟信用调制率 | 0.06
        self.credit_window = int(p.get('fp_credit_window', 20)) # 信用追溯窗口 | 步 | 20
        self.cons_lr = float(p.get('fp_cons_lr', 0.02))         # 重放巩固率（低于在线）| 0.02
        self.target_total = float(p.get('fp_target_total', 2.0))  # 稳态目标总强度 | 2.0
        self.beta_scaling = float(p.get('fp_beta_scaling', 0.02)) # 稳态缩放系数 | 0.02
        self.prune_thresh = float(p.get('fp_prune_thresh', 0.05)) # 修剪强度阈 | 0.05
        self.prune_age = int(p.get('fp_prune_age', 200))          # 修剪年龄阈 | 步 | 200
        # ---- 长程信用：突触标记与捕获（tag & capture） ----
        # 生物依据：弱激活先把突触"打标"（短寿命），只有当同一突触被反复命中、
        # 快速迹越过阈值时才由标记触发"捕获"，把记忆写入长寿命慢迹；此后即使
        # 几十上百拍过去，成败信号到达时慢迹仍在，信用就能回溯到当时的动作。
        # 全是局部规则：只读本突触自己的迹，不读全局损失，不指定目标脉冲。
        self.long_credit = int(p.get('fp_long_credit', 1))       # 长程信用开关 | 1
        self.tag_th = float(p.get('fp_tag_th', 0.8))             # 触发标记的快迹阈 | 0.8
        self.tag_inc = float(p.get('fp_tag_inc', 0.06))          # 标记期内慢迹增速 | 拍 | 0.06
        self.tau_slow = float(p.get('fp_tau_slow', 400.0))       # 慢迹时间常数 | 拍 | 400
        self.slow_max = float(p.get('fp_slow_max', 3.0))         # 慢迹上限 | 3.0
        self.tag_ttl = int(p.get('fp_tag_ttl', 300))             # 标记寿命 | 拍 | 300
        self.beta_slow = float(p.get('fp_beta_slow', 0.8))       # 慢迹在信用里的权重 | 0.8
        # 长程路径独立学习率：慢迹本身跨百拍都还在，单次成败必须能留下可测的
        # 权重变化；用它而不是 credit_lr，是为了不放大近因路径的更新幅度。
        self.credit_lr_long = float(p.get('fp_credit_lr_long', 0.20))
        self.tagged = {}            # key → 快照（含 store 引用与 slow/tag_born）
        # ---- 四类连接账本：key → {'w','trace','born','last_active'} ----
        self.concept_links = {}     # (cid, cluster_id)
        # 结构版本：仅供 cid→连接键倒排缓存识别新增/删除；迹数值不在此缓存。
        self.concept_links_rev = 0
        self.wm_links = {}          # (slot_id, cid)
        self.reasoning_links = {}   # (hyp_cell, cid)
        self.output_links = {}      # (cid, out_channel)
        # 策略表（显式冻结/可改/仅生长修剪）：
        #   核心突触          → 基座 PlasticityEngine（可改/生长/修剪）
        #   概念-集群连接     → 仅生长/修剪 + 门控固化（不改时序因果）
        #   工作记忆槽连接    → 可改（资格迹 + 时序因果）
        #   推理假设连接      → 可改（资格迹 + 门控固化 + 延迟信用）
        #   输出连接          → 可改（资格迹 + 门控固化 + 延迟信用 + 稳态）
        self.policy = {
            'concept_links': ('grow_prune', 'gate_consolidation'),
            'wm_links': ('plastic', 'timing'),
            'reasoning_links': ('plastic', 'gate_consolidation', 'credit'),
            'output_links': ('plastic', 'gate_consolidation', 'credit', 'homeostasis'),
        }
        self.t = 0
        self.credit_history = deque(maxlen=self.credit_window)  # (t, link_key, trace, store)
        # store 身份表：tagged 记账要用 (store_name, key)，这里给 id(store) 建反查
        self._store_ids = {
            id(self.concept_links): 'concept_links',
            id(self.wm_links): 'wm_links',
            id(self.reasoning_links): 'reasoning_links',
            id(self.output_links): 'output_links',
        }

    def _store_name(self, store):
        return self._store_ids.get(id(store), 'unknown')

    def _store_of(self, name):
        return getattr(self, name, None)

    # ------------------------------------------------------------------ #
    def _get(self, store, key, born_ok=True):
        if key not in store:
            if not born_ok:
                return None
            store[key] = {'w': 0.2, 'trace': 0.0, 'born': self.t, 'last_active': self.t}
            if store is self.concept_links:
                self.concept_links_rev = getattr(self, 'concept_links_rev', 0) + 1
        return store[key]

    def _clamp(self, rec):
        if not math.isfinite(rec['w']):
            rec['w'] = 0.2
        if rec['w'] > self.w_max:
            rec['w'] = self.w_max
        if rec['w'] < self.w_min:
            rec['w'] = self.w_min
        return rec

    # ------------------------------------------------------------------ #
    def note_active(self, store, key):
        """连接前件活跃：迹上升 + 活跃时刻 + 信用窗口登记 + 突触标记。

        标记（tag）是长程信用的入口：快迹反复越过 tag_th，说明这条连接在
        "一段时间里被持续用到"，才值得被打上可捕获的标记。单次擦过不打标，
        这样信用不会沿无关连接长尾扩散。
        """
        rec = self._get(store, key)
        rec['trace'] = min(self.trace_max, rec['trace'] + self.trace_inc)
        rec['last_active'] = self.t
        self.credit_history.append((self.t, key, rec['trace'], store))
        if self.long_credit and rec['trace'] >= self.tag_th:
            tkey = (self._store_name(store), key)
            meta = self.tagged.get(tkey)
            if meta is None:
                self.tagged[tkey] = {'slow': 0.0, 'tag_born': self.t, 'hits': 1}
            else:
                meta['hits'] = meta.get('hits', 0) + 1
                meta['tag_born'] = self.t      # 持续使用则刷新标记寿命
        return rec

    # ------------------------------------------------------------------ #
    def eligibility_step(self):
        """资格迹每步衰减（全部连接，显式循环）+ 被标记连接的长寿命慢迹增长。"""
        k = 1.0 - math.exp(-1.0 / max(self.tau_trace, 1e-6))
        for store in (self.concept_links, self.wm_links,
                      self.reasoning_links, self.output_links):
            for rec in store.values():
                rec['trace'] = rec['trace'] * (1.0 - k)
                if rec['trace'] < 0.0:
                    rec['trace'] = 0.0
        if not self.long_credit:
            return
        k_slow = 1.0 - math.exp(-1.0 / max(self.tau_slow, 1e-6))
        for tkey in list(self.tagged.keys()):
            meta = self.tagged[tkey]
            if self.t - meta['tag_born'] > self.tag_ttl:
                # 标记过期：慢迹按同一常数衰减，衰减到地板就摘标
                meta['slow'] *= (1.0 - k_slow)
                if meta['slow'] < 1e-3:
                    del self.tagged[tkey]
                continue
            store = self._store_of(tkey[0])
            rec = None if store is None else store.get(tkey[1])
            if rec is None:
                del self.tagged[tkey]
                continue
            # 只有快迹仍在活跃区间时才给慢迹充电；迹落的连接不再充，只衰减
            drive = min(1.0, rec['trace'] / max(self.tag_th, 1e-6))
            meta['slow'] = min(self.slow_max,
                               meta['slow'] * (1.0 - k_slow) + self.tag_inc * drive)

    # ------------------------------------------------------------------ #
    def timing_causality(self, store, pre_times, post_times):
        """时序因果窗：前后事件时间差 → 增强/减弱（局部事件级）。"""
        changed = 0
        for key, rec in list(store.items()):
            pre_t = pre_times.get(key, None)
            post_t = post_times.get(key, None)
            if pre_t is None or post_t is None:
                continue
            dt = post_t - pre_t
            if 0 < dt <= self.timing_window:
                rec['w'] = self._clamp(rec)['w'] + self.a_plus * \
                    math.exp(-dt / max(self.timing_window / 3.0, 1e-6))
            elif -self.timing_window <= dt < 0:
                rec['w'] = rec['w'] - self.a_minus * \
                    math.exp(dt / max(self.timing_window / 3.0, 1e-6))
            self._clamp(rec)
            changed += 1
        return changed

    # ------------------------------------------------------------------ #
    def gate_consolidation(self, store, gate_gain):
        """门控固化：门增益 × 迹 → 连接强度（局部作用范围由 store 选择决定）。"""
        count = 0
        if gate_gain <= 0.05:
            return 0
        for rec in store.values():
            if rec['trace'] <= 0.01:
                continue
            rec['w'] = self._clamp(rec)['w'] + self.gate_lr * rec['trace'] * gate_gain
            self._clamp(rec)
            count += 1
        return count

    # ------------------------------------------------------------------ #
    def delayed_credit(self, credit, gate_gain):
        """延迟环境信用：调制"窗口内活跃迹"与"被标记的长寿命慢迹"（事件级，非监督）。

        两路并成一路：快迹管近因（≤20 拍），慢迹管远因（几十到上百拍）。
        每条连接只用它自己的迹加权，所以信用天然稀疏，不会摊到无关连接上。
        """
        if credit == 0:
            return 0
        count = 0
        horizon = self.t - self.credit_window
        while self.credit_history and self.credit_history[0][0] < horizon:
            self.credit_history.popleft()
        seen = set()
        done = set()
        for (t_ev, key, tr, store) in self.credit_history:
            if key in seen:
                continue
            seen.add(key)
            rec = store.get(key)
            if rec is None:
                continue
            rec['w'] = self._clamp(rec)['w'] + self.credit_lr * credit * tr * gate_gain
            self._clamp(rec)
            done.add((self._store_name(store), key))
            count += 1
        if not self.long_credit:
            return count
        # 长程一路：慢迹还在、但快迹已经衰减到 0 的连接继续吃信用
        for tkey, meta in list(self.tagged.items()):
            if tkey in done:
                continue
            store = self._store_of(tkey[0])
            rec = None if store is None else store.get(tkey[1])
            if rec is None:
                continue
            rec['w'] = self._clamp(rec)['w'] + self.credit_lr_long * credit * \
                self.beta_slow * meta['slow'] * gate_gain
            self._clamp(rec)
            done.add(tkey)
            count += 1
        return count

    # ------------------------------------------------------------------ #
    def replay_consolidation(self, active_concept_ids, replay_gain):
        """重放巩固：重放窗口内活跃概念的连接按低倍率固化（低于在线）。"""
        count = 0
        for key, rec in self.concept_links.items():
            if key[0] not in active_concept_ids:
                continue
            rec['w'] = self._clamp(rec)['w'] + self.cons_lr * rec['trace'] * replay_gain
            self._clamp(rec)
            count += 1
        return count

    # ------------------------------------------------------------------ #
    def homeostasis(self):
        """稳态缩放：输出连接组按目标总强度乘性缩放。"""
        total = sum(rec['w'] for rec in self.output_links.values()) + 1e-9
        scale = 1.0 + self.beta_scaling * (self.target_total - total) / \
            (self.target_total + 1e-9)
        if scale > 1.5:
            scale = 1.5
        if scale < 0.5:
            scale = 0.5
        for rec in self.output_links.values():
            rec['w'] = self._clamp(rec)['w'] * scale
        return scale

    # ------------------------------------------------------------------ #
    def grow_concept_link(self, cid, cluster_id):
        """概念-集群连接生长（新概念形成时，初始 0.2）。"""
        key = (int(cid), int(cluster_id))
        if key not in self.concept_links:
            self.concept_links[key] = {'w': 0.2, 'trace': 0.0, 'born': self.t,
                                       'last_active': self.t}
            self.concept_links_rev = getattr(self, 'concept_links_rev', 0) + 1
        return self.concept_links[key]

    def prune(self):
        """修剪：强度低于阈值且长期不活跃的连接（真实删除）。"""
        n = 0
        for store in (self.concept_links, self.wm_links,
                      self.reasoning_links, self.output_links):
            for key in [k for k, r in store.items()
                        if r['w'] < self.prune_thresh
                        and self.t - r['last_active'] > self.prune_age]:
                del store[key]
                if store is self.concept_links:
                    self.concept_links_rev = getattr(self, 'concept_links_rev', 0) + 1
                n += 1
        return n

    def link_weight(self, store, key, default=0.0):
        rec = store.get(key)
        return rec['w'] if rec is not None else default

    def step_clock(self, t):
        self.t = int(t)
