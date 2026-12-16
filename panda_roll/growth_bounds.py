# -*- coding: utf-8 -*-
"""
growth_bounds.py —— 自生长收敛边界（卡点 7：信用收敛 / 碎片化抑制 / 生长上限）

职责：
    自生长只长不收会导致表征无限碎片化、通路冗余爆炸。本件加三道边界：
      1) 信用收敛：每条连接维护近窗信用事件符号序列，若近 10 次信用对该连接
         的 Δw 绝对值均值低于 ε_conv，标 protect=1 停止继续增权（只保留迹），
         出现反向信用时解除 protect 恢复可塑；
      2) 碎片化抑制：每 100 拍新建锚点数超阈则进入抑制期，暂停新建、只允许
         归并与证据累积，并把新奇阈值上调；
      3) 生长上限：每拍新增连接数、新增锚点数硬上限，连接总数受 conn_cap。

合规边界：
    - protect 是连接账本上的标志位（与既有 FullPlasticity 的 protect 同性质），
      不是直接硬写权重；落权仍走既有资格迹/门控/延迟信用通道；
    - 碎片化抑制只调「是否允许新建锚点」这一外围调度开关与新奇阈值，不改
      核心学习规则；
    - 不引入统计聚类/反向传播，全部依据真实信用事件与共现计数。

接线：
    每拍 _drive_plasticity 之后调用 update(t, credit)；读 model.plasticity 的
    concept_links 等账本与 credit_hist；写连接的 protect 标志；向 anchor_graph
    输出新建抑制信号 suppress_new。
"""

import math


class GrowthBounds:
    """生长边界：信用收敛保护 + 碎片化抑制 + 每拍生长上限。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.eps_conv = float(p.get('gb_eps_conv', 0.005))   # 信用收敛均值阈 | 0.005
        self.conv_window = int(p.get('gb_conv_window', 10))  # 收敛判定窗 | 次 | 10
        self.frag_window = int(p.get('gb_frag_window', 100))  # 碎片化统计窗 | 拍 | 100
        self.frag_max = int(p.get('gb_frag_max', 8))         # 窗内新建锚点上限 | 8
        self.frag_suppress = int(p.get('gb_frag_suppress', 40))  # 抑制期 | 拍 | 40
        self.max_new_links = int(p.get('gb_max_new_links', 8))   # 每拍新增连接上限 | 8
        self.max_new_anchors = int(p.get('gb_max_new_anchors', 1))  # 每拍新建锚点上限 | 1
        self.credit_hist = {}    # link_key → [Δw 符号序列]
        self.suppress_until = -1  # 碎片化抑制截止拍
        self.anchor_births = []  # 新建锚点拍序列
        self.new_links_this_step = 0
        self.t = 0
        self.protect_log = []   # 保护审计 {t, key, on}

    # ------------------------------------------------------------------ #
    def _fp(self):
        return getattr(self.contract.model, 'plasticity', None)

    def _iter_links(self):
        fp = self._fp()
        if fp is None:
            return
        for book_name in ('concept_links', 'wm_links', 'reasoning_links',
                          'output_links'):
            book = getattr(fp, book_name, None)
            if isinstance(book, dict):
                for key, rec in book.items():
                    yield book_name, key, rec

    # ------------------------------------------------------------------ #
    def note_credit(self, key, dw):
        """登记一次信用事件对某连接的权重变化（由延迟信用通路调用）。"""
        hist = self.credit_hist.setdefault(key, [])
        hist.append(float(dw))
        if len(hist) > self.conv_window:
            del hist[:len(hist) - self.conv_window]

    # ------------------------------------------------------------------ #
    def update(self, t, credit):
        """每拍：信用收敛判定 → 碎片化统计/抑制 → 生长上限复位。"""
        self.t = int(t)
        # (1) 信用收敛：近窗 Δw 绝对值均值低于阈 → protect 停增；反向信用解除
        for book_name, key, rec in self._iter_links():
            hist = self.credit_hist.get((book_name, key), [])
            if len(hist) >= self.conv_window:
                mean_abs = sum(abs(x) for x in hist) / len(hist)
                if mean_abs < self.eps_conv and not rec.get('protect', 0):
                    rec['protect'] = 1
                    self.protect_log.append({'t': self.t, 'key': key, 'on': 1})
                elif credit != 0 and hist and (hist[-1] * credit < 0) \
                        and rec.get('protect', 0):
                    rec['protect'] = 0
                    self.protect_log.append({'t': self.t, 'key': key, 'on': 0})
        # (2) 碎片化抑制：统计窗内新建锚点超阈 → 进入抑制期
        ag = getattr(self.contract.model, 'anchor_graph', None)
        if ag is not None:
            n_anchors = len(ag.anchors)
            prev = getattr(self, '_prev_anchor_count', n_anchors)
            if n_anchors > prev:
                for _ in range(n_anchors - prev):
                    self.anchor_births.append(self.t)
            self._prev_anchor_count = n_anchors
        self.anchor_births = [tb for tb in self.anchor_births
                              if self.t - tb <= self.frag_window]
        if len(self.anchor_births) > self.frag_max and self.t > self.suppress_until:
            self.suppress_until = self.t + self.frag_suppress
            cm = self.contract.concept_mgr()
            cm.adapt_thr = min(getattr(cm, 'thr_hi', 0.45),
                               getattr(cm, 'adapt_thr', 0.35) + 0.10)
        # (3) 每拍生长上限计数复位（实际节流由 allow_new_link/anchor 判定）
        self.new_links_this_step = 0
        return self.suppress_until > self.t

    # ------------------------------------------------------------------ #
    def suppress_new(self):
        """当前是否处于碎片化抑制期（禁止新建锚点）。"""
        return self.t <= self.suppress_until

    def allow_new_link(self):
        """每拍新增连接是否仍在预算内。"""
        if self.new_links_this_step >= self.max_new_links:
            return False
        self.new_links_this_step += 1
        return True

    def allow_new_anchor(self):
        """新建锚点是否被允许（抑制期或超每拍上限则否）。"""
        if self.suppress_new():
            return False
        recent = [tb for tb in self.anchor_births if tb == self.t]
        return len(recent) < self.max_new_anchors

    def summary(self):
        n_protect = sum(1 for _b, _k, rec in self._iter_links()
                        if rec.get('protect', 0))
        return {'n_protect': n_protect,
                'suppress_new': self.suppress_new(),
                'suppress_until': self.suppress_until,
                'births_in_window': len(self.anchor_births)}
