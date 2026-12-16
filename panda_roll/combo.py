# -*- coding: utf-8 -*-
"""combo.py —— L2 组合层（分层抽象）

定位：挂在 L1 概念之上的第二层表征。它不是一个字典，而是一组**同类 LIF
脉冲神经元**：膜电位、阈值、复位规则与主链完全同构，只是输入换成"下层概念
的脉冲发放"而不是感觉前端事件。

三条硬约束（与主链红线一致）：
  1. 同类 LIF：v = v*decay + I；v >= th → 发放，v = 0。参数与主链同量级。
  2. 事件共现驱动生长：只有两个下层概念在时间窗内先后发放，才占用一个单元；
     不共现的对永远没有单元，所以不会混。
  3. 复用是特性不是缺陷：同一子概念可以同时属于多个组合单元（B 既在 AB 也在
     BC），这正是"共享权重可以、但要能分开"在层级上的形态——共享的是子概念，
     分开的是组合身份。

不做的事：不对概念做聚类、不算向量距离、不做任何全局拟合。
"""
import math


class ComboUnit:
    """一个组合神经元（同类 LIF）。"""
    __slots__ = ('uid', 'parts', 'v', 'born', 'last_spike', 'hits', 'last_used')

    def __init__(self, uid, parts, t):
        self.uid = uid
        self.parts = parts          # (cid_a, cid_b)，a < b
        self.v = 0.0
        self.born = t
        self.last_spike = -1
        self.hits = 0               # 累计共现命中次数
        self.last_used = t


class ComboLayer:
    """L2 组合层：容量有界、事件驱动分配、长期不用回收。"""

    def __init__(self, cap=128, window=8, decay=0.85, th=1.0,
                 ttl=200, min_hits=3):
        self.cap = int(cap)              # 单元上限 | 个 | 128
        self.window = int(window)        # 共现时间窗 | 拍 | 8
        self.decay = float(decay)        # 膜电位衰减（与主链同量级）| 0.85
        self.th = float(th)              # 发放阈值（与主链同量级）| 1.0
        self.ttl = int(ttl)              # 未使用回收寿命 | 拍 | 200
        self.min_hits = int(min_hits)    # 判"组合概念成立"的最小命中 | 3
        self.units = {}                  # uid → ComboUnit
        self.pair2uid = {}               # (a,b) → uid
        self._next = 1
        self.t = 0
        self._recent = []                # [(t, cid)]，最近 window 拍内发放过的概念

    # ---------------------------------------------------------------- #
    def _touch(self, cid, t):
        self._recent.append((t, cid))
        horizon = t - self.window
        while self._recent and self._recent[0][0] < horizon:
            self._recent.pop(0)

    def _alloc(self, pair, t):
        """占用一个空闲单元；满了就回收最久未用的（有界自生长）。"""
        if len(self.units) >= self.cap:
            # 回收优先级：最久没用 → 命中次数最少
            victim = min(self.units.values(),
                         key=lambda u: (u.last_used, u.hits))
            self.pair2uid.pop(victim.parts, None)
            del self.units[victim.uid]
        uid = self._next
        self._next += 1
        self.units[uid] = ComboUnit(uid, pair, t)
        self.pair2uid[pair] = uid
        return self.units[uid]

    # ---------------------------------------------------------------- #
    def step(self, active_cids, t=None):
        """推进一拍：返回本拍发放的组合单元 uid 列表。

        active_cids：本拍下层（L1）发放的概念 id 集合。层与层之间只有脉冲，
        没有"标签"或"概率"。
        """
        if t is not None:
            self.t = int(t)
        t = self.t
        spikes = []
        # 快照：遍历期间会往 _recent 追加，必须先把旧窗口拍下来
        snapshot = list(self._recent)
        # 1) 登记本拍发放的下层概念，并与窗口内的旧发放配对
        for cid in active_cids:
            for (_t_old, cid_old) in snapshot:
                if cid_old == cid:
                    continue
                pair = (cid_old, cid) if cid_old < cid else (cid, cid_old)
                uid = self.pair2uid.get(pair)
                if uid is None:
                    continue        # 没共现过的对不新开单元，交给下一拍再配对
                self.units[uid].hits += 1
                self.units[uid].last_used = t
            self._touch(cid, t)
        # 2) 新共现：本拍新出现的 cid 与窗口内不同 cid 的组合，若从未分配就生长
        cur = set(active_cids)
        olds = {c for (_tt, c) in self._recent if c not in cur}
        for a in cur:
            for b in olds:
                pair = (a, b) if a < b else (b, a)
                if pair in self.pair2uid:
                    continue
                u = self._alloc(pair, t)
                u.hits = 1
        # 3) 同类 LIF 推进：本拍（含窗口内）两端都发放过的单元获得输入 1.0
        #    为什么用窗口而不是同拍：下层概念是先后发放的（A 在第 k 拍、B 在第 k+1 拍），
        #    要求同拍会让所有组合永远充不了电。窗口内共现才是"同一件事的两个部分"。
        win_cids = {c for (_tt, c) in self._recent}
        interfered = set()
        for pair, uid in self.pair2uid.items():
            if pair[0] in win_cids and pair[1] in win_cids:
                interfered.add(uid)
        for uid, u in list(self.units.items()):
            if t - u.last_used > self.ttl:
                self.pair2uid.pop(u.parts, None)
                del self.units[uid]
                continue
            I = 1.0 if uid in interfered else 0.0
            u.v = u.v * self.decay + I
            if u.v >= self.th:
                u.v = 0.0
                u.last_spike = t
                spikes.append(uid)
        return spikes

    # ---------------------------------------------------------------- #
    def concepts(self):
        """已成立的组合概念（命中次数过门槛），按 uid 排序。"""
        return {u.uid: {'parts': u.parts, 'hits': u.hits, 'born': u.born}
                for u in sorted(self.units.values(), key=lambda x: x.uid)
                if u.hits >= self.min_hits}

    def respond(self, pair):
        """查询某个概念对是否已有单元（用于"不混"判据）。"""
        uid = self.pair2uid.get(pair)
        return None if uid is None else self.units[uid]

    def stats(self):
        return {'units': len(self.units), 'cap': self.cap,
                'established': len(self.concepts()),
                'pair2uid': len(self.pair2uid)}
