# -*- coding: utf-8 -*-
"""
permanence.py —— 对象恒常调度（卡点 2：输入消失后表征维持）

职责：
    对象在视野/听觉中消失后，不让其表征一拍溃散。本件为每个近期活跃概念
    维护一条恒常电荷 h_g：对象活跃时充电，消失后按 τ_h 指数衰减；在 h_g 尚未
    退出之前，周期性经「合法回忆重放通路」（replay.request_recall_replay）
    重激活该概念，使其表征被反复唤起而非立即消散。恒常容量有上限，新对象
    到来时按 h_g 最低者让位。

合规边界（不碰红线）：
    - 不写核心膜电位/电导/突触权重；维持手段是「调度回忆重放」这一已验证
      合法通路（经 p_recall 通路、受门控与量子释放约束），与人工 remind 同性质；
    - h_g 是外围调度账本，不是核心状态变量；对象的深层表征仍由基座 LIF 决定；
    - 不硬编码对象身份：只对「近期真实活跃过」的概念充电，来源是真实活性。

接线：
    每拍 concept_rel 之后调用 update(t)；读取 concept 活性，调用 replay_sys
    的 request_recall_replay。active_kept() 供推理/输出读取当前被恒常维持的
    对象集合（这些对象即使本拍无输入也应保留在候选中）。
"""


class Permanence:
    """对象恒常：h_g 充放电 + 合法回忆重放维持 + 容量让位。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.tau_h = float(p.get('pm_tau_h', 40.0))        # 恒常衰减时间常数 | 拍 | 40
        self.h_inc = float(p.get('pm_h_inc', 0.15))        # 活跃充电增量 | 0.15
        self.h_max = float(p.get('pm_h_max', 1.0))         # 电荷上限 | 1.0
        self.h_exit = float(p.get('pm_h_exit', 0.1))       # 退出阈 | 0.1
        self.capacity = int(p.get('pm_capacity', 4))       # 恒常容量 | 对象 | 4
        self.replay_period = int(p.get('pm_replay_period', 8))  # 维持重放周期 | 拍 | 8
        self.h_g = {}               # cid → 恒常电荷
        self.last_replay = {}       # cid → 上次维持重放拍
        self.t = 0
        self.kept_log = []          # 维持审计 {t, cid, h_g}

    # ------------------------------------------------------------------ #
    def update(self, t):
        """每拍：活跃充电 → 衰减 → 容量让位 → 到期回忆重放维持。"""
        self.t = int(t)
        concepts = self.contract.concepts()
        active = set(self.contract.concept_mgr().active_concepts())
        # (1) 活跃对象充电（真实活性驱动）
        for cid in active:
            self.h_g[cid] = min(self.h_max, self.h_g.get(cid, 0.0) + self.h_inc)
        # (2) 全部电荷按 τ_h 衰减（活跃者净增、消失者净减）
        import math
        k = math.exp(-1.0 / max(self.tau_h, 1e-6))
        for cid in list(self.h_g.keys()):
            self.h_g[cid] *= k
            if self.h_g[cid] < self.h_exit and cid not in active:
                # 电荷耗尽且不再活跃 → 退出恒常，转长时记忆待检索
                del self.h_g[cid]
                self.last_replay.pop(cid, None)
        # (3) 容量让位：超出容量时按 h_g 最低者退出（新对象优先）
        if len(self.h_g) > self.capacity:
            order = sorted(self.h_g.items(), key=lambda kv: kv[1])
            for cid, _h in order[:len(self.h_g) - self.capacity]:
                if cid not in active:
                    del self.h_g[cid]
                    self.last_replay.pop(cid, None)
        # (4) 消失但电荷未退出的对象：周期性经合法回忆重放通路重激活
        eng = self.contract.replay_sys()
        for cid, h in self.h_g.items():
            if cid in active:
                continue
            if self.t - self.last_replay.get(cid, -10 ** 9) >= self.replay_period:
                if cid in concepts:
                    eng.request_recall_replay(cid)
                    self.last_replay[cid] = self.t
                    self.kept_log.append({'t': self.t, 'cid': cid,
                                          'h_g': round(h, 4)})
        return len(self.h_g)

    # ------------------------------------------------------------------ #
    def active_kept(self):
        """当前被恒常维持的对象集合（含本拍无输入但电荷未退出者）。"""
        return set(self.h_g.keys())

    def charge_of(self, cid):
        return float(self.h_g.get(cid, 0.0))

    def summary(self):
        return {'n_kept': len(self.h_g),
                'charges': {c: round(h, 3) for c, h in self.h_g.items()},
                'n_replays': len(self.kept_log)}
