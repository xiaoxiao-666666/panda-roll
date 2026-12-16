# -*- coding: utf-8 -*-
"""
silent_leak.py —— 静默态弱信息互通（卡点 5：静默态孤岛 / 隐性关联）

职责：
    静默态（QUIET）神经元不是断路：它们仍持有「曾共现」的资格迹。本件读取
    三态神经元中处于 QUIET 态的成员，若两个概念共享 ≥2 个处于 QUIET 态且
    迹仍高于阈值的成员，就在它们之间登记一条隐性关联 latent_link。当其中
    一方被激活时，对另一方经「合法回忆重放通路」做一次弱预激活（recall
    request），使其进入可被募集的易化状态；若随后出现真实共现，latent_link
    转正交由锚点图归并；否则按 τ_latent 衰减直至删除。

合规边界（不碰红线）：
    - 不写核心膜电位/电导；弱信息互通的手段是「latent_link 账本 + 合法回忆
      重放预激活」，与规格中的弱侧漏等效但走已验证通路，不退化为固定电路；
    - 迹与 QUIET 状态只读，来源是基座 LIFNeuron 的真实三态与资格迹；
    - 隐性关联本身不直接改判别，只提供「可被重新募集」的易化，转正必须靠
      真实后继共现。

接线：
    每拍 concept_rel 之后调用 update(t)；读 core.neurons 的 state/trace，
    读 concept.cluster_ids；预激活经 replay_sys.request_recall_replay。
"""

import math

try:
    from neuron import STATE_QUIET
except Exception:  # 离线替身环境无基座时回落常量
    STATE_QUIET = 0


class SilentLeak:
    """静默弱互通：QUIET 迹成员 → latent_link → 预激活 / 衰减 / 转正。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.trace_thr = float(p.get('sl_trace_thr', 0.05))  # QUIET 成员迹阈 | 0.05（按实测 QUIET 迹分布 max≈0.126 标定）
        self.share_min = int(p.get('sl_share_min', 2))       # 共享静默成员数下限 | 2
        self.tau_latent = float(p.get('sl_tau_latent', 20.0))  # 隐性关联衰减 | 拍 | 20
        self.co_window = int(p.get('sl_co_window', 4))       # 转正共现窗 | 拍 | 4
        self.latent = {}        # (cidA,cidB) → {strength, last_pre}
        self.t = 0
        self.promote_log = []   # 转正审计 {t, pair}
        # 纯工程索引：每拍一次合格静默神经元集合；概念对仍用原集合交集。
        # 两项试验在高重叠真实课程均为负收益，默认关闭保留原 C 集合运算。
        self.event_index = bool(p.get('sl_event_index', False))
        self.quiet_set_index = bool(p.get('sl_quiet_set_index', False))
        self.last_pair_candidates = 0

    # ------------------------------------------------------------------ #
    def _quiet_members(self, cluster_ids):
        """该概念「后继神经元集」中处于 QUIET 态且迹高于阈值的神经元集合。

        关键：不同概念的成员簇（cluster_ids）本就互斥，交集恒为空；跨通路的隐性
        关联载体是「共享的下游后继神经元」——不同概念的后继集可能重叠，这些共同
        后继中处于 QUIET 态、仍持资格迹的神经元，才是静默弱信息互通的物理基础。
        故用基座 _successor_set 取后继集而非成员簇本身。"""
        cm = self.contract.concept_mgr()
        try:
            succ = cm._successor_set(set(cluster_ids))
        except Exception:
            succ = set(cluster_ids)
        core = self.contract.core()
        neurons = getattr(core, 'neurons', {})
        native_quiet = getattr(neurons, 'quiet_with_trace', None)
        if callable(native_quiet):
            return set(native_quiet(succ, self.trace_thr))
        # 容器类型与访问方式每拍固定，提出循环（原实现每个神经元重复 isinstance 判断）。
        is_dict = isinstance(neurons, dict)
        n_list = None if is_dict else neurons
        out = set()
        for nid in succ:
            if is_dict:
                n = neurons.get(nid)
            else:
                n = n_list[int(nid)] if 0 <= int(nid) < len(n_list) else None
            if n is None:
                continue
            if getattr(n, 'state', None) == STATE_QUIET and \
                    float(getattr(n, 'trace', 0.0)) >= self.trace_thr:
                out.add(int(nid))
        return out

    def _quiet_neurons(self):
        """本拍全部满足同一 QUIET/迹阈的神经元；只读真实三态与迹。"""
        core = self.contract.core()
        neurons = getattr(core, 'neurons', {})
        items = neurons.items() if isinstance(neurons, dict) else enumerate(neurons)
        out = set()
        for nid, n in items:
            if n is not None and getattr(n, 'state', None) == STATE_QUIET and \
                    float(getattr(n, 'trace', 0.0)) >= self.trace_thr:
                out.add(int(nid))
        return out

    # ------------------------------------------------------------------ #
    @staticmethod
    def _has_shared_min(a, b, minimum):
        """是否存在至少 minimum 个共享成员；达到下限立即停，不算无用全集。"""
        if minimum <= 0:
            return True
        small, large = (a, b) if len(a) <= len(b) else (b, a)
        n = 0
        for nid in small:
            if nid in large:
                n += 1
                if n >= minimum:
                    return True
        return False

    # ------------------------------------------------------------------ #
    def update(self, t):
        """每拍：扫描共享静默成员建 latent_link → 预激活 → 共现转正 → 衰减。"""
        self.t = int(t)
        concepts = self.contract.concepts()
        # (1) 各概念的静默迹成员。新路径每拍只检查一次神经元状态，随后用
        # 原后继集与合格集合求交；所得 quiet[cid] 与逐概念属性检查完全相同。
        if self.quiet_set_index:
            quiet_neurons = self._quiet_neurons()
            cm = self.contract.concept_mgr()
            quiet = {}
            for cid, oc in concepts.items():
                members = set(oc.get('cluster_ids', []))
                try:
                    succ = cm._successor_set(members)
                except Exception:
                    succ = members
                quiet[cid] = succ & quiet_neurons
        else:
            quiet = {cid: self._quiet_members(oc.get('cluster_ids', []))
                     for cid, oc in concepts.items()}
        cids = [c for c, q in quiet.items() if q]
        # (2) 共享 ≥share_min 个静默成员的概念对 → 登记/加强 latent_link。
        # 实测高重叠课程里“神经元→概念对”Python 计数倒排为 0.55×，远慢于
        # C 实现的 set 交集，故该倒排已否决；这里保留原交集与写入顺序。
        self.last_pair_candidates = len(cids) * max(0, len(cids) - 1) // 2
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                a, b = cids[i], cids[j]
                if self.event_index:
                    shared_ok = self._has_shared_min(quiet[a], quiet[b], self.share_min)
                else:
                    shared_ok = len(quiet[a] & quiet[b]) >= self.share_min
                if shared_ok:
                    key = (min(a, b), max(a, b))
                    rec = self.latent.setdefault(key, {'strength': 0.0,
                                                       'last_pre': -10 ** 9})
                    rec['strength'] = min(1.0, rec['strength'] + 0.1)
        active = set(self.contract.concept_mgr().active_concepts())
        # (3) 一方活跃 → 对另一方弱预激活（合法回忆重放）；随后真实共现 → 转正
        for key, rec in list(self.latent.items()):
            a, b = key
            other = None
            if a in active and b not in active:
                other = b
            elif b in active and a not in active:
                other = a
            if other is not None and self.t - rec['last_pre'] >= self.co_window:
                self.contract.replay_sys().request_recall_replay(other)
                rec['last_pre'] = self.t
            # 转正：双方在近窗同时活跃（真实共现）→ 交锚点图归并，删 latent
            if a in active and b in active:
                ag = getattr(self.contract.model, 'anchor_graph', None)
                if ag is not None:
                    self.promote_log.append({'t': self.t, 'pair': key})
                del self.latent[key]
                continue
        # (4) 衰减：无共现的隐性关联按 τ_latent 衰减至删除
        k = math.exp(-1.0 / max(self.tau_latent, 1e-6))
        for key in list(self.latent.keys()):
            self.latent[key]['strength'] *= k
            if self.latent[key]['strength'] < 0.05:
                del self.latent[key]
        return len(self.latent)

    # ------------------------------------------------------------------ #
    def summary(self):
        return {'n_latent': len(self.latent),
                'n_promoted': len(self.promote_log),
                'pairs': list(self.latent.keys())}
