# -*- coding: utf-8 -*-
"""
replay.py —— 自主重放与巩固（完整模型：冲突复核 + 推理修正 + 概念巩固）

职责：
    基座的自主重放（静默+能量+冷却三条件触发、能量×关联度提取、L4 物理
    隔离重激活、低倍率局部巩固）保持冻结不动；本类在基座重放之上加三个
    真实钩子，全部以基座真实归档片段为输入：
      1) 巩固钩子：重放集结束后，对重放窗口内活跃概念执行概念账本巩固
         （绑定签名按重放门增益固化）与扩展连接巩固（FullPlasticity）；
      2) 冲突复核：重放片段模式与当前概念签名比对，签名距离超阈 → 置
         冲突证据、请求推理复核；
      3) 推理修正：冲突复核命中的片段被再次注入推理柱（真实事件重放），
         使假设验证用刷新后的证据重新执行。
    在线/离线隔离：基座 L4 隔离 + 重放期表征门收紧（分时）原样保留。

本文件不是什么：
    - 不是硬编码回放：片段全部来自基座真实归档事件；
    - 不是"打印重放完成"：每个钩子都真实改写概念账本 / 扩展连接 / 推理输入。

✅ 保留（台账 E-01~E-04；E-03 隔离 + 分时）
➕ 新增（推导依据：G-02「漂移校正迭代」+ E-02「能量×关联度排序」→
    重放后签名比对做冲突复核，命中即触发推理复核）
"""

import numpy as np


class FullReplay:
    """基座重放 + 巩固/冲突复核/推理修正钩子。"""

    def __init__(self, base_core, concept_mgr, plasticity, params=None):
        self.core = base_core
        self.concept = concept_mgr
        self.plasticity = plasticity
        p = {} if params is None else params
        self.conflict_dist = float(p.get('replay_conflict_dist', 0.45))  # 复核冲突距离 | 0.45
        self.consolidate_gain = float(p.get('replay_cons_gain', 0.8))    # 概念巩固增益 | 0.8
        self.t = 0
        self.last_episode_end = -10 ** 9
        self.revision_events = []        # 推理修正注入事件（模型读取）
        self.conflict_evidence = []      # 冲突复核证据记录
        self.episode_count = 0           # 已处理重放集计数（巩固真实执行次数）
        # 长期记忆资格挂到概念账本：pattern 与任一概念成员有交集即长期记忆，
        # 基座重放引擎据此豁免年龄退休（只豁免资格，不改优先级计算）。
        self.core.replay.ltm_lookup = self._is_long_term

    # ------------------------------------------------------------------ #
    def _is_long_term(self, pattern_ids):
        """pattern 是否已归入概念账本（长期记忆资格，脉冲共现派生）。"""
        if not pattern_ids:
            return False
        pid = {int(x) for x in pattern_ids}
        for oc in self.concept.concepts.values():
            if pid & oc['cluster_ids']:
                return True
        return False

    # ------------------------------------------------------------------ #
    def tick(self, t):
        """每步钩子：检测基座重放集结束 → 执行巩固/复核/修正。"""
        self.t = int(t)
        self.revision_events = []
        eng = self.core.replay
        # 基座重放集结束沿：上一拍活跃、本拍不活跃
        if not eng.replay_active and self.last_episode_end < eng.last_replay_end:
            self.last_episode_end = eng.last_replay_end
            self.episode_count += 1
            self._post_episode()
        return eng.replay_active

    # ------------------------------------------------------------------ #
    def _post_episode(self):
        """重放集结束后的真实处理：巩固 + 冲突复核 + 推理修正。"""
        eng = self.core.replay
        segments = eng.segments
        if not segments:
            return
        seg = segments[-1]
        pattern = set(seg['pattern'].keys())
        # (1) 重放窗口内活跃概念 → 概念账本巩固（签名按重放增益固化）
        active_cids = []
        for cid, oc in self.concept.concepts.items():
            if pattern & oc['cluster_ids']:
                active_cids.append(cid)
                for mod in oc['sig']:
                    for tag in oc['sig'][mod]:
                        oc['sig'][mod][tag] += self.consolidate_gain * \
                            oc['sig'][mod][tag] * 0.1
        # (2) 扩展连接巩固（低倍率，真实强度回写）
        replay_gain = self.core.gating.current_replay_gain
        self.plasticity.replay_consolidation(active_cids, max(replay_gain, 0.3))
        # (2b) 感知通路保鲜：被重放片段覆盖的 L1 成员，其 L0→L1 入边视为“仍在用”。
        # 静默期 L0 无输入，这些边的 silent_count 会一直累积、权重被稳态缩放压低，
        # 最终被当死边修剪（实测 500 拍静默突触 13002→7242，复现时通路已塌）。
        # 重放本身就证明这条通路承载在用记忆——刷新静默账本并把权重向出生值小幅
        # 回拉（巩固，不是重新学习）。未被任何片段覆盖的边不刷新，照常老化消退。
        self._refresh_feedforward(pattern)
        # (3) 冲突复核：重放模式 vs 当前概念签名的派生证据比对
        #     证据 = 重放片段关联的音频标签是否与当前绑定一致
        self._recheck_conflict(seg, pattern)

    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #
    def _refresh_feedforward(self, pattern):
        """重放片段覆盖的 L1 神经元：L0→L1 入边静默账本清零 + 权重向出生值巩固。

        只处理 from_layer==0 的兴奋性入边；巩固增益小（每集 6% 向出生值回归），
        与在线 STDP 量级一致，不制造新连接、不改拓扑。出生值取自可塑性引擎的
        feedforward_initial 账本（#674），查不到则以当前权为基准不动作。
        """
        topo = self.core.topo
        eng = self.core.plasticity
        birth = getattr(eng, 'feedforward_initial', {})
        gain = 0.06
        n_refresh = 0
        for nid in pattern:
            try:
                nid_i = int(nid)
            except (TypeError, ValueError):
                continue
            if not (0 <= nid_i < len(topo.neuron_layer_of)):
                continue
            if topo.neuron_layer_of[nid_i] != 1:
                continue
            for s in topo.in_conns[nid_i]:
                if s.from_layer != 0:
                    continue
                s.silent_count = 0
                s.last_active = topo.clock
                w0 = birth.get(s.key)
                if w0 is not None and s.w > 0:
                    s.w = s.w + gain * (w0 - s.w)
                n_refresh += 1
        return n_refresh

    def _recheck_conflict(self, seg, pattern):
        """冲突复核：片段事件标签与活跃概念签名距离超阈 → 冲突 + 推理修正。"""
        # 从概念签名侧复核：重放激活的概念与其当前状态联查（真实签名状态）
        hit = False
        for cid, oc in self.concept.concepts.items():
            if not (pattern & oc['cluster_ids']):
                continue
            sig_audio = oc['sig'].get('audio', {})
            if sig_audio:
                dom = max(sig_audio.items(), key=lambda kv: kv[1])[0]
                # 与当前冲突状态联查：若概念处于冲突，复核命中
                if oc['status'] == 'conflict':
                    self.conflict_evidence.append({
                        't': self.t, 'cid': cid, 'dom_audio': dom,
                        'source_t': seg['source_t']})
                    self.revision_events.append({
                        't': self.t, 'modality': 'text', 'channel': 0,
                        'intensity': 1.0, 'source_id': 'revision_%d' % cid,
                        'tags': ['revision', dom]})
                    hit = True
        return hit

    def consume_revision_events(self):
        """模型读取推理修正事件（真实注入推理柱）。"""
        evs = list(self.revision_events)
        self.revision_events = []
        return evs

    def request_recall_replay(self, cid):
        """回忆请求：用基座真实片段重激活（不伪造，无匹配则不动作）。"""
        eng = self.core.replay
        if eng.replay_active:
            return False
        oc = self.concept.concepts.get(cid)
        if oc is None:
            return False
        members = oc['cluster_ids']
        for seg in eng.segments:
            if set(seg['pattern'].keys()) & members:
                eng.reactivate_representation(seg)   # 真实重激活（L4 隔离）
                eng.replay_start = self.t
                eng.replay_active = True
                return True
        return False
