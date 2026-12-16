# -*- coding: utf-8 -*-
"""
model.py —— 完整 TENN 总装（感知→概念→记忆→注意→推理→重放→输出 闭环）

职责：
    把冻结基座与上层认知（感知/概念/工作记忆/注意/推理/重放钩子/扩展
    可塑性/四路输出）按固定顺序接成闭环。每一拍真实更新所有相关状态：
      1. 感知事件形成（外部原始信号 → 事件）
      2. 注意竞争（新异/显著/目标/冲突 → 连续增益）
      3. 全模型门控（各门增益真实计算）
      4. 内生通路竞争（流量/能量/量子释放）
      5. 事件注入（外生事件 × 模态增益 × 输入门 × 通路放行；
         内生事件 = 工作记忆刷新 + 回忆线索 + 推理结论 + 复核注入）
      6. 基座 forward（真实脉冲动力学全链路）
      7. 重放钩子（巩固/冲突复核/推理修正）
      8. 概念形成与绑定（真实共现）
      9. 工作记忆更新（保持/刷新/竞争/遗忘）
     10. 推理柱推进（假设→验证→结论，证据来自概念账本）
     11. 扩展可塑性（迹/时序因果/门控固化/延迟信用/稳态/修剪）
     12. 输出执行（门控放行后产出语言/语音/音频/图像文件）
    禁止模块各自为政：全部状态经由 model 共享引用逐拍互读互写。

本文件不是什么：
    - 不是验证台：所有机制真实回写并被下一拍读取；
    - 不是脚手架：脚手架只在 main.py（注入输入与打印观测）。

✅ 保留（基座全部已验证机制 + 台账 E-02/G-03/H-01 规律）
➕ 新增（推导依据：各上层模块的文件头已注明）
"""

import os
from collections import deque

import numpy as np

from base_memory import BaseMemoryCore
from perception import (PerceptionLayer, TXT_BASE, TXT_N, VIS_BASE, AUD_BASE, VIS_N, AUD_N,
                        SHAPE_BASE, SHAPE_N, COLOR_BASE, COLOR_N,
                        COLOR2_BASE, WIDE_L0_SIZE, COLOR_BANK_BASES, COLOR3_BASE,
                        COLOR4_BASE, WIDE4_L0_SIZE, L0_SIZE, WIDE_COLOR_N,
                        WIDE_TXT_N, WIDE_TXT_BASE, WIDE_SHAPE_BASE,
                        WIDE_COLOR_BASE, WIDE_COLOR_BANK_BASES, WIDE_TXT_L0_SIZE)
from concept import ConceptFormation
from working_memory import WorkingMemory
from reasoning import ReasoningEngine
from chain_reasoning import ChainReasoner
from attention import AttentionScheduler
from gating import FullGating
from pathway import FullPathwayScheduler
from plasticity import FullPlasticity
from replay import FullReplay
from output_language import LanguageOutput
from output_speech import SpeechOutput
from output_audio import AudioOutput
from output_vision import VisionOutput


def _djb2(s):
    """确定性字符串哈希（跨进程稳定）。"""
    h = 5381
    for ch in str(s):
        h = ((h * 33) + ord(ch)) & 0x7FFFFFFF
    return h


def _color_blocks():
    """16 槽颜色码本：AG(2,4) 仿射平面的 20 条线（S(2,4,16) Steiner 系）。

    为什么不用"4 槽连续窗"：16 个颜色要挤进 16 个槽、每色 4 个脉冲，连续窗
    平均每个槽被 4 个颜色共用，且 16 对颜色的窗口重叠 3/4 —— 同形不同色在
    装配层就天然被拉平（实测 128 身份需求时残余 4% 落不住/2% 串扰，都是这种
    近邻色对）。仿射平面的 16 条线两两最多交 1 点，即任意两色的码字重叠 ≤1/4，
    在"每色 4 脉冲、共 16 槽"的硬约束下这是最大可分编码。
    """
    mul = [[0, 0, 0, 0],
           [0, 1, 2, 3],
           [0, 2, 3, 1],
           [0, 3, 1, 2]]
    blocks = []
    for m in range(4):                       # 4 个有限斜率 × 4 条平行线
        for c in range(4):
            blocks.append(tuple(4 * x + (mul[m][x] ^ c) for x in range(4)))
    for c in range(4):                       # 竖直斜率
        blocks.append(tuple(4 * c + y for y in range(4)))
    return blocks


_COLOR_BLOCKS = _color_blocks()


class TENNModel:
    """完整 TENN 总装：视听说闭环 + 概念/记忆/推理/输出。"""

    def __init__(self, out_dir='outputs', seed=None, core_overrides=None):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        # core_overrides 仅扩容量（layer_sizes/连接上限/并发槽位），中心动力学规则不变；
        # None 时与冻结基线完全一致。
        _ov0 = dict(core_overrides or {})
        if bool(_ov0.get('native_backend', False)):
            # 显式原生后端：后续 Concept/WM/Gating/Replay 全部在构造时绑定这同一实例。
            from native_backend import NativeBaseCore
            self.core = NativeBaseCore(overrides=core_overrides, seed=seed)
        else:
            self.core = BaseMemoryCore(overrides=core_overrides, seed=seed)
        # 感知层参数透传：开放域开关（默认关 → 旧课程编码逐位不变）。
        # 只影响表层编码（标签集合 / 通道分配），不动 LIF/可塑性/闸门任何数值规则。
        _ov = dict(core_overrides or {})
        _pp = {}
        for _k in ('open_geo', 'open_pitch', 'geo_chan_n', 'pitch_oct_step',
                   'pitch_ref_hz', 'pitch_bin_lim', 'txt_anchor_dim', 'open_color',
                   'vis_h', 'vis_w', 'wide_color', 'wide_txt',
                   'cr_text_align', 'cr_text_arbitrate', 'cr_text_corrective',
                   'cr_maintenance_index', 'cr_trace_link_index',
                   'cr_successor_node_index'):
            if _k in _ov:
                _pp[_k] = _ov[_k]
        # 音频前端可调项（#713）：同时声源上限等。原白名单漏掉 audio_* 一组，
        # core_overrides 里写 audio_max_voices=3 会被静默丢弃，编码器仍按默认 2 个
        # 声源工作（实测传入 3、编码器里读到 2，三音和弦只解出 2 个音高）。
        for _k in ('audio_sr', 'audio_frame', 'audio_max_voices', 'audio_peak_gap',
                   'audio_harm_tol', 'audio_harm_amp', 'audio_timbre_rich',
                   'audio_peak_rel', 'rhythm_period'):
            if _k in _ov:
                _pp[_k] = _ov[_k]
        self.perception = PerceptionLayer(_pp)
        self.open_pitch = bool(_pp.get('open_pitch', False))
        # 颜色群体码开关（默认关 → 旧单槽颜色编码逐位不变）。
        # 为什么需要：单槽颜色编码一拍只给 1 个 L0 脉冲，L1 拿到的突触前脉冲只有
        # 1 个，颜色几乎不进入装配（实测 L1=96/512/2048 三档下"同形状不同色"
        # 的识别率都卡在 10%~29%，加宽无效——瓶颈是驱动个数不是神经元数量）。
        # 开启后颜色用 4 槽循环窗（与音频稀疏码同思路），颜色才真正有装配可用。
        self.open_color = bool(_pp.get('open_color', False))
        # 宽色域开关（默认关 → 旧课程逐位不变）。取值语义：
        #   False/0 → 只在第一组 16 槽（颜色 1..16，身份上限 8×16=128）
        #   True/1  → 追加第二组（颜色 17..32，身份上限 256，L0 88→104）
        #   2/3/4   → 继续追加第三/第四组（颜色 33..64，身份上限 384/512，
        #             L0 104→120→136）。各组基址见 perception.COLOR_BANK_BASES。
        # 为什么扩颜色而不是扩形状：颜色是像素标签的精确编码（零噪声），多边形边数
        # 在栅格上数不准（32×32 实测 n=5..12 全落在 6/8/9/10/13 且互相撞）。
        _wc = _pp.get('wide_color', False)
        if _wc is True:
            self.color_banks = 2
        elif _wc is False or _wc in (0, None):
            self.color_banks = 1
        else:
            self.color_banks = max(1, min(len(COLOR_BANK_BASES), int(_wc)))
        self.wide_color = self.color_banks > 1
        self.color_degraded = 0      # 颜色越界降级计数（异常输入降级证据，非静默丢弃）
        # 宽文本布局（默认关 → 旧 0..87 编号与 20 通道一个不动）：
        # TXT 从 20 槽扩到 32 槽，词改用两槽无序组合码（C(32,2)=496 个码字），
        # 解决"第 21 个词起被 span 检查静默丢弃、看词说形状掉到 55%"。
        # 打开后 shape/color 区整体后移：txt 44..75 / shape 76..83 / color 84..147。
        self.wide_txt = bool(_pp.get('wide_txt', False))
        self.txt_n = WIDE_TXT_N if self.wide_txt else TXT_N
        self.txt_base = WIDE_TXT_BASE if self.wide_txt else TXT_BASE
        self.sh_base = WIDE_SHAPE_BASE if self.wide_txt else SHAPE_BASE
        self.color_bases = WIDE_COLOR_BANK_BASES if self.wide_txt else COLOR_BANK_BASES
        if self.wide_txt:
            # 宽文本已把 4 组颜色槽一并排好，L0 = 84 + 16*banks
            self.wide_l0 = self.color_bases[self.color_banks - 1] + COLOR_N
        elif self.color_banks <= 1:
            self.wide_l0 = None
        elif self.color_banks == 2:
            self.wide_l0 = WIDE_L0_SIZE
        else:
            self.wide_l0 = WIDE4_L0_SIZE if self.color_banks == 4 else \
                L0_SIZE + WIDE_COLOR_N * (self.color_banks - 1)
        self.concept = ConceptFormation(self.core, _pp)
        self.wm = WorkingMemory(self.core, self.perception, {})
        self.attention = AttentionScheduler({}, self.core.rng)
        self.gating = FullGating(self.core, {})
        self.gating.bind_concept_manager(self.concept)
        self.pathway = FullPathwayScheduler({}, self.core.rng)
        self.plasticity = FullPlasticity({})
        self.concept.bind_plasticity(self.plasticity)
        self.replay = FullReplay(self.core, self.concept, self.plasticity, {})
        self.reasoning = ReasoningEngine({}, self.core.rng)
        self.chain_reasoner = ChainReasoner(self)
        self.lang = LanguageOutput({})
        self.speech = SpeechOutput({})
        self.audio_out = AudioOutput({})
        self.vision_out = VisionOutput({})
        self.wm.bind_concept_manager(self.concept)
        # ---- 运行状态 ----
        self.t = 0
        self.last_question_tokens = []
        self.question_active = False
        self.internal_on = True               # 巩固期关闭内生注入 → 真实静默
        self.gate_overrides = {}              # 扰动验收：门控覆写
        self.seen_sources = set()
        self.seen_order = deque()             # 熟悉度窗口 FIFO（有界，见 _modality_signals）
        self.queried_audio_tags = ['low', 'onset']
        self.last_conclusion = None
        self.produced_for = set()
        self.credit_step = None
        self.credit_value = 0
        self.log = []
        self.external = {}

    # ------------------------------------------------------------------ #
    def step(self, t, external):
        """完整一拍（固定顺序，全模块真实互读互写）。"""
        self.t = int(t)
        self.external = dict(external or {})
        # (1) 感知事件形成
        events = self.perception.process(self.t, external)
        # (1.5) 提问检测 / 命名学习 / 查询音频标签跟踪（真实事件驱动）
        txt_tokens = [e['source_id'] for e in events if e['modality'] == 'text']
        if txt_tokens:
            if 'which' in txt_tokens and 'matches' in txt_tokens:
                self.last_question_tokens = list(txt_tokens)
                self.question_active = True
                for slot in self.wm.slots:      # 新问题到来：解除旧目标保护
                    slot['goal'] = False
            for cid in self.concept.active_concepts():
                for tok in txt_tokens:
                    self.lang.learn_name(self.t, cid, tok)
        aud_tags = [tg for e in events if e['modality'] == 'audio'
                    for tg in e['tags'] if tg in ('low', 'mid', 'high')]
        if aud_tags:
            self.queried_audio_tags = list(set(aud_tags))
        # (2) 注意竞争（真实信号 → 连续增益）
        novelty, salience = self._modality_signals(events)
        goals = {'thought': 1.0 if (self.question_active and self.last_conclusion is None) else 0.0,
                 'recall': 1.0 if self._recall_requested() else 0.0,
                 'text': 0.6 if self.question_active else 0.0}
        att_gains = self.attention.step(self.t, {
            'novelty': novelty, 'salience': salience, 'goal_priority': goals,
            'conflict': bool(self.concept.conflict_concepts())})
        # (3) 全模型门控（各门真实增益）
        per_mod_strength = {'vis': sum(e['intensity'] for e in events if e['modality'] == 'vision'),
                            'aud': sum(e['intensity'] for e in events if e['modality'] == 'audio'),
                            'txt': sum(e['intensity'] for e in events if e['modality'] == 'text')}
        for key in ('vis', 'aud', 'txt'):
            self.gating.input_gate(key, [per_mod_strength[key]])
        # 推理门：推理柱活跃 / 提问待答 → 连续增益（真实计算，被推理柱逐拍读取）
        reason_signal = 1.0 if (self.question_active or self.reasoning.stage != 'idle'
                                or (getattr(self, 'chain_reasoner', None) is not None
                                    and self.chain_reasoner.active)) else 0.0
        self.gating.reasoning_gate([reason_signal])
        # 记忆读写门：绑定证据与回忆请求强度 → 连续增益
        self.gating.memory_write_gate([float(len(self.concept.active_concepts()))])
        self.gating.memory_read_gate([float(self._recall_requested())])
        self.gating.concept_bind_gate([float(len(self.concept.active_concepts())) * 0.5])
        # 门控覆写（扰动验收）：在门控计算后、下游读取前生效
        for k, v in self.gate_overrides.items():
            self.gating.gains[k] = v
        # (4) 内生通路竞争
        traffic = {'p_in_vis': per_mod_strength['vis'], 'p_in_aud': per_mod_strength['aud'],
                   'p_in_txt': per_mod_strength['txt'],
                   'p_recall': float(self._recall_requested()),
                   'p_thought': float(self.reasoning.stage != 'idle'),
                   'p_out_vis': float(self._output_requested('vis')),
                   'p_out_aud': float(self._output_requested('aud')),
                   'p_out_speech': float(self._output_requested('speech')),
                   'p_out_lang': float(self._output_requested('lang'))}
        mean_w = {'p_out_vis': self._mean_link_w(self.plasticity.output_links),
                  'p_out_aud': 0.5, 'p_out_speech': 0.5, 'p_out_lang': 0.5}
        self.pathway.step(self.t, traffic, mean_w)
        # (5) 内生事件（工作记忆刷新 / 回忆线索 / 推理结论 / 复核注入）
        internal_events = []
        if self.internal_on:
            internal_events += self.wm.refresh_events(self.t)
            internal_events += self._recall_events()
            internal_events += self.replay.consume_revision_events()
        concl_ev = self._conclusion_events()
        if concl_ev:
            internal_events += concl_ev
        # (6) 事件注入：外生（模态增益×输入门×通路放行）+ 内生（读门/思考门×通路）
        # 注意串行化（同场多对象）：同拍 ≥2 个视觉对象时，逐拍轮换只放行一个焦点
        # 对象进核心，其余对象本拍不注入（由对象恒常回环保持）。这样不同对象在
        # 不同拍被聚焦，各自的 L1 表征独立生长，不被同拍共现绑成一簇——这是复现
        # 时能选择性激活单个对象的前提。单对象每拍仅 1 个 vision 事件，不触发，
        # 行为零变化。纯脉冲门控路由，不改 LIF/共现生长/归并公式。
        _vis_idx = [i for i, e in enumerate(events) if e['modality'] == 'vision']
        _focus = -1
        if len(_vis_idx) > 1:
            _focus = _vis_idx[t % len(_vis_idx)]
        l0_map = {}
        total_int = 0.0
        for ei, e in enumerate(events):
            mod = e['modality']
            if mod == 'vision' and _focus >= 0 and ei != _focus:
                continue
            pw_name = {'vision': 'p_in_vis', 'audio': 'p_in_aud', 'text': 'p_in_txt'}[mod]
            if not self.pathway.release(pw_name, v_pre=-50.0):
                continue
            mod_key = {'vision': 'vis', 'audio': 'aud', 'text': 'txt'}[mod]
            gain = att_gains.get(mod, 0.1) * self.gating.gains['in_' + mod_key]
            if gain <= 0.02:
                continue
            cnt = 1 + (1 if e['intensity'] >= 0.5 else 0)
            base = {'vision': VIS_BASE, 'audio': AUD_BASE, 'text': self.txt_base}[mod]
            if mod == 'audio':
                self._inject_audio_band(l0_map, e, cnt)
            elif mod == 'text' and e.get('channels'):
                # 宽文本两槽组合码：同一词的 a/b 两槽各发一次（与颜色 4 槽窗同档驱动）
                for ch in e['channels']:
                    self._spread_inject(l0_map, base, int(ch), cnt, 'text')
            else:
                self._spread_inject(l0_map, base, int(e['channel']), cnt, mod)
            # 前端感知编码层追加槽：形状类别 / 颜色编号各自注入独立 L0 输入槽
            # （表层脉冲事件编码；经现有 L0→L1 接线与 STDP 共现生长被募集，不写中心硬连接）。
            if mod == 'vision':
                self._spread_inject(l0_map, self.sh_base, int(e.get('shape_idx', 0)),
                                    cnt, 'shape')
                if self.open_color:
                    # 颜色群体码（S(2,4,16) 码本）：颜色号 b → 4 槽码字，任意两色
                    # 重叠 ≤1 槽，16 色共用 16 槽、每色 4 个突触前脉冲（与形状/
                    # 音频驱动量同档）。颜色因此才可能在装配层长出独立通路。
                    #
                    # 宽色域（wide_color，默认关）：颜色号 17..32 落到尾部第二组
                    # 16 个槽（COLOR2_BASE），旧 0..87 通道编号一个不动 —— 旧课程
                    # 逐位不变，同时把"可区分身份数"从 8 形状×16 色=128 抬到 256。
                    # 颜色是像素标签派生的精确编码（不经过几何估计），零噪声，
                    # 所以扩身份空间走颜色比走多边形可靠（多边形边数在栅格上数不准）。
                    b = int(e.get('color_id', 1)) - 1
                    w = max(2, cnt)
                    bank, off = divmod(max(0, b), COLOR_N)
                    if bank >= self.color_banks:
                        # 颜色号超出当前已开的组数：自主降级（绝不越界、绝不崩）。
                        self.color_degraded += 1
                        if self.color_banks == 1 and bank > 1:
                            # 单组布局下颜色 >32 没有任何槽可承载 → 丢弃该色证据
                            continue
                        # 回落最近一组（颜色组间重叠，可区分性下降但通路仍活）
                        bank = self.color_banks - 1
                    bank_base = self.color_bases[bank]
                    for cid in _COLOR_BLOCKS[off % len(_COLOR_BLOCKS)]:
                        cid = bank_base + (cid % COLOR_N)
                        l0_map[cid] = l0_map.get(cid, 0) + w
                else:
                    self._spread_inject(l0_map, self.color_bases[0],
                                        int(e.get('color_id', 1)) - 1, cnt, 'color')
            total_int += e['intensity']
        for e in internal_events:
            if e.get('source_id', '').startswith('recall'):
                if not self.pathway.release('p_recall', v_pre=-50.0):
                    continue
                gain = att_gains.get('recall', 0.1) * self.gating.gains['mem_read']
            elif e.get('source_id', '').startswith('conclusion'):
                if not self.pathway.release('p_thought', v_pre=-50.0):
                    continue
                gain = att_gains.get('thought', 0.1) * self.gating.gains['reason']
            else:
                if not self.pathway.release('p_thought', v_pre=-50.0):
                    continue
                gain = att_gains.get('thought', 0.1) * self.gating.gains['mem_read']
            if gain <= 0.02:
                continue
            chans = e.get('channels')
            if chans:
                # 宽文本组合码：两槽都注入（内生结论事件也走这条）
                for ch in chans:
                    self._spread_inject(l0_map, self.txt_base,
                                        int(ch) - TXT_BASE, 1, 'text')
            else:
                rel = int(e['channel']) - TXT_BASE
                self._spread_inject(l0_map, self.txt_base, rel, 1, 'text')
            total_int += e['intensity']
        # (6.5) 在线/离线分时：新外生输入到达时中断进行中的离线重放
        # （在线表征优先，重放让位；下一静默期按冷却重新触发）
        if external and self.core.replay.replay_active:
            self.core.replay.replay_active = False
            self.core.replay.last_replay_end = self.t
        # (7) 基座推进（真实动力学）
        self.core.step_inject(self.t, l0_map, total_int)
        self.core.forward()
        # (8) 重放钩子（巩固/冲突复核/推理修正，真实片段）
        self.replay.tick(self.t)
        # (9) 概念形成与绑定（真实共现：传入事件近窗含历史时间戳）
        self.concept.update(self.t, self.perception.recent_events(80))
        # (10) 工作记忆更新
        self.wm.update(self.t, self.concept)
        self.wm.write_candidates(self.t, self.concept)
        # (11) 推理柱推进（证据来自概念账本真实派生）
        self._drive_reasoning()
        # (12) 扩展可塑性（迹/门控固化/延迟信用/稳态/修剪）
        self._drive_plasticity()
        # (13) 输出执行（门控放行后真实产出）
        self._drive_outputs()
        # (14) 门控指标与日志
        self.gating.update_metrics({
            't': self.t, 'l1_rate': self._l1_rate(),
            'e_rate': self._e_rate(), 'i_rate': self._i_rate(),
            'stability': self.core.repr.current_stability(),
            'replay_active': self.core.replay.replay_active})
        self.log.append({'t': self.t, 'events': len(events), 'l0': len(l0_map),
                         'clusters': len(self.core.clusters()),
                         'concepts': len(self.concept.concepts),
                         'stage': self.reasoning.stage})

    # ------------------------------------------------------------------ #
    # 音频档位的 L0 输入带（互不重叠）：low / mid / high 各自占据一段连续输入槽。
    # 纯音频没有视觉网格那样的天然群体分布，单点/三点注入实测驱动不了 L1（每拍
    # L1 发放 0~1，簇达 3 成员门槛都困难，同一音高在不同拍落到不同小簇 → 概念分裂）。
    # 用档位带做群体编码后，同一档位每拍稳定覆盖同一批 L0，经既有 L0→L1 接线与
    # 共现生长募集出稳定簇；不同档位落不同带，天然可分化。这是表层输入编码，
    # 不写核心硬连接、不改 LIF/共现/归并数值。
    _AUD_BANDS = ((0, 5), (7, 12), (14, 19))

    def _audio_band_of(self, chan):
        """档位通道 → 所属输入带 (lo, hi)；落在带间缝隙时取最近带。

        仅用于旧三档（low/mid/high）。开放音高走 `_pitch_slots` 稀疏码。
        """
        for lo, hi in self._AUD_BANDS:
            if lo <= chan <= hi:
                return lo, hi
        return min(self._AUD_BANDS,
                   key=lambda b: min(abs(chan - b[0]), abs(chan - b[1])))

    # 稀疏分布式音高码（SDC）：49 个桶 → 20 个 L0 槽，每桶 6 个槽同时发放。
    # 为什么不能"一桶一槽"：L0 神经元每拍最多发 1 个脉冲，注入权重再大也只有
    # 1 个突触前脉冲，驱动不了 L1 发放——实测 1 槽 × 权重×4，24 拍簇数恒为 0，
    # 纯听觉概念 0 个。而旧三档是"一带 6 槽"，6 个突触前脉冲才够把 L1 顶起来。
    # 所以编码必须同时满足两条：① 每桶活跃 ≥6 槽（驱动量够）；② 不同桶的槽集合
    # 不同（可区分）。用固定稀疏码：5 个"细槽"（16 槽内按 3 步移位）+ 1 个"组槽"
    # （高 4 槽选一），容量 16×4=64 ≥ 49，全桶唯一。
    # 这是表层输入编码（固定、无学习、事件驱动），不写核心硬连接、不改 LIF/可塑性。
    _PITCH_SPAN = 16
    _PITCH_OFFSETS = (0, 1, 6, 11, 14)
    _PITCH_GROUP_BASE = 16          # 组槽 16..19
    _PITCH_GROUP_N = 4

    def _pitch_slots(self, pbin):
        """桶号 → 6 个 AUD 通道（0..19）。同一桶恒定，不同桶必不同。"""
        b = int(pbin) + self.perception.audio.pitch_bin_lim
        b = max(0, b)
        g = min(self._PITCH_GROUP_N - 1, b // self._PITCH_SPAN)
        base = (3 * (b % self._PITCH_SPAN)) % self._PITCH_SPAN
        slots = set((base + r) % self._PITCH_SPAN for r in self._PITCH_OFFSETS)
        slots.add(self._PITCH_GROUP_BASE + g)
        return sorted(slots)

    def _inject_audio_band(self, l0_map, ev, cnt):
        """音频群体编码：旧三档整带注入；开放音高走稀疏分布式码（6 槽）。

        两路都保持"每拍 6 个 L0 槽各 cnt 个脉冲"的驱动量，使纯听觉簇的
        募集条件与旧课程一致；区别只在槽的分布（连续带 vs 稀疏码）。
        """
        if self.open_pitch and ev.get('pbin') is not None:
            w = max(2, cnt)
            for c in self._pitch_slots(ev['pbin']):
                cid = AUD_BASE + c
                l0_map[cid] = l0_map.get(cid, 0) + w
            return
        lo, hi = self._audio_band_of(int(ev['channel']))
        w = max(2, cnt)
        for c in range(lo, hi + 1):
            cid = AUD_BASE + c
            l0_map[cid] = l0_map.get(cid, 0) + w

    def _spread_inject(self, l0_map, base, chan, cnt, mod):
        """注入空间扩散：中心 2×cnt，±1 通道 cnt（与基座空间群体编码同规律）。"""
        span = {'vision': VIS_N, 'audio': AUD_N, 'text': self.txt_n,
                'shape': SHAPE_N, 'color': COLOR_N}[mod]
        for off, mult in ((0, 2), (-1, 1), (1, 1)):
            cid = base + chan + off
            if not (0 <= chan + off < span):
                continue
            l0_map[cid] = l0_map.get(cid, 0) + cnt * mult

    def _modality_signals(self, events):
        """新异度（新源计数）与显著度（强度合计）按模态统计。"""
        novelty = {'vision': 0.0, 'audio': 0.0, 'text': 0.0}
        salience = {'vision': 0.0, 'audio': 0.0, 'text': 0.0}
        for e in events:
            src = e['source_id']
            if src not in self.seen_sources:
                novelty[e['modality']] += 1.0
                self.seen_sources.add(src)
                # 见过的源也做有界（工程化 #706）：source_id 每帧可能翻新，
                # 原实现是无限 set（长跑线性涨）。这里维护 FIFO 上限 8000，
                # 语义即「熟悉度窗口」——窗口内重复仍判已知，超窗重现按新异处理。
                self.seen_order.append(src)
                if len(self.seen_order) > 4000:
                    self.seen_sources.discard(self.seen_order.popleft())
            salience[e['modality']] += e['intensity']
        return novelty, salience

    def _recall_requested(self):
        sg = self.reasoning.pending_subgoal()
        return bool(sg and sg['kind'] == 'recall_memory') or \
            bool(self.concept.conflict_concepts())

    def _output_requested(self, mod):
        return self.last_conclusion is not None and \
            self.t - self.last_conclusion.get('t', -10 ** 9) < 25

    def _mean_link_w(self, store):
        if not store:
            return 0.5
        return float(np.mean([r['w'] for r in store.values()]))

    # ------------------------------------------------------------------ #
    def _recall_events(self):
        """回忆线索：待复核概念的名锚点注入（真实通路）。"""
        sg = self.reasoning.pending_subgoal()
        if not (sg and sg['kind'] == 'recall_memory'):
            return []
        evs = []
        for cid in self.concept.active_concepts():
            evs += self.wm.read_long_term(cid, self.t)
        return evs

    def _conclusion_events(self):
        """推理结论 → 内生事件（获胜概念名锚点注入基座，1 拍内处理一次）。"""
        concl = self.reasoning.last_conclusion
        if concl is None or concl is getattr(self, '_processed_concl', None):
            return []
        if self.t - concl.get('t', -10 ** 9) > 2:
            return []
        self._processed_concl = concl
        self.last_conclusion = concl
        evs = []
        winner = concl.get('winner')
        if winner is not None:
            info = self.concept.recall(winner)
            name = (info or {}).get('name')
            if name and self.perception.text.code_mode == 'pair':
                pr = self.perception.text._pair_of(name) or (0, 0)
                chans = [TXT_BASE + pr[0], TXT_BASE + pr[1]]
            elif name:
                chans = [TXT_BASE + self.perception.text._anchor_of(name)]
            else:
                chans = [TXT_BASE + _djb2('w%d' % winner) % self.txt_n]
            evs.append({'t': self.t, 'modality': 'text',
                        'channel': chans[0], 'channels': chans, 'intensity': 1.0,
                        'source_id': 'conclusion_%d' % winner, 'tags': ['conclusion']})
        # 结论 → 工作记忆（真实槽更新）
        if winner is not None:
            self.wm.set_goal(winner)
            self.question_active = False
        return evs

    # ------------------------------------------------------------------ #
    def _drive_reasoning(self):
        """推理输入组装：前提 token / 候选概念 / 验证证据（真实账本派生）。"""
        self.plasticity.step_clock(self.t)
        # 长程链式推理模式：激活时由 ChainReasoner 接管 LIF 推理柱驱动，
        # 每步结论回注成下一步前提，多步串联（脱离外部刺激的内部推理）。
        if getattr(self, 'chain_reasoner', None) is not None and self.chain_reasoner.active:
            inp = self.chain_reasoner.make_inputs()
            if inp is not None:
                self.reasoning.step(self.t, inp)
                self.chain_reasoner.on_step()
            else:
                self.chain_reasoner.active = False
            return
        # 候选 = 全部已知视觉概念（记忆调用，不限于当前刺激），按活性排序
        # 候选 = 全部已知视觉概念（记忆调用），按属性分组去重：
        # 每组保留查询证据最高的成员（概念分裂时取最可信者），再按证据降序
        # 判别证据 = 音频共现 + 当前视觉区分共现（颜色等）：共享形状的对象可按颜色分开。
        # 证据皆脉冲共现派生（evidence_for 饱和映射），不写权重、不改核心学习规则。
        vtags = list(getattr(self, 'queried_vision_tags', []))
        vw = float(getattr(self, 'reason_vision_weight', 1.0))
        def _score(c):
            ea = self.concept.evidence_for(c, 'audio', self.queried_audio_tags)
            evv = self.concept.evidence_for(c, 'vision', vtags) if vtags else 0.0
            return ea + vw * evv
        groups = {}
        for cid in sorted(self.concept.concepts.keys()):
            info = self.concept.recall(cid)
            if not (info and ('vision_shape' in info['attrs'] or 'vision' in info['attrs'])):
                continue
            sig = (info['attrs'].get('vision_shape'), info['attrs'].get('vision_color'))
            ev = _score(cid)
            if sig not in groups or ev > groups[sig][1]:
                groups[sig] = (cid, ev)
        cands = sorted([cid for cid, _e in groups.values()],
                       key=lambda c: (-_score(c),
                           -(self.concept.recall(c) or {}).get('activity', 0.0)))
        if len(cands) >= 2:
            mid = max(1, len(cands) // 2)
            cand_a = cands[:mid]
            cand_b = cands[mid:]
        else:
            cand_a = cands
            cand_b = []
        ev_a = sum(_score(c) for c in cand_a) / max(1, len(cand_a))
        ev_b = sum(_score(c) for c in cand_b) / max(1, len(cand_b))
        inputs = {
            'premise': list(self.last_question_tokens) if self.question_active else [],
            'goal': list(self.last_question_tokens) if self.question_active else [],
            'subgoal': ['recall'] if self.reasoning.stage == 'subgoal' else [],
            'hyp_a': cand_a, 'hyp_b': cand_b,
            'verify': {'A': ev_a, 'B': ev_b},
            'gate': self.gating.gains['reason'],
        }
        self.reasoning.step(self.t, inputs)
        # 子目标执行：回忆子目标 → 请求基座真实重放
        sg = self.reasoning.pending_subgoal()
        if sg and sg['kind'] == 'recall_memory':
            for cid in self.concept.active_concepts():
                if self.replay.request_recall_replay(cid):
                    break
            self.reasoning.resume_from_subgoal()

    # ------------------------------------------------------------------ #
    def _drive_plasticity(self):
        """扩展可塑性：迹登记 → 时序因果 → 门控固化 → 延迟信用 → 稳态/修剪。"""
        fp = self.plasticity
        # 迹登记：活跃概念 → 概念-集群连接 / 输出连接
        for cid in self.concept.active_concepts():
            info = self.concept.recall(cid)
            for cl in (info or {}).get('cluster_ids', []):
                fp.note_active(fp.concept_links, (cid, cl))
                fp.grow_concept_link(cid, cl)
        # 工作记忆槽-概念连接登记
        for s, slot in enumerate(self.wm.slots):
            if slot['content'] is not None and slot['trace'] > 0.1:
                fp.note_active(fp.wm_links, (s, slot['content']))
        # 推理假设-概念连接登记（按候选）
        for side in ('A', 'B'):
            for cid in self.reasoning.hyp_candidates.get(side, []):
                cell = 0 + (0 if side == 'A' else 4)
                fp.note_active(fp.reasoning_links, (cell, cid))
        # 输出连接登记（结论存在时）
        if self.last_conclusion is not None and self.t - self.last_conclusion.get('t', -99) < 10:
            w = self.last_conclusion.get('winner')
            if w is not None:
                for ch in range(4):
                    fp.note_active(fp.output_links, (w, ch))
        fp.eligibility_step()
        # 时序因果（工作记忆连接：槽激活与概念激活先后）
        pre_times = {}
        post_times = {}
        for key, rec in fp.wm_links.items():
            if rec['last_active'] == self.t:
                post_times[key] = self.t
                pre_times[key] = self.t - 2
        fp.timing_causality(fp.wm_links, pre_times, post_times)
        # 门控固化
        fp.gate_consolidation(fp.concept_links, self.gating.gains['concept_bind'])
        fp.gate_consolidation(fp.reasoning_links, self.gating.gains['reason'])
        fp.gate_consolidation(fp.output_links, self.gating.gains.get('out_lang', 0.0))
        # 延迟信用（环境成败 → 信用窗口内活跃迹）
        if self.credit_step is not None and self.t == self.credit_step:
            self.gating.set_credit(self.credit_value)
            self.pathway.set_credit(self.credit_value)
            fp.delayed_credit(self.credit_value,
                              getattr(self, 'credit_gate_gain', 0.8))
        if self.t > 0 and self.t % 20 == 0:
            fp.homeostasis()
        if self.t > 0 and self.t % 40 == 0:
            fp.prune()

    # ------------------------------------------------------------------ #
    def _drive_outputs(self):
        """输出执行：门控放行 + 通路放行 → 真实产出（文件/文本）。"""
        concl = self.last_conclusion
        if concl is None or concl.get('t') in self.produced_for:
            return
        if self.t - concl.get('t', -10 ** 9) < 4:
            return
        l5 = len(self.core.l5_fired_last())
        signal = [l5 + 1.0]
        langs = []
        # 语言出口（输出门裁决；执行器是出口，不再叠加通路随机门槛）
        gain_lang = self.gating.output_gate('lang', signal)
        if gain_lang > 0.3:
            text, tokens = self.lang.assemble(self.t, concl, self.concept,
                                              self.last_question_tokens,
                                              queried_tags=self.queried_audio_tags)
            if text:
                langs.append(text)
                self.speech.synthesize(tokens,
                                       os.path.join(self.out_dir, 'utterance.wav'))
        # 听觉出口
        gain_aud = self.gating.output_gate('aud', signal)
        if gain_aud > 0.2:
            evs = self.audio_out.build_events(concl, self.concept)
            self.audio_out.synthesize(evs, os.path.join(self.out_dir, 'reply_tone.wav'))
        # 视觉出口
        gain_vis = self.gating.output_gate('vis', signal)
        if gain_vis > 0.3:
            winners = [concl.get('winner')] if concl.get('winner') is not None else []
            self.vision_out.render(winners, self.concept,
                                   os.path.join(self.out_dir, 'scene.pgm'))
        self.produced_for.add(concl.get('t'))

    # ------------------------------------------------------------------ #
    def _l1_rate(self):
        hist = list(self.core.flow.layer_rate_history[1])[-10:]
        return float(np.mean(hist)) if hist else 0.0

    def _e_rate(self):
        if hasattr(self.core, 'ei_rates'):
            return self.core.ei_rates()[0]
        n_e = n_f = 0
        for n in self.core.neurons:
            if n.ntype == 'E':
                n_e += 1
                n_f += int(n.spike)
        return n_f / max(1, n_e)

    def _i_rate(self):
        if hasattr(self.core, 'ei_rates'):
            return self.core.ei_rates()[1]
        n_i = n_f = 0
        for n in self.core.neurons:
            if n.ntype == 'I':
                n_i += 1
                n_f += int(n.spike)
        return n_f / max(1, n_i)

    # ------------------------------------------------------------------ #
    # 扰动验收钩子（只读观测 + 真实病变写入）
    # ------------------------------------------------------------------ #
    def lesion_reentry(self, factor=0.3):
        """切断/削弱记忆再入通路（L2→L1 核心突触，真实回写）。"""
        n = 0
        for s in self.core.topo.iter_synapses():
            if s.from_layer == 2 and s.to_layer == 1:
                old_w = s.w
                s.w *= factor
                self.core.topo.note_w_change(s, old_w)
                n += 1
        return n

    def disable_autonomous_replay(self):
        """关闭自主重放（真实参数变更）。"""
        self.core.replay.min_silence = 10 ** 9
        self.core.replay.cooldown = 10 ** 9

    def set_gate_override(self, key, value):
        self.gate_overrides[key] = float(value)

    def perturb_links(self, store_name, factor):
        store = {'concept': self.plasticity.concept_links,
                 'wm': self.plasticity.wm_links,
                 'reasoning': self.plasticity.reasoning_links,
                 'output': self.plasticity.output_links}[store_name]
        for rec in store.values():
            rec['w'] = max(0.02, rec['w'] * factor)
        return len(store)

    def silence_inputs_after(self, t0):
        """移除当前输入：t0 后外生注入清零（内部状态继续）。"""
        self.silence_after = int(t0)

    def run(self, n_steps, scenario, credit=None, internal_policy=None):
        """连续运行：scenario(t) 返回外部输入；credit(t) 返回 (step, ±1)；
        internal_policy(t) 控制内生注入开关（巩固期真实静默）。"""
        self.silence_after = getattr(self, 'silence_after', 10 ** 9)
        for t in range(int(n_steps)):
            if internal_policy is not None:
                self.internal_on = bool(internal_policy(t))
            ext = scenario(t) if t < self.silence_after else {}
            if credit is not None and credit(t, self) is not None:
                self.credit_step, self.credit_value = credit(t, self)
            self.step(t, ext)
