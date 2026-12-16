# -*- coding: utf-8 -*-
"""
model.py —— 通用智能候选体总装（冻结闭环 + 13 通用件，固定 16 相每拍）

职责：
    把冻结闭环（tenn_complete_model，14 相）与全部通用件按固定顺序接成
    单一闭环，每拍：
      0) 冻结闭环推进（14 相，唯一中心动力学）
      1) 开放感知标签 → 2) 概念关系/组合/迁移 → 3) 认知地图
      4) 目标形成与生命周期 → 5) 内在驱动 → 6) 升级推理（置信/缺口/回滚/规划）
      7) 元认知（abstain/补查/修订）→ 8) 不确定性八门 → 9) 内外注意预算
     10) 全局工作空间广播 → 11) 技能组合 → 12) 持续生长与保护
     13) 通用重放 → 14) 视听说通用出口 → 15) 指标与日志
    所有共享状态只有一份真实来源（contract.model）；通用件只经契约读写。

本文件不是什么：
    - 不是验证台：每件通用件都写真实状态并被下一拍读取；
    - 不是把受控闭环改名 AGI：本模型明确声明边界（见 main 验收打印）。

✅ 保留（冻结闭环 14 相全链）
➕ 新增（各通用件文件头已注明推导依据）
"""

import os

import numpy as np

from base_contract import BaseContract
from open_perception import OpenPerception
from concept_relation import ConceptRelation
from cognitive_map import CognitiveMap
from goal_system import GoalSystem
from intrinsic_motivation import IntrinsicMotivation
from internal_credit import InternalCredit
from global_workspace import GlobalWorkspace
from skill_compose import SkillComposer
from reasoning_core import ReasoningCore
from metacognition import Metacognition
from external_internal_attention import ExtIntAttention
from continual_growth import ContinualGrowth
from replay_general import GeneralReplay
from uncertainty_gating import UncertaintyGating
from output_general import GeneralOutputs
# ---- 通用智能体卡点机制件（#630 落地，全部挂主链派生账本，不碰核心学习规则）----
from anchor_graph import AnchorGraph
from permanence import Permanence
from time_sync import TimeSync
from goal_stack import GoalStack
from silent_leak import SilentLeak
from growth_bounds import GrowthBounds
from output_anchor import OutputAnchor
from stability import Stability
from autonomous_naming import AutonomousNaming
from cross_modal import CrossModalRecall


class TENNGeneralModel:
    """通用智能候选体：冻结闭环 + 13 通用件总装。"""

    def __init__(self, out_dir='outputs', seed=None, core_overrides=None):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.core_overrides = core_overrides or {}
        self.contract = BaseContract(out_dir=out_dir, seed=seed,
                                     core_overrides=core_overrides)
        self.model = self.contract.model            # 唯一真实状态源（冻结闭环）
        # ---- 通用件（全部经契约接入） ----
        self.open_perception = OpenPerception(self.model.perception, {})
        self.model.open_perception = self.open_perception
        self.concept_rel = ConceptRelation(self.contract, {})
        self.cogmap = CognitiveMap(self.contract, {})
        self.model.cognitive_map = self.cogmap
        self.goals = GoalSystem(self.contract, {})
        self.motivation = IntrinsicMotivation(self.contract, {})
        self.reasoning_core = ReasoningCore(self.contract, self.core_overrides)
        # 推理核挂共享（弱侧巩固读证据快照；ic 读缺口）
        self.model.reasoning_core = self.reasoning_core
        self.meta = Metacognition(self.contract, {})
        self.internal_credit = InternalCredit(self.contract, {})
        # 只读实例引用（update 会把标量 ic 写回 core.internal_credit；四分量经
        # internal_credit_obj 读取，供外围调度增益消费，不写判别证据通路）
        self.model.internal_credit_obj = self.internal_credit
        self.unc_gating = UncertaintyGating(self.contract, {})
        self.ext_int = ExtIntAttention(self.contract, {})
        self.workspace = GlobalWorkspace(self.contract, {})
        self.skills = SkillComposer(self.contract, {})
        self.growth = ContinualGrowth(self.contract, {})
        self.general_replay = GeneralReplay(self.contract, {})
        self.outputs = GeneralOutputs(self.contract, {})
        # ---- 通用智能体卡点机制件（#630 落地）----
        self.time_sync = TimeSync({})            # 卡点 8：多模态时序对齐
        self.anchor_graph = AnchorGraph(self.contract, {})  # 卡点 1：锚点归并
        self.permanence = Permanence(self.contract, {})     # 卡点 2：对象恒常
        self.silent_leak = SilentLeak(self.contract, {})    # 卡点 5：静默弱互通
        self.goal_stack = GoalStack(self.contract, {})      # 卡点 4：长程目标栈
        self.growth_bounds = GrowthBounds(self.contract, {})  # 卡点 7：生长收敛边界
        self.output_anchor = OutputAnchor(self.contract, {})  # 卡点 9：输出锚定
        self.stability = Stability(self.contract, {})       # 稳态/死锁解除
        # 自主命名回路（自主组合概念学习增强；默认关，core_overrides={'autoname_enabled':True} 开）
        self.autonomous_naming = AutonomousNaming(self.contract, self.core_overrides)
        # 跨模态召回/翻译（读账本，不写权重）：音→形、形→音、词→对象
        self.xm = CrossModalRecall(self.contract, {})
        self.model.anchor_graph = self.anchor_graph         # 供 silent_leak 等读取
        self.last_action = None
        # 时序对齐开关（默认关：同步成组到达的输入直通不缓冲，避免拖慢证据积累；
        # 仅在多模态异步到达场景用 core_overrides={'ts_enabled':True} 启用对齐缓冲）
        self.ts_enabled = bool(self.core_overrides.get('ts_enabled', False))
        # 新机制件总开关（A/B 对照与逐件边际隔离用；默认开，core_overrides={'new_mechanisms':False} 全关）
        self.new_mech = bool(self.core_overrides.get('new_mechanisms', True))
        # ---- 通用运行状态 ----
        self.t = 0
        self.credit_now = 0
        self.last_credit_step = -10 ** 9
        self.question_since = 0
        self._q_prev = False
        self.gate_overrides = {}
        self.silence_after = 10 ** 9
        self.log = []

    # ------------------------------------------------------------------ #
    def step(self, t, external, credit=0):
        """完整一拍（16 相固定顺序）。"""
        self.t = int(t)
        self.credit_now = int(credit)
        # 提问起点跟踪（元认知 abstain 计时用，真实状态）
        if self.model.question_active and not self._q_prev:
            self.question_since = self.t
        self._q_prev = self.model.question_active
        # 外部输入存在标记（证据冻结判据用：自底向上驱动才允许刷新快照）
        self.model.external_present = bool(external)
        # (0) 冻结闭环推进（14 相中心动力学，唯一来源）
        if self.credit_now != 0:
            self.model.credit_step = self.t
            self.model.credit_value = self.credit_now
            # 内生信用只调制门增益（±30%）：落权事件源仍唯一来自外部二元信用
            ic = getattr(self.internal_credit, 'ic', 0.0) if \
                getattr(self.internal_credit, 'enabled', False) else 0.0
            self.model.credit_gate_gain = 0.8 * (1.0 + 0.3 * ic)
            self.model.gating.set_credit(self.credit_now)
        ext = dict(external or {}) if self.t < self.silence_after else {}
        # 异常输入降级（NaN/非法信用 → 安全值；外围净化，不动核心）
        ext, self.credit_now = self.stability.sanitize_input(ext, self.credit_now)
        # 卡点 8：多模态时序对齐缓冲（同窗成组到达核心；ts_enabled 可关以兼容旧课程）
        if getattr(self, 'ts_enabled', True):
            ext = self.time_sync.align(self.t, ext)
        # 自主命名：无外部 text 且为新组合时注入自主身份标签（默认关，不影响既有课程）
        ext = self.autonomous_naming.before_step(self.t, ext)
        # 当前视觉颜色标签（区分特征）：必须在 contract.step 前设置——冻结闭环的
        # _drive_reasoning 在 contract.step 内读取它做候选排序，步后才设会读到上一拍旧值。
        self.model.queried_vision_tags = self._current_vision_tags(ext)
        self.contract.step(self.t, ext)
        # (1) 开放感知标签（未知/遮挡/噪声/组合/冲突/缺失）
        open_tags = self.open_perception.analyze(self.t, ext)
        # (2) 概念关系与组合（类别/部件/假设反例/关系模板）
        self.concept_rel.update(self.t, open_tags)
        # (2.1) 卡点 1：锚点归并索引（同源 cid 收回同一 anchor，去重视图）
        if self.new_mech:
            self.anchor_graph.update(self.t)
            # (2.2) 卡点 2：对象恒常调度（消失后经合法回忆重放维持）
            self.permanence.update(self.t)
            # (2.3) 卡点 5：静默态弱信息互通（QUIET 迹成员 → latent_link 预激活）
            self.silent_leak.update(self.t)
        # (3) 认知地图（空间/时序/因果/任务边 + 冲突修正 + 情境激活）
        self.cogmap.update(self.t, self.model.perception.step_events, self.credit_now)
        self.cogmap.activate_context(self.model.concept.active_concepts())
        # (4) 目标形成与生命周期（缺口→目标→WM/注意/推理）
        self.goals.update(self.t, self.credit_now)
        # (5) 内在驱动（好奇四分量 → 探索动作）
        meta0 = getattr(self.model, 'meta_states', {})
        self.motivation.update(self.t, open_tags, meta0)
        # (5.5) 内生信用（四分量派生 → 三处调度增益；不写权重、不当标签）
        self.internal_credit.update(self.t)
        # (6) 升级推理（置信/缺口/反事实/回滚/规划，写共享状态）
        rc = self.reasoning_core.update(self.t, self.credit_now)
        # (6.1) 卡点 4：长程目标栈（提问在途则锚定根目标；每步重锚定/跑偏检测）
        if self.new_mech:
            if self.model.question_active and not self.goal_stack.stack:
                act = self.model.concept.active_concepts()
                if act:
                    self.goal_stack.push(act[0], root=True)
            self.goal_stack.update(self.t)
        # (7) 元认知（认知状态 → abstain/补查/修订）
        self.meta.update(self.t, self.credit_now)
        meta = self.model.meta_states
        # (8) 不确定性八门（真实增益，下一拍被读取）
        self.unc_gating.input_gate([len(open_tags) * 0.3])
        self.unc_gating.concept_bind_gate([len(self.model.concept.active_concepts()) * 0.5])
        self.unc_gating.memory_gates([len(self.model.concept.active_concepts())],
                                     [float(self.model._recall_requested())])
        self.unc_gating.goal_gate([float(len(self.goals.active_goals()))])
        self.unc_gating.reasoning_gate([float(self.model.question_active)],
                                       self.model.reasoning_confidence)
        self.unc_gating.explore_gate([self.motivation.curiosity_drive])
        self.unc_gating.replay_gate([float(len(self.contract.core().replay_segments())) * 0.2])
        self.unc_gating.output_gate([1.0], meta.get('abstain', False))
        self.unc_gating.ei_and_saturation()
        for k, v in self.gate_overrides.items():
            self.unc_gating.gains[k] = v
        # (9) 内外注意预算（源标签/切换门/预算仲裁）
        self.ext_int.update(self.t, open_tags, meta, self.model.attention.gains)
        # (10) 全局工作空间（竞标竞争 + 递归偏置 + 广播）
        goal_bias = float(len(self.goals.active_goals()) > 0)
        self.workspace.update(self.t, goal_bias)
        # (11) 技能组合（沉淀/匹配/注入/回滚）
        self.skills.update(self.t, self.credit_now)
        # (12) 持续生长与保护（新连接/成熟保护/修剪/影响追踪）
        self.growth.update(self.t)
        # (12.1) 卡点 7：自生长收敛边界（信用收敛 protect / 碎片化抑制 / 生长上限）
        if self.new_mech:
            self.growth_bounds.update(self.t, self.credit_now)
        # (13) 通用重放（失败/冲突/新证据/长程片段调度）
        self.general_replay.update(self.t, self.credit_now, meta)
        # (14) 视听说通用出口（abstain 表达 / 结论+证据 / 计划 / 渲染）
        # 卡点 9：输出锚定（结论 → 锚定结构化动作 + 前置条件 + 输出迹执行回环）
        if self.new_mech:
            self.last_action = self.output_anchor.update(self.t)
        abstain = meta.get('abstain', False)
        if abstain or (self.model.last_conclusion is not None
                       and self.unc_gating.gains['output'] > 0.3):
            text = self.outputs.language(self.t, self.model.reasoning_confidence,
                                         self.reasoning_core.plan, meta)
            if text and not abstain:
                tokens = text.replace('(', ' ').replace(')', ' ').split()[:8]
                self.outputs.speech(tokens)
                self.outputs.audio()
            self.outputs.vision([tg.get('sig') for tg in open_tags
                                 if tg.get('kind') == 'unknown'])
        # (15) 关系迁移 + 指标日志
        self.concept_rel.transfer_relation()
        # (16) 稳态巡检：六类死锁解除（外围复位，不动核心规则）
        if self.new_mech:
            self.stability.update(self.t, ext, self.credit_now)
        self.log.append({'t': self.t, 'open_tags': len(open_tags),
                         'goals': len(self.goals.active_goals()),
                         'workspace': self.workspace.current()['channel'],
                         'switch': self.ext_int.switch,
                         'abstain': meta.get('abstain', False),
                         'branch': self.reasoning_core.last_branch,
                         'anchors': len(self.anchor_graph.anchors),
                         'held': len(self.permanence.h_g),
                         'latent': len(self.silent_leak.latent),
                         'n_concepts': len(self.contract.concepts())})
        # 观测账本定量裁剪（工程化 #706）：self.log 是逐拍状态快照（诊断/画曲线用），
        # 无上限 append 会让长跑线性吃内存（实测每拍约 230B×2）。保留最近 3000 拍。
        if len(self.log) > 3000:
            del self.log[:1000]

    # ------------------------------------------------------------------ #
    def _current_vision_tags(self, ext):
        """当前帧各区域颜色标签（区分特征，不含共享形状），供推理核按颜色分流。

        复用自主命名的前端 VisionEncoder 读当前帧；多区域返回多个颜色标签。
        仅作判别侧证据查询标签（脉冲共现派生），不写权重、不进核心学习通路。
        """
        if 'vision' not in ext:
            return []
        try:
            enc = self.autonomous_naming._encoder()
            rs = enc._regions(ext['vision'])
            tags = []
            for r in rs:
                col = int(ext['vision'][r[0][0], r[0][1]])
                tags.append('color_%d' % col)
            return tags
        except Exception:
            return []

    # ------------------------------------------------------------------ #
    def run(self, n_steps, scenario, credit=None):
        """连续运行：scenario(t) 外部输入；credit(t, model) → ±1。"""
        for t in range(int(n_steps)):
            ext = scenario(t) if callable(scenario) else {}
            c = 0
            if credit is not None and credit(t, self) is not None:
                _s, c = credit(t, self)
            self.step(t, ext, credit=c)

    # ------------------------------------------------------------------ #
    # 可证伪验收钩子（真实病变，只读观测）
    # ------------------------------------------------------------------ #
    def lesion_reentry(self, factor=0.3):
        return self.model.lesion_reentry(factor)

    def disable_autonomous_replay(self):
        self.model.disable_autonomous_replay()

    def set_gate_override(self, key, value):
        self.gate_overrides[key] = float(value)

    def perturb_links(self, store, factor):
        return self.model.perturb_links(store, factor)

    def remove_inputs_after(self, t0):
        self.silence_after = int(t0)

    def protection_off(self):
        """成熟保护关闭（对照：学新任务是否崩旧）。"""
        for store in (self.model.plasticity.concept_links,
                      self.model.plasticity.reasoning_links,
                      self.model.plasticity.output_links):
            for rec in store.values():
                rec['protect'] = 1.0
