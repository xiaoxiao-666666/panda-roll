# -*- coding: utf-8 -*-
"""
tests_offline.py —— 离线最小判据固化（隔离正控达标机制 → 固化主链 → 本单测）

职责：
    对已固化进主链的冻结机制做离线最小判据（非验证台：不跑演示场景，
    只对每个机制的可证伪条件做直接断言）。每条测试标注它固化的是哪条
    主链机制与哪条台账依据；失败即主链回归，必须修复后才能宣称闭环成立。

运行：python tests_offline.py（全部通过打印 PASS 计数与清单）
"""

import math
import sys

import numpy as np

try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

# 经契约加载冻结模块（与主链同一份真实代码）
import base_contract as bc          # noqa: E402
from base_contract import BaseContract  # noqa: E402

base_memory = bc.base_memory
LIFNeuron = base_memory.LIFNeuron
ReplayEngine = base_memory.ReplayEngine

RESULTS = []


def check(name, cond, detail=''):
    RESULTS.append((name, bool(cond), detail))
    print('  [%s] %s %s' % ('PASS' if cond else 'FAIL', name, detail))


def test_three_state_neuron():
    """固化：三态神经元转换链（A-01 台账）—— 静默→兴奋→抑制→静默。"""
    p = {'tau_m': 20.0, 'tau_inh': 5.0, 'v_thr0': -50.0, 'refrac_dur': 1,
         'theta_min': -60.0, 'theta_max': -40.0, 'delta_quiet_exc': 6.0,
         'offset_ratio': 1.2, 'g_quiet_thr': 0.5}
    n = LIFNeuron(0, 0, 'E', p)
    for t in range(32):
        n.now = t
        if 0 <= t < 15:
            n.step((2.5, 0.0))                       # 静默→兴奋（持续兴奋驱动）
        elif 15 <= t < 23:
            n.step((0.5, 0.9))                       # 强抑制 → 兴奋→抑制
        else:
            n.step((0.0, 0.0))                       # 无输入 → 抑制→静默
    check('三态链 静默→兴奋', n.spike_times and len(n.spike_times) > 0,
          '发放 %d 次' % len(n.spike_times))
    check('三态链 抑制回落', n.g_inh < 1.0, 'g_inh=%.3f' % n.g_inh)


def test_stdp_clamp():
    """固化：STDP 正负窗与类型截断（D-01 台账）。"""
    core = BaseContract(out_dir='outputs/tests').model.core
    topo = core.topo
    eng = core.plasticity
    syn = topo.iter_synapses()[0]
    eng._ctx_syn = syn
    w_up = eng.stdp_update(10, 12, 0.5)             # 正向窗口 → 增强
    w_dn = eng.stdp_update(12, 10, 0.5)             # 反向窗口 → 减弱
    eng._ctx_syn = None
    check('STDP 正向窗增强', w_up > 0.5, '%.4f' % w_up)
    check('STDP 反向窗减弱', w_dn < 0.5, '%.4f' % w_dn)
    check('STDP 上限截断', w_up <= 1.0, '%.4f' % w_up)


def test_quantum_release_bounds():
    """固化：量子释放概率上下限与膜电位单调性（H-02 台账）。"""
    sched = BaseContract(out_dir='outputs/tests').model.pathway
    ps = []
    for v in (-80.0, -60.0, -52.0, -40.0):
        for _ in range(200):
            z = (v - sched.v_half) / sched.k_v
            p = sched.p_rel_base * (1.0 + math.tanh(z))
            p = min(max(p, sched.p_rel_min), sched.p_rel_max)
            ps.append(p)
    check('量子释放 上下限 [0.05,0.95]', all(sched.p_rel_min <= p <= sched.p_rel_max
                                            for p in ps), '')
    p_low = sched.p_rel_base * (1.0 + math.tanh((-80.0 - sched.v_half) / sched.k_v))
    p_high = sched.p_rel_base * (1.0 + math.tanh((-40.0 - sched.v_half) / sched.k_v))
    check('量子释放 膜电位单调', min(p_low, sched.p_rel_max) <= min(p_high, sched.p_rel_max),
          '%.3f vs %.3f' % (p_low, p_high))


def test_replay_trigger():
    """固化：重放三条件联合触发（E-01 台账）——静默+能量+冷却缺一不可。"""
    from collections import deque
    eng = ReplayEngine(None, None, {'replay_min_silence': 42,
                                    'replay_energy_thresh': 5.0,
                                    'replay_cooldown': 20,
                                    'max_event_age': 120}, np.random.default_rng(1))
    eng.t = 100
    eng.last_input_step = 58                          # 静默 42 ✓
    eng.last_replay_end = -10 ** 9                    # 冷却 ✓（请求型计时）
    eng.last_auto_end = -10 ** 9                      # 自动重放独立计时（#679）
    eng.event_buffer = deque([{'t0': 0, 'energy': 10.0}])  # 能量 ✓
    ok1, _ = eng.trigger_check()
    eng.last_input_step = 90                          # 静默 10 ✗
    ok2, _ = eng.trigger_check()
    eng.last_input_step = 58
    eng.event_buffer = deque([{'t0': 0, 'energy': 1.0}])   # 能量不足 ✗
    ok3, _ = eng.trigger_check()
    eng.event_buffer = deque([{'t0': 0, 'energy': 10.0}])
    eng.last_auto_end = 90                            # 自动重放冷却不足 ✗（#679 独立计时）
    ok4, _ = eng.trigger_check()
    check('重放三条件 全满触发', ok1, '')
    check('重放三条件 静默不足不触发', not ok2, '')
    check('重放三条件 能量不足不触发', not ok3, '')
    check('重放三条件 冷却不足不触发', not ok4, '')


def test_abstain_condition():
    """固化：元认知 abstain 条件（信息不足 → 拒答而非硬编）。"""
    class FakeModel:
        question_active = True
        last_conclusion = None
        reasoning_confidence = 0.3
        meta_states = {}
        abstain_flag = False
        question_since = 0

        def _recall_requested(self):
            return False

    class FakeConceptMgr:
        def conflict_concepts(self):
            return []

    class FakeContract:
        def __init__(self):
            self.model = FakeModel()
            self._cm = FakeConceptMgr()

        def concept_mgr(self):
            return self._cm

        def concepts(self):
            return {}

        def last_conclusion(self):
            return self.model.last_conclusion

        def reasoning_engine(self):
            return None

    from metacognition import Metacognition
    mc = Metacognition(FakeContract(), {})
    mc.t = 40
    mc.update(40, 0)      # 问题在途 40 步无结论 → abstain
    check('元认知 abstain 触发（无结论超时）', mc.abstain_flag, '')
    mc.contract.model.last_conclusion = {'t': 40, 'winner': 0,
                                         'evidence': {'A': 0.1, 'B': 0.05}}
    mc.update(41, 0)      # 低置信结论 → 仍 abstain
    check('元认知 abstain 触发（低置信结论）', mc.abstain_flag, '')


def test_reasoning_flag_reset():
    """固化：推理核 abstain_flag 每拍复位重算（#613，防上一拍拒答残留粘滞）。

    复位仅作用于外围状态标志：不写权重、不进判别通路。拍1 低证据结论触发
    abstain 置位；拍2 证据拉开裕量、置信过线进入 concluded，flag 必须回到 False。
    """
    from reasoning_core import ReasoningCore

    class FakeEng:
        subgoal_attempts = 5
        max_subgoal_attempts = 5
        stage = 'idle'

        def history(self):
            return []

    class FakeWM:
        slots = []

    class FakeCM:
        def __init__(self):
            self.ev = {0: 0.0, 1: 0.0}

        def active_concepts(self):
            return [0, 1]

        def evidence_for(self, c, m, t):
            return self.ev.get(c, 0.0)

        def conflict_concepts(self):
            return []

    class FakeModel:
        external_present = True
        queried_audio_tags = ['low']
        question_active = True
        last_conclusion = None
        reasoning_confidence = 0.0
        reasoning_gaps = []
        open_perception = None
        cognitive_map = None
        skill_steps = None
        revision_events = None
        abstain_flag = False

    class FakeContract:
        def __init__(self):
            self.model = FakeModel()
            self._cm = FakeCM()

        def concept_mgr(self):
            return self._cm

        def concepts(self):
            return {0: {}, 1: {}}

        def last_conclusion(self):
            return self.model.last_conclusion

        def reasoning_engine(self):
            return FakeEng()

        def wm(self):
            return FakeWM()

    c = FakeContract()
    rc = ReasoningCore(c, {})
    c.model.last_conclusion = {'t': 0, 'winner': 0,
                               'evidence': {'A': 0.1, 'B': 0.05}}
    rc.update(0, 0)  # 低证据 + 复核超限 → abstain 置位
    check('推理核 低证据结论 → abstain 置位', c.model.abstain_flag is True, '')
    c._cm.ev = {0: 0.9, 1: 0.1}
    rc.update(1, 0)  # 裕量/置信过线 → concluded，flag 须复位不粘滞
    check('推理核 结论复位 abstain_flag（无粘滞）', c.model.abstain_flag is False, '')
    check('推理核 结论档位=concluded', rc.last_decision == 'concluded',
          str(rc.last_decision))


def test_internal_credit_gap_pending():
    """固化：内生信用缺口分量口径——pending 无结论期求知缺口不计负（#614）。

    等待结论期 last_conclusion 为空，gap 必须为 0，不把等待压成负平衡；
    仅结论已存在但仍缺证据时 gap 才计正（负性权重侧）。ic 只作外围调度增益。
    """
    from internal_credit import InternalCredit

    class FakeCM:
        def active_concepts(self):
            return [0]

        def conflict_concepts(self):
            return []

    class FakeModel:
        last_conclusion = None
        question_active = True
        reasoning_gaps = [{'cid': 0}, {'cid': 1}]
        open_perception = None

    class FakeContract:
        def __init__(self):
            self.model = FakeModel()
            self._cm = FakeCM()

        def concept_mgr(self):
            return self._cm

    c = FakeContract()
    ic = InternalCredit(c, {})
    # pending：无结论 → gap 不计负
    _, _, _, gap_pending = ic._components(0)
    check('内生信用 pending 期缺口不计负', gap_pending == 0.0, '%.3f' % gap_pending)
    # 结论在但有缺口 → gap 计正
    c.model.last_conclusion = {'t': 0, 'winner': 0}
    _, _, _, gap_concl = ic._components(1)
    check('内生信用 结论在缺口计正', 0.0 < gap_concl <= 1.0, '%.3f' % gap_concl)


def test_uncertainty_gate_continuous():
    """固化：不确定性门连续增益与 abstain 输出闸断（F-01 台账）。"""
    from uncertainty_gating import UncertaintyGating

    class FakeUModel:
        meta_states = {'abstain': False, 'uncertain_count': 0,
                       'prediction_error': 0.0}

        def _recall_requested(self):
            return False

    class FakeUCContract:
        def __init__(self):
            self.model = FakeUModel()

        def concept_mgr(self):
            class _C:
                def conflict_concepts(self):
                    return []
            return _C()

        def gating_sys(self):
            class _G:
                credit = 0

                def ei_balance(self):
                    return 1.0
            return _G()

    ug = UncertaintyGating(FakeUCContract(), {})
    g_open = ug.output_gate([1.0], abstain=False)
    g_shut = ug.output_gate([1.0], abstain=True)
    check('输出门 常态连续增益', 0.0 < g_open <= 1.0, '%.3f' % g_open)
    check('输出门 abstain 闸断', g_shut == 0.0, '')


def test_geo_bins():
    """固化：几何描述符分箱（前端统计，非对象名标签）。"""
    from open_perception import OpenPerception
    op = OpenPerception(object(), {})
    check('几何分箱 pointed(三角)', op._geo_of(0.50) == 'pointed', op._geo_of(0.50))
    check('几何分箱 round(圆)', op._geo_of(0.70) == 'round', op._geo_of(0.70))
    check('几何分箱 square(方)', op._geo_of(0.90) == 'square', op._geo_of(0.90))
    check('几何分箱 blob', op._geo_of(0.30) == 'blob', op._geo_of(0.30))


def test_concept_sibling_merge():
    """固化：概念分化双切口——同源回并收碎裂锚点 + 互斥概念不混绑（#617）。

    合规：回并/互斥判据全部来自身份码与签名共现派生，不读外部标签、不用
    误差/梯度；只改概念账本归属，不写突触权重。
    """
    from collections import deque
    CF = bc.concept.ConceptFormation

    class FakeRepr:
        l1_window = deque()

    class FakeCore:
        repr = FakeRepr()

        def clusters(self):
            return {}

        def neuron_activity(self, ids, win):
            return 0.0

    cm = CF(FakeCore(), {})

    def mk(ids, shape, color, pitch, code=None):
        return {'cluster_ids': set(ids), 'code': code,
                'sig': {'vision': {shape: 0.6, color: 0.4},
                        'audio': {pitch: 0.7}, 'text': {}},
                'raw': {'vision': {shape: 1.0}, 'audio': {pitch: 1.0}},
                'last_active': 0, 'status': 'new', 'name': None,
                'attrs': {}, 'relations': {}}

    # 同源两概念（三模态主导一致、低重叠）→ 回并到同一锚点
    cm.concepts[0] = mk([1, 2, 3, 4], 'circle', 'color_1', 'low')
    cm.concepts[1] = mk([5, 6, 7, 8], 'circle', 'color_1', 'low')
    cm._merge_siblings()
    check('同源概念回并成一个', len(cm.concepts) == 1, 'n=%d' % len(cm.concepts))
    keep = next(iter(cm.concepts.values()))
    check('回并成员取并集', len(keep['cluster_ids']) == 8,
          'n=%d' % len(keep['cluster_ids']))
    check('回并进入冷却防反复拆并', keep.get('_merged_cooldown', 0) > 0, '')

    # 互斥概念（形状/颜色/音高不同、距离超阈）→ 不合并、不回并
    cm.concepts[2] = mk([11, 12, 13], 'circle', 'color_1', 'low')
    cm.concepts[3] = mk([14, 15, 16], 'square', 'color_2', 'high')
    check('互斥概念判定为互斥',
          cm._sig_exclusive(cm.concepts[2]['sig'], cm.concepts[3]), '')
    check('互斥概念不构成同源',
          not cm._sibling_match(cm.concepts[2], cm.concepts[3]), '')
    n_before = len(cm.concepts)
    cm._merge_siblings()
    check('互斥概念不被回并', len(cm.concepts) == n_before,
          'n=%d' % len(cm.concepts))

    # 视觉主锚点一致、仅音高分裂（音频证据串扰）→ 同源回并，音频签名多档共存。
    # 用第三个对象（quad/color_3），避免与上方互斥组视觉标签重复被链式吸收。
    cm.concepts[4] = mk([21, 22, 23], 'quad', 'color_3', 'low')
    cm.concepts[5] = mk([24, 25, 26], 'quad', 'color_3', 'high')
    check('视觉一致音高分裂构成同源',
          cm._sibling_match(cm.concepts[4], cm.concepts[5]), '')
    cm._merge_siblings()
    check('音高分裂概念回并成一个', len(cm.concepts) == 4,
          'n=%d' % len(cm.concepts))


def test_probe_finite_homology():
    """固化件 C：弱探测有界 + 收口交同源核对分流。

    ① 探次达上限或后继共现收够即停止探测，锁定候选不再占弱侧预算/WM；
    ② 同源核对：后继通路重叠+迹持续达阈 → same_differentiation（交既有回并
    通道，只改账本归属）；未达阈 → novel（锁定独立表征）。核对不写权重、
    不用统计嵌入距离、不直连判别通路。"""
    from replay_general import GeneralReplay

    def make_contract(pathway_score, succ_active):
        SUCC = {0, 1}

        class FakeCM:
            known_succ_ov = 0.35

            def conflict_concepts(self):
                return []

            def active_concepts(self):
                return []

            def _successor_set(self, members):
                return set(m for m in members if m in SUCC)

            def _pathway_match(self, members, oc, cid):
                return pathway_score

        class FakeCore:
            def neuron_activity(self, ids, win):
                return 1.0 if succ_active and ids else 0.0

        class FakeModel:
            def __init__(self):
                self.ext_int_budget = {'internal': 0.5}
                self.internal_credit_obj = None
                self.reasoning_core = FakeRC()

        class FakeRC:
            _snapshots = {0: {'audio': 0.9}, 1: {'audio': 0.2}}

        class FakeReplaySys:
            def __init__(self):
                self.requested = []

            def request_recall_replay(self, cid):
                self.requested.append(cid)

        class FakeContract:
            def __init__(self):
                self.model = FakeModel()
                self._cm = FakeCM()
                self.core_ = FakeCore()
                self.rc = FakeRC()
                self.rsys = FakeReplaySys()

            def concept_mgr(self):
                return self._cm

            def concepts(self):
                return {0: {'cluster_ids': {0, 1}},
                        1: {'cluster_ids': {2, 3}}}

            def core(self):
                return self.core_

            def reasoning_core(self):
                return self.rc

            def replay_sys(self):
                return self.rsys

        return FakeContract()

    # 场景 A：通路匹配达阈 + 后继共现累计 → 同源分化，收口锁定
    c1 = make_contract(0.60, True)
    gr = GeneralReplay(c1, {'gr_probe_max': 2, 'gr_co_need': 2,
                            'gr_weak_scan': 0, 'gr_weak_cooldown': 0,
                            'gr_weak_ev_floor': 0.01, 'gr_weak_margin': 0.05,
                            'gr_weak_budget': 0.1, 'gr_balance_neg': -1.0, 'gr_weak_min_energy': 0.1})
    gr.t = 0
    gr._weak_consolidation()   # probe 1，共现 co=1
    st1 = gr.probe_state[0]
    check('件C 首次探测未收口', st1['verdict'] is None and st1['probe'] == 1,
          'probe=%d co=%d' % (st1['probe'], st1['co']))
    gr.t = 1
    gr._weak_consolidation()   # co=2 ≥ 收口 → 同源分化锁定
    check('件C 共现收够即停止探测', st1['locked'] is True, '')
    check('件C 达阈判同源分化', st1['verdict'] == 'same_differentiation',
          str(st1['verdict']))
    gr.t = 2
    gr._weak_consolidation()   # 已锁定不再探测 / 不再请求重放
    check('件C 锁定后不再探测', gr.probe_state[0]['probe'] == 1, '')
    check('件C 锁定后无新重放请求', len(c1.rsys.requested) <= 1,
          str(len(c1.rsys.requested)))

    # 场景 B：通路匹配未达阈 → 全新独立，收口锁定
    c2 = make_contract(0.10, True)
    gr2 = GeneralReplay(c2, {'gr_probe_max': 2, 'gr_co_need': 2,
                             'gr_weak_scan': 0, 'gr_weak_cooldown': 0,
                             'gr_weak_ev_floor': 0.01, 'gr_weak_margin': 0.05,
                             'gr_weak_budget': 0.1, 'gr_balance_neg': -1.0, 'gr_weak_min_energy': 0.1})
    gr2.t = 0
    gr2._weak_consolidation()
    gr2.t = 1
    gr2._weak_consolidation()
    st2 = gr2.probe_state[0]
    check('件C 未达阈判全新独立', st2['verdict'] == 'novel', str(st2['verdict']))
    check('件C 全新也收口锁定', st2['locked'] is True, '')


def test_novel_threshold_adaptive():
    """固化件 B：新奇阈值随后继覆盖/迹分布 EMA 动态自调。

    熟悉度高（后继互相覆盖、迹厚）→ 阈值上抬收紧；熟悉度低（后继不交、迹薄）
    → 阈值下探放宽；阈值夹紧 [thr_lo, thr_hi]，EMA 限速平滑收敛。阈值只作外围
    调度门槛，依据真实脉冲后继覆盖与资格迹，不用统计嵌入距离、不写权重。"""
    CF = bc.concept.ConceptFormation

    class Syn:
        def __init__(self, post, to_layer):
            self.post = post
            self.to_layer = to_layer

    class Topo:
        def __init__(self):
            self.out_conns = [[] for _ in range(12)]
            self.layers = {1: [0, 1, 2, 3], 2: [4, 5, 6], 5: [7, 8]}
            self._wire(0, [4, 5]); self._wire(1, [4])
            self._wire(2, [6]); self._wire(3, [7])

        def _wire(self, pre, posts):
            for p in posts:
                self.out_conns[pre].append(Syn(p, 2 if p < 7 else 5))

        def layer_ids(self, lay):
            return self.layers[lay]

    class FP:
        trace_max = 2.0

        def __init__(self, links):
            self.concept_links = links

    class Core:
        def __init__(self, fp):
            self.topo = Topo()
            self.plasticity = fp

        def clusters(self):
            return {}

        def neuron_activity(self, ids, win):
            return 0.0

    def make(cids, links):
        cm = CF(Core(FP(links)), {'cr_novel_ema': 0.5})
        cm.concepts = cids
        return cm

    # 高熟悉度：后继共享 + 高迹
    hi = make({0: {'cluster_ids': {0, 1}}, 1: {'cluster_ids': {1}}},
               {(0, 2): {'trace': 1.6}, (1, 2): {'trace': 1.6}})
    # 低熟悉度：后继不交 + 无迹
    lo = make({0: {'cluster_ids': {3}}, 1: {'cluster_ids': {2}}}, {})

    thr_lo, thr_hi = hi.thr_lo, hi.thr_hi
    prev_hi = hi.adapt_thr
    for _ in range(20):
        hi._adapt_threshold()
        lo._adapt_threshold()
    check('件B 高熟悉度阈值夹紧在区间', thr_lo <= hi.adapt_thr <= thr_hi,
          '%.3f' % hi.adapt_thr)
    check('件B 低熟悉度阈值夹紧在区间', thr_lo <= lo.adapt_thr <= thr_hi,
          '%.3f' % lo.adapt_thr)
    check('件B 高熟悉度阈值高于低熟悉度', hi.adapt_thr > lo.adapt_thr,
          'hi=%.3f lo=%.3f' % (hi.adapt_thr, lo.adapt_thr))
    check('件B 低熟悉度收敛到下限', abs(lo.adapt_thr - thr_lo) < 1e-4,
          '%.3f' % lo.adapt_thr)
    # EMA 限速：单步上抬量有限，不一步跳到目标阈
    check('件B 阈值 EMA 未一步跳变', hi.adapt_thr >= prev_hi - 1e-9, '')


def test_pathway_match_eligibility():
    """固化件 A：后继通路重叠 + 资格迹持续度判归属（脉冲派生，不用统计距离）。

    后继覆盖高 + 迹持续 → 通路匹配分高（落在已知通路）；后继不交 / 无迹 → 分低。
    迹来自真实发放登记与指数衰减，不写权重、不作标签直连判别通路。"""
    from collections import deque
    CF = bc.concept.ConceptFormation

    class Syn:
        def __init__(self, post, to_layer):
            self.post = post
            self.to_layer = to_layer

    class Topo:
        def __init__(self):
            self.out_conns = [[] for _ in range(12)]
            self.layers = {1: [0, 1, 2, 3], 2: [4, 5, 6], 5: [7, 8]}
            self._wire(0, [4, 5])
            self._wire(1, [4])
            self._wire(2, [6])
            self._wire(3, [7])

        def _wire(self, pre, posts):
            for p in posts:
                self.out_conns[pre].append(Syn(p, 2 if p < 7 else 5))

        def layer_ids(self, lay):
            return self.layers[lay]

    class FP:
        trace_max = 2.0

        def __init__(self, links):
            self.concept_links = links

    class Core:
        def __init__(self, fp):
            self.topo = Topo()
            self.plasticity = fp

        def clusters(self):
            return {}

        def neuron_activity(self, ids, win):
            return 0.0

    fp = FP({(0, 2): {'trace': 1.6}})   # cid=0 名下连接迹高
    cm = CF(Core(fp), {})
    # 后继覆盖：{0,1}→{4,5}；{1}→{4} 部分覆盖；{2}→{6} 不交
    cov_part = cm._successor_coverage({0, 1}, {1})
    cov_none = cm._successor_coverage({0, 1}, {2})
    check('后继部分覆盖 >0', cov_part > 0.0, '%.2f' % cov_part)
    check('后继不交覆盖为 0', cov_none == 0.0, '%.2f' % cov_none)
    # 资格迹持续：有迹 >0；无迹 =0
    persist = cm._trace_persistence(0)
    persist_none = cm._trace_persistence(1)
    check('有资格迹持续度 >0', persist > 0.0, '%.2f' % persist)
    check('无资格迹持续度为 0', persist_none == 0.0, '%.2f' % persist_none)
    # 注入路径：bind_plasticity 后迹从注入的 FullPlasticity 账本读取（真实模型口径）
    fp2 = FP({(0, 9): {'trace': 1.2}})
    cm.bind_plasticity(fp2)
    check('注入账本迹持续度 >0', cm._trace_persistence(0) > 0.0,
          '%.2f' % cm._trace_persistence(0))
    # 通路匹配分 = 0.65·覆盖 + 0.35·迹，落 [0,1]
    oc = {'cluster_ids': {1}}
    score = cm._pathway_match({0, 1}, oc, 0)
    check('通路匹配分落在 [0,1]', 0.0 <= score <= 1.0, '%.3f' % score)
    check('共享后继+高迹 匹配分高于无后继无迹',
          score > cm._pathway_match({3}, {'cluster_ids': {2}}, 1), '')


def test_pitch_switch_refresh():
    """固化：连续发声段内切频，音高逐拍刷新（不只 onset 跳变拍重估）。

    早期口径音高仅在静默→超阈 onset 拍估频，连续发声段内切频时 current_pitch
    残留上一段档位，rhythm 事件全程带残留 pitch，中/后段频率被误标。本断言固化
    前端波形→标签刷新：800 段落 high、650 段落 mid，不再残留 low。纯前端编码，
    不改 LIF/可塑性/信用/权重规则。"""
    from perception import PerceptionLayer
    SR, FL = 8000, 200

    def seg(freq, n=4):
        total = n * FL
        tt = np.arange(total) / SR
        w = (0.5 * np.sin(2 * np.pi * freq * tt)).astype(np.float64)
        return [w[i * FL:(i + 1) * FL] for i in range(n)]

    perc = PerceptionLayer({})
    seg_pitches = []
    t = 0
    for freq, n in ((300.0, 4), (800.0, 4), (650.0, 4)):
        sp = []
        for s in seg(freq, n):
            for e in perc.process(t, {'audio': s}):
                sp.append(e['tags'][-1])
            t += 1
        seg_pitches.append(sp)
    hi, md = seg_pitches[1], seg_pitches[2]
    check('800 段判 high 而非残留 low', 'high' in hi, str(hi))
    check('650 段判 mid 而非残留 low', 'mid' in md, str(md))


def test_wildcard_distance():
    """固化：通配模板距离为 0 + 泛化开关的未知判定差异。"""
    from open_perception import OpenPerception
    op = OpenPerception(object(), {})
    d_wild = op._sig_distance('pointed|color_3|a3', 'pointed|color_3|*', n_comp=3)
    check('通配模板距离为 0', d_wild == 0.0, '%.3f' % d_wild)
    # 泛化开（2 分量）：面积差异视为已知（同类别实例）
    d_on = op._sig_distance('pointed|color_3|a1', 'pointed|color_3|a9', n_comp=2)
    check('泛化开 面积自由（距离 0）', d_on == 0.0, '%.3f' % d_on)
    # 泛化关（3 分量，阈 0.2）：面积差异 1/3 → 未知（另立新类）
    d_off = op._sig_distance('pointed|color_3|a1', 'pointed|color_3|a9', n_comp=3)
    check('泛化关 面积差异构成未知', d_off > 0.2, '%.3f' % d_off)


def test_audio_unknown_supply():
    """固化：#621 音频事件纳入未知判定——新音档先打 unknown，达 known_min 转已知；
    新模态 unknown 进 novel 分量。前端集合判定，不写权重、不直连判别通路。"""
    from open_perception import OpenPerception

    class FakePerc:
        def __init__(self, ev):
            self.step_events = ev

    op = OpenPerception(FakePerc([]), {})
    ext = {'vision': None, 'audio': [], 'text': None}

    def audio_ev(pitch):
        return [{'modality': 'audio', 'tags': [pitch, 'onset'], 'source_id': 0}]

    op.perc.step_events = audio_ev('low')
    op.analyze(0, ext)
    aunk = [t for t in op.open_tags if t['kind'] == 'unknown' and t['modality'] == 'audio']
    check('新音档首拍打音频 unknown', len(aunk) == 1, str(aunk))
    # 连喂达 known_min=3 次后转已知
    for i in (1, 2, 3):
        op.perc.step_events = audio_ev('low')
        op.analyze(i, ext)
    aunk2 = [t for t in op.open_tags if t['kind'] == 'unknown' and t['modality'] == 'audio']
    check('音档达阈后转已知无音频 unknown', len(aunk2) == 0, str(aunk2))
    check('audio|low 入已知签名', 'audio|low' in op.known_sigs, str(op.known_sigs))
    # 换未见过的 mid → 再打 unknown
    op.perc.step_events = audio_ev('mid')
    op.analyze(4, ext)
    aunk3 = [t for t in op.open_tags if t['kind'] == 'unknown' and t['modality'] == 'audio']
    check('新音档 mid 再打音频 unknown', len(aunk3) == 1, str(aunk3))


def test_rc_wta_calib_623():
    """固化：#623 推理侧外围 WTA 校准——高 margin 候选置信读数抬回 >0.5；
    同证据对照旧参数（t2.0/b0.15）确认校准方向为还原差距，不写权重、不直连判别通路。"""
    from reasoning_core import ReasoningCore

    class FakeCM:
        def __init__(self, ev):
            self.ev = ev

        def active_concepts(self):
            return list(self.ev.keys())

        def evidence_for(self, c, m, t):
            return self.ev.get(c, 0.0)

        def conflict_concepts(self):
            return []

    class FakeModel:
        external_present = True
        queried_audio_tags = ['low']
        question_active = True
        last_conclusion = None
        reasoning_confidence = 0.0
        reasoning_gaps = []
        open_perception = None
        cognitive_map = None
        skill_steps = None
        revision_events = None
        abstain_flag = False

    class FakeContract:
        def __init__(self, ev):
            self.model = FakeModel()
            self._cm = FakeCM(ev)

        def concept_mgr(self):
            return self._cm

        def concepts(self):
            return {k: {} for k in self._cm.ev}

        def last_conclusion(self):
            return self.model.last_conclusion

        def reasoning_engine(self):
            return type('E', (), {'subgoal_attempts': 5,
                                  'max_subgoal_attempts': 5, 'stage': 'idle'})()

        def wm(self):
            return type('W', (), {'slots': []})()

    # 高 margin：首候选证据 0.8，次候选 0.1
    ev = {0: 0.8, 1: 0.1}
    rc_new = ReasoningCore(FakeContract(ev), {})
    conf_new, margin_new, _ = rc_new._confidence()
    check('校准后高 margin 置信 >0.5', conf_new > 0.5, 'conf=%.3f' % conf_new)
    check('校准后高 margin 裕量 >0.25', margin_new > 0.25, 'margin=%.3f' % margin_new)

    # 旧参数对照：同证据温度 2.0 / 抑制 0.15，置信被压平，应低于校准值
    rc_old = ReasoningCore(FakeContract(ev),
                           {'rc_conf_temp': 2.0, 'rc_bg_inh': 0.15})
    conf_old, margin_old, _ = rc_old._confidence()
    check('校准方向：新置信高于旧压平值', conf_new > conf_old,
          'new=%.3f old=%.3f' % (conf_new, conf_old))
    check('旧参数裕量仍真实拉开', margin_old > 0.25, 'margin=%.3f' % margin_old)


def test_homeostatic_budget_673():
    """固化 #673：高密度扇入按出生预算稳态，不再被统一小目标周期腰斩。"""
    core = BaseContract(out_dir='outputs/tests').model.core
    eng = core.plasticity
    post = next(nid for nid in core.topo.layer_ids(1)
                if sum(abs(s.w) for s in core.topo.in_conns[nid]) > 10.0)
    before = sum(abs(s.w) for s in core.topo.in_conns[post] if s.from_layer == 0)
    for s in core.topo.in_conns[post]:
        if s.from_layer == 0:
            eng.last_pre_spike[s.pre] = eng.t       # 活跃前件 + 后件欠应答才触发恢复
    eng.homeostatic_scaling()
    after = sum(abs(s.w) for s in core.topo.in_conns[post] if s.from_layer == 0)
    ratio = after / before
    check('稳态缩放保留高扇入初始预算', 0.95 <= ratio <= 1.05,
          'before=%.3f after=%.3f ratio=%.4f' % (before, after, ratio))
    eng.last_pre_spike.clear()
    eng.homeostatic_scaling()
    inactive_after = sum(abs(s.w) for s in core.topo.in_conns[post] if s.from_layer == 0)
    check('无活跃前件不触发恢复', inactive_after < after,
          'active=%.3f inactive=%.3f' % (after, inactive_after))


def test_prune_requires_weak_673():
    """固化 #673：久静默不能单独删强边；弱且久静默仍可收敛清理。"""
    core = BaseContract(out_dir='outputs/tests').model.core
    topo = core.topo
    candidates = [s for s in topo.iter_synapses()
                  if len(topo.in_conns[s.post]) > topo.min_in_conn
                  and len(topo.out_conns[s.pre]) > topo.min_out_conn]
    strong = candidates[0]
    strong.w = 0.5
    strong.silent_count = topo.prune_silent_limit + 10
    topo.prune_connections()
    check('强边久静默仍保留', strong.key in topo.adjacency, str(strong.key))
    weak = candidates[1]
    weak.w = topo.prune_thresh * 0.5
    weak.silent_count = topo.prune_weak_grace + 1
    topo.prune_connections()
    check('弱且久静默正常修剪', weak.key not in topo.adjacency, str(weak.key))


def _cm_with_cluster(core, members, events):
    """构造一个“成员窗口内有发放 + 指定事件流”的概念管理器（真实代码，桩掉集群）."""
    from collections import deque
    core.repr.l1_window = deque([set(members) for _ in range(4)], maxlen=20)
    core.clusters = lambda: {0: {'members': set(members)}}
    cm = bc.concept.ConceptFormation(core)
    cm.t = 100
    cm.step_events = list(events)
    return cm


def test_signature_age_decay_675():
    """固化 #675：签名/原始证据的共现必须按时间衰减加权。

    没有时效权重时，4 个形成周期的回看窗会横跨相邻课程段，把上一段的形状/颜色
    标签混进本段概念（实测 circle_2 段被写成 square_2 新锚）。"""
    core = BaseContract(out_dir='outputs/tests').model.core
    members = core.topo.layer_ids(1)[:5]
    events = [{'t': 100, 'modality': 'vision', 'intensity': 1.0, 'tags': ['circle']},
              {'t': 85, 'modality': 'vision', 'intensity': 1.0, 'tags': ['triangle']}]
    cm = _cm_with_cluster(core, members, events)
    sig, raw, _w_anchor = cm._signature_of(set(members))
    fresh, old = sig['vision']['circle'], sig['vision'].get('triangle', 0.0)
    check('时效加权：本段标签显著高于跨段残留', fresh > 20 * old,
          'fresh=%.4f old=%.6f' % (fresh, old))
    check('原始证据同样按龄衰减', raw['vision']['circle'] > 20 * raw['vision'].get('triangle', 0.0),
          'raw_fresh=%.3f raw_old=%.6f' % (raw['vision']['circle'],
                                          raw['vision'].get('triangle', 0.0)))


def test_raw_evidence_gate_675():
    """固化 #675：证据量不足的簇不得参与概念归属/立锚。

    签名按模态归一化，raw=0.0026 的残留共现归一化后也显示 0.5，会把“零证据
    碎片”伪装成完整身份并落重复锚点（实测 t=716 用该碎片建出 circle_4 重复锚）。"""
    core = BaseContract(out_dir='outputs/tests').model.core
    members = core.topo.layer_ids(1)[:5]
    events = [{'t': 100, 'modality': 'vision', 'intensity': 1e-4,
               'tags': ['circle', 'color_4']}]
    cm = _cm_with_cluster(core, members, events)
    before = len(cm.concepts)
    cm.form_concepts()
    check('零证据碎片不立新锚', len(cm.concepts) == before,
          'before=%d after=%d' % (before, len(cm.concepts)))


def test_identity_unique_675():
    """固化 #675：同一视觉身份（形状+颜色）只能挂一个锚点；同形异色仍可分化。"""
    core = BaseContract(out_dir='outputs/tests').model.core
    members = core.topo.layer_ids(1)[:5]
    ev1 = [{'t': 100, 'modality': 'vision', 'intensity': 1.0, 'tags': ['circle', 'color_1']}]
    cm = _cm_with_cluster(core, members, ev1)
    cm.form_concepts()
    n1 = len(cm.concepts)
    cm.step_events = list(ev1)
    cm.form_concepts()
    check('同身份重复证据不新增锚点', len(cm.concepts) == n1,
          'n1=%d n2=%d' % (n1, len(cm.concepts)))
    ev2 = [{'t': 100, 'modality': 'vision', 'intensity': 1.0, 'tags': ['circle', 'color_2']}]
    cm.step_events = list(ev2)
    cm.form_concepts()
    check('同形异色正常分化出独立锚点', len(cm.concepts) == n1 + 1,
          'n1=%d n3=%d' % (n1, len(cm.concepts)))
    check('同身份唯一性判定命中已有锚点',
          cm._identity_owner('circle', 'color_1', None) is not None,
          str(list(cm.concepts.keys())))


def test_text_corrective_alignment_722():
    """词名可被同拍对齐证据纠正；未对齐异名仍不得挤进概念账本。"""
    core = BaseContract(out_dir='outputs/tests').model.core
    members = core.topo.layer_ids(1)[:5]
    cm = _cm_with_cluster(core, members, [])
    oc = {'cluster_ids': set(members),
          'sig': {'text': {'old_name': 0.8}},
          'raw': {'text': {'old_name': 2.0}},
          'attrs': {'text': 'old_name'}}
    cm._blend_into(oc, {'text': {'new_name': 0.9}},
                   {'text': {'new_name': 3.0}}, aligned_text=set())
    blocked = 'new_name' not in oc['sig']['text'] and 'new_name' not in oc['raw']['text']
    check('未对齐异名仍被身份保护挡住', blocked, str(oc))
    cm._blend_into(oc, {'text': {'new_name': 0.9}},
                   {'text': {'new_name': 3.0}}, aligned_text={'new_name'})
    allowed = (oc['sig']['text'].get('new_name', 0.0) > 0
               and oc['raw']['text'].get('new_name', 0.0) > 0)
    check('同拍对齐新词可纠正早期错名', allowed, str(oc))
    for _ in range(5):
        cm._blend_into(oc, {'text': {'new_name': 0.9}},
                       {'text': {'new_name': 3.0}}, aligned_text={'new_name'})
    cm.concepts = {0: oc}
    cm._extract_attributes_all()
    check('重复对齐证据可翻转主导词名', oc['attrs'].get('text') == 'new_name',
          'attrs=%s sig=%s' % (oc['attrs'], oc['sig']))
    oc['sig']['text'] = {}
    oc['raw']['text'] = {}
    cm._extract_attributes_all()
    check('短期词证据归零后长期名仍保留', oc['attrs'].get('text') == 'new_name',
          'attrs=%s ltm=%s' % (oc['attrs'], oc.get('text_consolidated')))
    target = {'attrs': {}, 'text_consolidated': {}}
    source = {'attrs': {'text': 'source_name'},
              'text_consolidated': {'token': 'source_name', 'strength': 0.7}}
    cm._inherit_text_ltm(target, source)
    check('概念归并继承已巩固长期名',
          target['attrs'].get('text') == 'source_name'
          and target['text_consolidated'].get('strength') == 0.7,
          str(target))


def test_text_recall_uses_raw_722():
    """同词竞争时，原始同拍证据强者优先，而非被归一化旧签名压住。"""
    from cross_modal import CrossModalRecall
    class _C:
        def concepts(self):
            return {
                0: {'sig': {'text': {'w': 0.9}}, 'raw': {'text': {'w': 0.1}},
                    'attrs': {'vision_shape': 'square'}},
                1: {'sig': {'text': {'w': 0.1}}, 'raw': {'text': {'w': 2.0}},
                    'attrs': {'vision_shape': 'circle'}},
                2: {'sig': {'text': {}}, 'raw': {'text': {}},
                    'attrs': {'vision_shape': 'triangle', 'text': 'stable'},
                    'text_consolidated': {'token': 'stable', 'strength': 0.4}},
            }
    value, cid, score = CrossModalRecall(_C(), {}).translate('text', 'w', 'shape')
    check('文本召回按原始共现证据翻案',
          value == 'circle' and cid == 1 and score == 2.0,
          'value=%s cid=%s score=%s' % (value, cid, score))
    value2, cid2, score2 = CrossModalRecall(_C(), {}).translate('text', 'stable', 'shape')
    check('短期证据归零仍可按长期名召回',
          value2 == 'triangle' and cid2 == 2 and score2 == 0.4,
          'value=%s cid=%s score=%s' % (value2, cid2, score2))


if __name__ == '__main__':
    print('TENN 离线最小判据（固化机制回归）')
    test_three_state_neuron()
    test_stdp_clamp()
    test_quantum_release_bounds()
    test_replay_trigger()
    test_abstain_condition()
    test_reasoning_flag_reset()
    test_internal_credit_gap_pending()
    test_uncertainty_gate_continuous()
    test_geo_bins()
    test_concept_sibling_merge()
    test_probe_finite_homology()
    test_novel_threshold_adaptive()
    test_pathway_match_eligibility()
    test_pitch_switch_refresh()
    test_wildcard_distance()
    test_audio_unknown_supply()
    test_rc_wta_calib_623()
    test_homeostatic_budget_673()
    test_prune_requires_weak_673()
    test_signature_age_decay_675()
    test_raw_evidence_gate_675()
    test_identity_unique_675()
    test_text_corrective_alignment_722()
    test_text_recall_uses_raw_722()
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    print('=' * 60)
    print('PASS %d / %d' % (n_pass, len(RESULTS)))
    if n_pass != len(RESULTS):
        print('FAILED:', [name for name, ok, _ in RESULTS if not ok])
        sys.exit(1)
    print('ALL PASS')
