# -*- coding: utf-8 -*-
"""
train_curriculum.py —— 成体系事件流课程训练（类人学习节奏，规模可配置）

人类学习编排（对应认知发展/间隔重复/渐进练习规律，不是一次性塞碎片刺激）：
    段一 情境入门：单对象连贯多拍呈现，形/色/声/名在同一拍稳定共现，
        先把单个表征绑稳，不穿插其他对象。
    段二 间隔巩固·首轮：已学对象按短间隔交替复现，间隔小先稳住表征；
        每次复现做轻变式（尺寸/位置微变），非同帧重复堆步数。
    段三 组合对比：多对象同框建部件共现（part_of）；随后引入声音/身份
        对比段，做假设修订与 abstain 训练。
    段四 间隔巩固·二轮：复现间隔拉长，继续轻变式，检验表征不随间隔漂移。
    段五 任务闭环与弱侧复习：情境内提问→复现→二元成败反馈；长尾对象按
        自然间隔回归巩固，不人为隔拍静默造长尾，由 M2 内生调度识别长尾。

合规口径（红线）：
    - core_overrides 只扩容量（层规模/连接上限/并发槽位），中心动力学规则、
      可塑性规则、门控配方不变；不引入旁路 MLP/统计头，不做反传/梯度。
    - 环境反馈只作二元成败信用（±1），经资格迹/门控作用已发生事件。
    - 本脚本是脚手架：只做事件注入、状态采集、报告落盘，不改写神经元/突触
      内部状态；所有指标来自真实运行后的只读账本，不在事后修正输出。

运行：
    cd panda_roll
    python train_curriculum.py --scale both     # small 基线 + large 扩建对照
    python train_curriculum.py --scale large
"""

import os
import json
import argparse
import numpy as np

from model import TENNGeneralModel

# ---------------------------------------------------------------- 场景渲染

H, W = 16, 16
BLUE, RED, GREEN = 1, 2, 3


def _make_frame(shapes):
    """shapes = [(kind, color, cx, cy, size), ...] 显式渲染到 16×16 整数帧。

    triangle 用真直角三角形（wedge：直角顶点 (cx,cy)，向右下延伸，斜边
    (cx+size,cy)-(cx,cy+size)），与 verify_shape_607 的真三角一致；旧版用曼哈顿
    距离 abs(x-cx)+abs(y-cy)<=size 画的是菱形，致前端实测 quad、概念名不副实。"""
    frame = np.zeros((H, W), dtype=np.int32)
    for kind, color, cx, cy, size in shapes:
        for y in range(H):
            for x in range(W):
                if kind == 'circle' and (x - cx) ** 2 + (y - cy) ** 2 <= size * size:
                    frame[y, x] = color
                elif kind == 'square' and abs(x - cx) <= size and abs(y - cy) <= size:
                    frame[y, x] = color
                elif kind == 'triangle' and 0 <= (x - cx) <= size \
                        and 0 <= (y - cy) <= (size - (x - cx)):
                    frame[y, x] = color
                elif kind == 'quad' and abs(x - cx) + abs(y - cy) <= size:
                    # 菱形（未在课程出现过的形状类）：前端实测判为 quad，用真菱形渲染
                    frame[y, x] = color
    return frame


FRAME_CIRCLE = _make_frame([('circle', BLUE, 4, 8, 4)])
FRAME_SQUARE = _make_frame([('square', RED, 12, 8, 3)])
# 三对象同框（组合概念）：圆左下、方右下、真三角左上，彼此不黏连、均在帧内。
FRAME_TRIO = _make_frame([('circle', BLUE, 4, 10, 3), ('square', RED, 12, 10, 2),
                          ('triangle', GREEN, 4, 2, 4)])
FRAME_TRIANGLE = _make_frame([('triangle', GREEN, 5, 4, 6)])
# 轻变式（间隔巩固用）：同类换尺寸/位置，不换类别，检验类别内泛化。
FRAME_CIRCLE_V2 = _make_frame([('circle', BLUE, 11, 8, 3)])
FRAME_SQUARE_V2 = _make_frame([('square', RED, 4, 8, 2)])
FRAME_TRIANGLE_V2 = _make_frame([('triangle', GREEN, 9, 6, 4)])


def _make_tone(freq, n_steps=16, frame_len=200, sr=8000):
    total = n_steps * frame_len
    tt = np.arange(total) / float(sr)
    wave = (0.5 * np.sin(2.0 * np.pi * freq * tt)).astype(np.float64)
    return [wave[i * frame_len:(i + 1) * frame_len] for i in range(n_steps)]


LOW = _make_tone(300.0)
HIGH = _make_tone(800.0)
# 绿三角专属持续线索：与其簇同拍共现，累积自己的音频证据快照。
WEAK = _make_tone(650.0)

NAMING_BLUE = 'this is the blue circle'
NAMING_RED = 'this is the red square'
NAMING_TRIANGLE = 'this is the green triangle'
QUESTION_SOUND = 'which object matches the sound'
QUESTION_BLUE = 'which object is blue'

# 身份对照真值（与冻结账本标签口径一致：shape 字符串, color 标签字符串）
BLUE_CIRCLE_ID = ('circle', 'color_1')
RED_SQUARE_ID = ('square', 'color_2')

# ---------------------------------------------------------------- 规模配置
# #608 诊断：基座 replay 三重门结构（静默+能量+冷却）保留，仅门槛数值适配
# 课程节奏——max_event_age 120 偏短，静默期满前素材超龄出缓冲，片段永不归档；
# min_silence 42 对课程静默段过长。此为外围调度参数，未改中心 LIF/STDP/信用规则。
REPLAY_COURSE = {
    'replay_min_silence': 28,      # 静默门槛（原 42，短素材阶段Ⅰ敏感）
    'min_event_age': 20,           # 可重放事件最小年龄（原 30）
    'max_event_age': 260,          # 事件保留年龄（原 120，覆盖课程全程）
}

# small = 冻结基线（None 透传，276 神经元）；large = 同类 LIF 主链内扩容量 ~2×；
# xlarge = 适度再扩（+25% 宽度，连接上限随神经元放大），规则配方仍不变。
SCALES = {
    'small': {
        'core_overrides': dict(REPLAY_COURSE),
        'note': '冻结基线：layer_sizes [64,96,48,24,32,12] = 276 神经元；重放门槛课程适配。',
    },
    'large': {
        'core_overrides': {
            'layer_sizes': [128, 192, 96, 48, 64, 24],   # 552 神经元
            'max_total_conn': 40000,
            'max_concurrent': 6,
            'slot_width': 4,
            **REPLAY_COURSE,
        },
        'note': '同类 LIF 主链扩容量：552 神经元，连接上限 40000，并发槽位 6/4；规则配方不变。',
    },
    'xlarge': {
        'core_overrides': {
            'layer_sizes': [160, 240, 120, 60, 80, 30],   # 690 神经元
            'max_total_conn': 50000,
            'max_concurrent': 6,
            'slot_width': 4,
            **REPLAY_COURSE,
        },
        'note': '适度再扩容量：690 神经元（较 large +25%），连接上限 50000，并发槽位 6/4；规则配方不变。',
    },
}


def _concept_identity(model, cid):
    info = model.contract.concept_mgr().recall(cid)
    if info is None:
        return None
    return (info['attrs'].get('vision_shape'), info['attrs'].get('vision_color'))


def snapshot(model, t):
    """采集一拍的全部只读指标（不改动任何状态）。"""
    concepts = model.contract.concepts()
    named = [c for c in concepts.values() if c.get('name')]
    rel = model.concept_rel.summary()
    meta = model.meta.summary()
    rc = model.reasoning_core.summary()
    ext = model.ext_int.summary()
    wspace = model.workspace.current()
    concl = model.model.last_conclusion
    winner = concl.get('winner') if concl else None
    core = model.model.core
    gr = model.general_replay.summary()
    ic_obj = getattr(model, 'internal_credit_obj', None)
    novel = 0.0
    if ic_obj is not None and hasattr(ic_obj, '_components'):
        _, _c, novel, _g = ic_obj._components(t)
    return {
        't': int(t),
        'novel': round(float(novel), 4),
        'n_neurons': len(core.neurons),
        'n_connections': core.topo.total_connections(),
        'n_clusters': len(core.clusters()),
        'n_replay_segments': len(core.replay_segments()),
        'n_concepts': len(concepts),
        'n_named': len(named),
        'categories': rel['categories'],
        'n_part_of': len(rel['part_of']),
        'n_prov': rel.get('n_prov', 0),
        'prov_expired': rel.get('expired', 0),
        'phase_s': rel.get('phase_s', 0.0),
        'n_combo_tags': len(model.open_perception.combos()),
        'combo_evidence': rel.get('combo_evidence', {}),
        'n_hypotheses': len(rel['hypotheses']),
        'confidence': rc['confidence'],
        'margin': rc['margin'],
        'branch': rc.get('branch', '?'),
        'rc_winner': rc['winner'],
        'evidence_log_len': rc['log_len'],
        'abstain': bool(meta['abstain']),
        'revisions': int(meta['revisions']),
        'n_active_goals': len(model.goals.active_goals()),
        'replay_uses': len(model.general_replay.uses),
        'weak_replays': int(gr.get('weak_replays', 0)),
        'short_replays': int(gr.get('short_replays', 0)),
        'weak_log_len': int(gr.get('weak_log_len', 0)),
        # 件 C：弱探测收口计数（同源分化 / 全新独立）
        'probe_locked': int(gr.get('probe_locked', 0)),
        'probe_same': int(gr.get('probe_same', 0)),
        'probe_novel': int(gr.get('probe_novel', 0)),
        # 件 B：新奇阈值自适应与群体熟悉度基线（观测留档）
        'adapt_thr': round(float(getattr(model.contract.concept_mgr(),
                                        'adapt_thr', 0.35)), 4),
        'fam_cov': round(float(getattr(model.contract.concept_mgr(),
                                       'fam_cov', 0.0)), 4),
        'fam_trace': round(float(getattr(model.contract.concept_mgr(),
                                        'fam_trace', 0.0)), 4),
        'ic': round(float(getattr(model.internal_credit, 'ic', 0.0)), 4),
        'workspace_channel': wspace.get('channel'),
        'switch': ext['switch'],
        'winner': winner,
        'winner_identity': _concept_identity(model, winner) if winner is not None else None,
        'abstain_flag': bool(getattr(model.model, 'abstain_flag', False)),
    }


# ---------------------------------------------------------------- 课程定义

class Curriculum:
    """按阶段顺序驱动模型，逐阶段采集快照与信用判定。"""

    def __init__(self, out_dir='outputs/curriculum', seed=20261209,
                 scale_name='large', core_overrides=None):
        self.out_dir = out_dir
        self.scale_name = scale_name
        os.makedirs(out_dir, exist_ok=True)
        self.model = TENNGeneralModel(out_dir=out_dir, seed=seed,
                                       core_overrides=core_overrides)
        ov = core_overrides or {}
        # 阶段间静默巩固窗步数（#624）：核心重放触发需一段无输入静默期；
        # 课程连续喂输入导致 silence 不达门槛、segments=0。此为训练调度参数，
        # 不喂输入/不给信用/不写权重，核心巩固仍走既有资格迹/门控通路。
        self.silence_steps = int(ov.get('course_silence_steps', 28))
        self.t = 0
        self.stage_reports = []
        self.trace = []

    # ---- 段一：情境入门（单对象连贯建立，形/色/声/名同拍共现）--------------
    def _ev_s1_blue(self, i):
        ext = {'vision': FRAME_CIRCLE, 'audio': LOW[i % len(LOW)]}
        if i % 6 == 0:
            ext['text'] = NAMING_BLUE
        return ext

    def _ev_s2_square(self, i):
        ext = {'vision': FRAME_SQUARE, 'audio': HIGH[i % len(HIGH)]}
        if i % 6 == 0:
            ext['text'] = NAMING_RED
        return ext

    def _ev_s3_triangle(self, i):
        ext = {'vision': FRAME_TRIANGLE, 'audio': WEAK[i % len(WEAK)]}
        if i == 8:
            ext['text'] = NAMING_TRIANGLE
        return ext

    # ---- 段二/四：间隔巩固（短间隔→间隔拉长，轻变式，非同帧重复）-----------
    def _spaced(self, i, cycle_n, variant):
        """三对象按槽位交替复现；对象-线索一致（圆=LOW/方=HIGH/三角=WEAK）。"""
        slot = i % cycle_n
        if slot == cycle_n - 1:
            return {}                       # 静默槽：拉开同对象复现间隔
        v2 = (i // cycle_n) % 2 == 1
        if slot == 0:
            return {'vision': FRAME_CIRCLE_V2 if v2 and variant else FRAME_CIRCLE,
                    'audio': LOW[i % len(LOW)]}
        if slot == 1:
            return {'vision': FRAME_SQUARE_V2 if v2 and variant else FRAME_SQUARE,
                    'audio': HIGH[i % len(HIGH)]}
        return {'vision': FRAME_TRIANGLE_V2 if v2 and variant else FRAME_TRIANGLE,
                'audio': WEAK[i % len(WEAK)]}

    def _ev_s4_spaced1(self, i):
        """首轮：cycle 3，短间隔交替，先稳住刚学表征。"""
        return self._spaced(i, 3, variant=True)

    def _ev_s7_spaced2(self, i):
        """二轮：cycle 4，插入静默槽拉长间隔，检验表征不随间隔漂移。"""
        return self._spaced(i, 4, variant=True)

    def _ev_s8_spaced3(self, i):
        """三轮：cycle 5，静默槽再加长，间隔复现第三轮，继续轻变式。"""
        return self._spaced(i, 5, variant=True)

    # ---- 段三：组合对比（多对象同框 → 对比冲突做假设修订）-----------------
    def _ev_s5_trio(self, i):
        return {'vision': FRAME_TRIO}

    def _ev_s6_conflict(self, i):
        ext = {'vision': FRAME_SQUARE, 'audio': HIGH[i % len(HIGH)]}
        return ext

    # ---- 段五：任务闭环 + 弱侧自然复习（情境内提问→复现→二元反馈）----------
    def _ev_s8_blue_task(self, i):
        ext = {'vision': FRAME_CIRCLE}
        if i == 0:
            ext['text'] = QUESTION_SOUND
        if i < 8:
            ext['audio'] = LOW[i % len(LOW)]
        return ext

    def _ev_s9_weak_review(self, i):
        """长尾对象（绿三角）按自然间隔回归：每 5 拍回归 2 拍，配 WEAK 线索；
        不隔拍静默人造长尾。收尾带一次弱侧提问（非蓝问蓝）。"""
        ext = {}
        if i % 5 in (0, 1):
            ext = {'vision': FRAME_TRIANGLE_V2 if i % 10 == 5 else FRAME_TRIANGLE,
                   'audio': WEAK[i % len(WEAK)]}
        if i == 0:
            ext['text'] = QUESTION_BLUE
        return ext

    def _ev_s10_recheck(self, i):
        ext = {'vision': FRAME_CIRCLE}
        if i == 0:
            ext['text'] = QUESTION_SOUND
        if i < 8:
            ext['audio'] = LOW[i % len(LOW)]
        return ext

    # ---- 阶段信用判定（二元成败，环境层观测）------------------------------
    def _credit_hit_blue(self):
        snap = snapshot(self.model, self.t)
        if snap['winner_identity'] == BLUE_CIRCLE_ID:
            return 1, 'blue_task_hit'
        if snap['abstain']:
            return 0, 'abstain_pending'
        return -1, 'blue_task_miss'

    def _credit_conflict(self):
        snap = snapshot(self.model, self.t)
        if snap['winner_identity'] == RED_SQUARE_ID:
            return -1, 'conflict_sided_to_red'
        if snap['abstain']:
            return 1, 'conflict_abstained'
        return 0, 'conflict_neutral'

    def _credit_weak_ask(self):
        """弱侧提问二元信用：abstain=正确（三角非蓝，证据不足应拒答）；
        误指弱侧绿三角=弱侧判别失败 -1；其余 0 中性。
        判定用弱侧对象的颜色身份 color_3（绿）而非形状文本——课程 triangle 帧
        渲染为菱形致前端实测 vision_shape=quad，硬编码 'triangle' 会漏判误指。"""
        snap = snapshot(self.model, self.t)
        if snap['abstain']:
            return 1, 'weak_ask_abstained'
        if snap['winner_identity'] is not None and \
                snap['winner_identity'][1] == 'color_3':
            return -1, 'weak_ask_miss'
        return 0, 'weak_ask_neutral'

    # ---- 跑一个阶段 -------------------------------------------------------
    def run_stage(self, label, steps, event_fn, credit_fn=None):
        snaps = []
        reason = 'neutral'
        for i in range(steps):
            ext = event_fn(i)
            credit = 0
            if credit_fn is not None and i >= steps - 3:
                credit, reason = credit_fn()
            self.model.step(self.t, ext, credit=credit)
            snaps.append(snapshot(self.model, self.t))
            self.t += 1
        report = {
            'stage': label,
            'steps': steps,
            'snapshots': snaps,
            'credit_reason': reason,
            'last': snaps[-1],
        }
        self.stage_reports.append(report)
        self.trace.extend(snaps)
        return report

    # ------------------------------------------------------------------ #
    def _silence_window(self):
        """阶段间静默巩固窗（#624）：无输入步，核心重放静默期满后触发巩固。

        不喂输入、不给信用、不写权重；巩固仍走既有资格迹/门控通路。静默步数
        ≥min_silence，让核心三条件（静默+能量+冷却）满足，片段得以归档。
        返回窗末快照。"""
        for _ in range(self.silence_steps):
            self.model.step(self.t, {}, credit=0)
            self.t += 1
        snap = snapshot(self.model, self.t)
        self.trace.append(snap)
        return snap

    # ---- 全课程 ----------------------------------------------------------
    def _stage_plan(self):
        """五段十一步：情境入门(S1-S3) → 间隔巩固首轮(S4) → 组合对比(S5-S6)
        → 间隔巩固二轮(S7)/三轮(S8) → 任务闭环+弱侧复习(S9-S11)。
        多轮续跑时同一课程在已学模型上重复呈现（类人间隔复习），不重置状态。"""
        return [
            ('S1 入门·蓝圆连贯(形/色/声/名共现)', 18, self._ev_s1_blue, None),
            ('S2 入门·红方连贯(形/色/声/名共现)', 16, self._ev_s2_square, None),
            ('S3 入门·三角连贯(形/色/声/名共现)', 16, self._ev_s3_triangle, None),
            ('S4 间隔巩固·首轮交替(短间隔+轻变式)', 28, self._ev_s4_spaced1, None),
            ('S5 组合同框(part_of 共现)', 24, self._ev_s5_trio, None),
            ('S6 对比冲突(假设修订)', 16, self._ev_s6_conflict, self._credit_conflict),
            ('S7 间隔巩固·二轮拉长(间隔+轻变式)', 24, self._ev_s7_spaced2, None),
            ('S8 间隔巩固·三轮拉长(间隔+轻变式)', 24, self._ev_s8_spaced3, None),
            ('S9 蓝圆任务闭环(首任务)', 24, self._ev_s8_blue_task, self._credit_hit_blue),
            ('S10 三角弱侧自然复习+提问', 22, self._ev_s9_weak_review, self._credit_weak_ask),
            ('S11 蓝圆复查(旧任务保留)', 24, self._ev_s10_recheck, self._credit_hit_blue),
        ]

    def run_round(self, r):
        """在同一模型上跑一轮完整课程；返回本轮阶段报告切片。"""
        start = len(self.stage_reports)
        stages = self._stage_plan()
        if r == 0:
            print('=' * 76)
            print('规模 [%s]：%s' % (self.scale_name, SCALES[self.scale_name]['note']))
            print('=' * 76)
        for idx, (label, steps, ev_fn, credit_fn) in enumerate(stages):
            rep = self.run_stage(label, steps, ev_fn, credit_fn)
            # 阶段间插入静默巩固窗（最后阶段后不再静默），供核心重放触发归档
            if idx < len(stages) - 1:
                self._silence_window()
            last = rep['last']
            print('-' * 76)
            print('■ [轮 %d] %s' % (r + 1, label))
            print('  容量: 神经元=%d 连接=%d 集群=%d 重放片段=%d'
                  % (last['n_neurons'], last['n_connections'], last['n_clusters'],
                     last['n_replay_segments']))
            print('  概念=%d 有命名=%d 类别=%s part_of=%d 假设=%d'
                  % (last['n_concepts'], last['n_named'], last['categories'],
                     last['n_part_of'], last['n_hypotheses']))
            print('  置信=%.3f 缺口=%d abstain=%s 修订=%d 活跃目标=%d'
                  % (last['confidence'], last['evidence_log_len'], last['abstain'],
                     last['revisions'], last['n_active_goals']))
            print('  通用重放=%d(弱侧=%d 短窗=%d) 工作空间=%s 内外切换=%.3f'
                  % (last['replay_uses'], last['weak_replays'], last['short_replays'],
                     last['workspace_channel'], last['switch']))
            print('  阶段 s=%.3f 临时边=%d 过期=%d part_of正式=%d 新奇=%.3f'
                  % (last['phase_s'], last['n_prov'], last['prov_expired'],
                     last['n_part_of'], last['novel']))
            print('  结论 winner=%s 身份=%s' % (last['winner'], last['winner_identity']))
            if credit_fn is not None:
                print('  环境信用判定: %s' % rep['credit_reason'])
        return self.stage_reports[start:]

    def _round_summary(self, round_reports, r):
        """一轮末关键读数（固定索引：S9=8 首任务，S10=9 弱侧，S11=10 复查）。"""
        s8 = round_reports[8]['last']
        s9 = round_reports[9]['last']
        s10 = round_reports[10]['last']
        retained = (s8['winner_identity'] is not None and
                    s10['winner_identity'] is not None and
                    s8['winner_identity'] == s10['winner_identity'])
        return {
            'round': r + 1,
            't': self.t,
            'n_concepts': s10['n_concepts'],
            'n_named': s10['n_named'],
            'categories': s10['categories'],
            'n_part_of': s10['n_part_of'],
            'n_prov': s10['n_prov'],
            'prov_expired': s10['prov_expired'],
            'phase_s': s10['phase_s'],
            'n_replay_segments': s10['n_replay_segments'],
            'confidence': s10['confidence'],
            'margin': s10['margin'],
            'abstain': s10['abstain'],
            'weak_replays': s9['weak_replays'],
            'short_replays': s9['short_replays'],
            'replay_uses': s10['replay_uses'],
            'ic': s10['ic'],
            'novel': s10['novel'],
            'probe_locked': s10['probe_locked'],
            'probe_same': s10['probe_same'],
            'probe_novel': s10['probe_novel'],
            'adapt_thr': s10['adapt_thr'],
            'fam_cov': s10['fam_cov'],
            'fam_trace': s10['fam_trace'],
            'first_task_identity': s8['winner_identity'],
            'weak_ask_identity': s9['winner_identity'],
            'recheck_identity': s10['winner_identity'],
            'weak_ask_reason': round_reports[9]['credit_reason'],
            'old_task_retained': retained,
        }

    def run(self, rounds=1):
        round_summaries = []
        round_reports_all = []
        for r in range(int(rounds)):
            rr = self.run_round(r)
            round_reports_all.append(rr)
            round_summaries.append(self._round_summary(rr, r))

        # 汇总口径基于最后一轮（保留判定 / 旧任务长程记忆）
        last = round_summaries[-1]
        last_reports = round_reports_all[-1]
        retained = last['old_task_retained']

        summary = {
            'scale': self.scale_name,
            'scale_note': SCALES[self.scale_name]['note'],
            'rounds': int(rounds),
            'total_steps': self.t,
            'capacity': {'n_neurons': last_reports[10]['last']['n_neurons'],
                         'n_connections': last_reports[10]['last']['n_connections'],
                         'n_clusters': last_reports[10]['last']['n_clusters'],
                         'n_replay_segments': last_reports[10]['last']['n_replay_segments']},
            'start_concepts': round_reports_all[0][0]['last']['n_concepts'],
            'end_concepts': last['n_concepts'],
            'end_named': last['n_named'],
            'end_categories': last['categories'],
            'end_part_of': last['n_part_of'],
            'end_n_prov': last['n_prov'],
            'end_prov_expired': last['prov_expired'],
            'end_phase_s': last['phase_s'],
            'end_confidence': last['confidence'],
            'end_abstain': last['abstain'],
            'end_replay_uses': last['replay_uses'],
            'end_weak_replays': last['weak_replays'],
            'end_short_replays': last['short_replays'],
            'end_novel': last['novel'],
            'end_probe_locked': last['probe_locked'],
            'end_probe_same': last['probe_same'],
            'end_probe_novel': last['probe_novel'],
            'end_adapt_thr': last['adapt_thr'],
            'end_fam_cov': last['fam_cov'],
            'end_fam_trace': last['fam_trace'],
            'first_task_identity': last['first_task_identity'],
            'weak_ask_identity': last['weak_ask_identity'],
            'recheck_identity': last['recheck_identity'],
            'weak_ask_reason': last['weak_ask_reason'],
            'old_task_retained': retained,
            'round_summaries': round_summaries,
            'stage_reports': self.stage_reports,
        }

        suffix = 'r%d' % int(rounds)
        report_path = os.path.join(self.out_dir,
                                  'curriculum_report_%s_%s.json' % (self.scale_name, suffix))
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

        print('=' * 76)
        print('■ 汇总 [%s · %d 轮]' % (self.scale_name, int(rounds)))
        for rs in round_summaries:
            print('  轮 %d: 步数=%d 概念=%d 命名=%d part_of=%d 临时边=%d s=%.3f 片段=%d '
                  '弱侧=%d 短窗=%d 置信=%.3f 新奇=%.3f 保留=%s'
                  % (rs['round'], rs['t'], rs['n_concepts'], rs['n_named'], rs['n_part_of'],
                     rs['n_prov'], rs['phase_s'], rs['n_replay_segments'], rs['weak_replays'],
                     rs['short_replays'], rs['confidence'], rs['novel'],
                     '保留' if rs['old_task_retained'] else '退化/未定论'))
        print('  首任务(S9)=%s 复查(S11)=%s 保留判定=%s'
              % (summary['first_task_identity'], summary['recheck_identity'],
                 '保留' if retained else '退化/未定论'))
        print('  弱侧提问(S10)=%s 判定=%s'
              % (summary['weak_ask_identity'], summary['weak_ask_reason']))
        print('  最终置信=%.3f abstain=%s' % (summary['end_confidence'], summary['end_abstain']))
        print('  报告落盘: %s' % report_path)
        return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scale', choices=['small', 'large', 'xlarge', 'both'], default='both')
    ap.add_argument('--seed', type=int, default=20261209)
    ap.add_argument('--rounds', type=int, default=1,
                    help='同一模型续跑课程轮数（类人间隔复习，状态不重置）')
    args = ap.parse_args()

    scales = ['small', 'large', 'xlarge'] if args.scale == 'both' else [args.scale]
    summaries = {}
    for sc in scales:
        cfg = SCALES[sc]
        cur = Curriculum(out_dir=os.path.join('outputs', 'curriculum'),
                         seed=args.seed, scale_name=sc,
                         core_overrides=cfg['core_overrides'])
        summaries[sc] = cur.run(rounds=args.rounds)

    if len(summaries) > 1:
        print('#' * 76)
        print('■ 规模对照（small 基线 / large / xlarge，%d 轮）' % args.rounds)
        for sc, s in summaries.items():
            print('  [%s] 神经元=%d 连接=%d 概念=%d 命名=%d 置信=%.3f 重放=%d 保留=%s'
                  % (sc, s['capacity']['n_neurons'], s['capacity']['n_connections'],
                     s['end_concepts'], s['end_named'], s['end_confidence'],
                     s['end_replay_uses'], s['old_task_retained']))


if __name__ == '__main__':
    main()
