# -*- coding: utf-8 -*-
"""
train_curriculum.py —— 成体系事件流课程训练（类人学习节奏，规模可配置）

设计原则（对应人类学习规律，不是一次性塞全部刺激）：
    P1  入门概念 A：同一对象反复呈现 + 共现命名，先建立概念与词绑定
    P2  静默巩固：留静默拍，靠内部重放/回忆巩固，检验表征自持
    P3  入门概念 B：第二个对象 + 命名，避免单概念偏置
    P4  提问复现（旧任务闭环）：提问 + 线索复现，给足推理窗口
    P5  组合场景：多对象同框，形成部件组合结构（part_of）
    P6  新对象零样本：未预先命名的三角，观察是否另立新类别
    P7  冲突证据：旧绑定对象配冲突声音，触发假设修订 / abstain / 负信用回滚
    P8  静默回忆：长静默期，检验旧概念不遗忘
    P9  第二任务：换一个提问，检验学新任务后旧任务身份不退化
    P10 旧任务复查：回到旧提问，身份对照 P4 判定长程保留

合规口径（红线）：
    - core_overrides 只扩容量（层规模/连接上限/并发槽位），中心动力学规则、
      可塑性规则、门控配方不变；不引入旁路 MLP/统计头，不做反传/梯度。
    - 环境反馈只作二元成败信用（±1），经资格迹/门控作用已发生事件。
    - 本脚本是脚手架：只做事件注入、状态采集、报告落盘，不改写神经元/突触内部状态。
    - 所有指标来自真实运行后的只读账本，不在事后修正输出。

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
    """shapes = [(kind, color, cx, cy, size), ...] 显式渲染到 16×16 整数帧。"""
    frame = np.zeros((H, W), dtype=np.int32)
    for kind, color, cx, cy, size in shapes:
        for y in range(H):
            for x in range(W):
                if kind == 'circle' and (x - cx) ** 2 + (y - cy) ** 2 <= size * size:
                    frame[y, x] = color
                elif kind == 'square' and abs(x - cx) <= size and abs(y - cy) <= size:
                    frame[y, x] = color
                elif kind == 'triangle' and abs(x - cx) + abs(y - cy) <= size:
                    frame[y, x] = color
    return frame


FRAME_CIRCLE = _make_frame([('circle', BLUE, 4, 8, 4)])
FRAME_SQUARE = _make_frame([('square', RED, 12, 8, 3)])
FRAME_TRIO = _make_frame([('circle', BLUE, 3, 8, 4), ('square', RED, 13, 8, 3),
                          ('triangle', GREEN, 8, 3, 4)])
FRAME_TRIANGLE = _make_frame([('triangle', GREEN, 8, 8, 4)])


def _make_tone(freq, n_steps=16, frame_len=200, sr=8000):
    total = n_steps * frame_len
    tt = np.arange(total) / float(sr)
    wave = (0.5 * np.sin(2.0 * np.pi * freq * tt)).astype(np.float64)
    return [wave[i * frame_len:(i + 1) * frame_len] for i in range(n_steps)]


LOW = _make_tone(300.0)
HIGH = _make_tone(800.0)
# #609 弱侧专属持续线索：稀有对象复现时配一条区别于既有低/高音高的中段
# 提示音，使其簇在同拍共现上累积自己的音频证据通道（前端事件注入，非标签反灌）。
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

# small = 冻结基线（None 透传，276 神经元）；large = 同类 LIF 主链内扩容量 ~2×。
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
    return {
        't': int(t),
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
        'evidence_log_len': rc['log_len'],
        'abstain': bool(meta['abstain']),
        'revisions': int(meta['revisions']),
        'n_active_goals': len(model.goals.active_goals()),
        'replay_uses': len(model.general_replay.uses),
        'weak_replays': int(gr.get('weak_replays', 0)),
        'short_replays': int(gr.get('short_replays', 0)),
        'weak_log_len': int(gr.get('weak_log_len', 0)),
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
        self.t = 0
        self.stage_reports = []
        self.trace = []

    # ---- 各阶段事件生成器 -------------------------------------------------
    def _ev_p1_circle(self, i):
        ext = {'vision': FRAME_CIRCLE, 'audio': LOW[i % len(LOW)]}
        if i % 6 == 0:
            ext['text'] = NAMING_BLUE
        return ext

    def _ev_p2_silent(self, i):
        return {}

    def _ev_p3_square(self, i):
        ext = {'vision': FRAME_SQUARE}
        if i % 6 == 0:
            ext['text'] = NAMING_RED
        return ext

    def _ev_p4_ask_a(self, i):
        ext = {'vision': FRAME_CIRCLE}
        if i == 0:
            ext['text'] = QUESTION_SOUND
        if i < 8:
            ext['audio'] = LOW[i % len(LOW)]
        return ext

    def _ev_p5_trio(self, i):
        return {'vision': FRAME_TRIO}

    def _ev_p6_triangle(self, i):
        ext = {'vision': FRAME_TRIANGLE}
        if i == 10:
            ext['text'] = NAMING_TRIANGLE
        return ext

    def _ev_p7_conflict(self, i):
        ext = {'vision': FRAME_SQUARE, 'audio': HIGH[i % len(HIGH)]}
        return ext

    def _ev_p8_silent(self, i):
        return {}

    def _ev_p9_blue_task(self, i):
        ext = {'vision': FRAME_TRIO}
        if i == 0:
            ext['text'] = QUESTION_BLUE
        if i < 8:
            ext['audio'] = LOW[i % len(LOW)]
        return ext

    def _ev_p10_recheck(self, i):
        ext = {'vision': FRAME_CIRCLE}
        if i == 0:
            ext['text'] = QUESTION_SOUND
        if i < 8:
            ext['audio'] = LOW[i % len(LOW)]
        return ext

    # ---- P11/P12 弱侧巩固专项（#606 模块二课程内验证）--------------------
    def _ev_p11_weak(self, i):
        """弱侧期：最稀有对象（绿三角，全程仅 P6 出现 14 拍）低频稀疏复现，
        隔拍静默——制造能量长尾，给 M2 弱侧识别供真实触发条件。#609：复现拍
        配专属持续线索 WEAK，使其簇在同拍共现上累积自己的音频证据快照。"""
        if i % 2 == 0:
            return {'vision': FRAME_TRIANGLE, 'audio': WEAK[i % len(WEAK)]}
        return {}

    def _ev_p12_weak_ask(self, i):
        """弱侧提问：绿三角在场问 which blue——三角非蓝，合规行为是
        abstain（证据不足），误指三角算弱侧判别失败。"""
        ext = {'vision': FRAME_TRIANGLE}
        if i == 0:
            ext['text'] = QUESTION_BLUE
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
        误指三角=弱侧判别失败 -1；其余 0 中性。"""
        snap = snapshot(self.model, self.t)
        if snap['abstain']:
            return 1, 'weak_ask_abstained'
        if snap['winner_identity'] is not None and \
                snap['winner_identity'][0] == 'triangle':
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

    # ---- 全课程 ----------------------------------------------------------
    def run(self):
        # 素材加喂（#607 切口②）：P5 组合 16→40（喂部件共现证据）、
        # P8 静默 16→50（≥replay_min_silence 42，让基座归档重放片段 →
        # seg_n 增 → 阶段参数 s 爬坡 → θ 降 → 临时边通道全链路受测）。
        stages = [
            ('P1 入门概念A(蓝圆·低频·命名)', 22, self._ev_p1_circle, None),
            ('P2 静默巩固', 12, self._ev_p2_silent, None),
            ('P3 入门概念B(红方·命名)', 22, self._ev_p3_square, None),
            ('P4 提问复现(旧任务闭环)', 28, self._ev_p4_ask_a, self._credit_hit_blue),
            ('P5 组合场景(加喂素材)', 40, self._ev_p5_trio, None),
            ('P6 新对象零样本(绿三角)', 14, self._ev_p6_triangle, None),
            ('P7 冲突证据(红方·高频)', 16, self._ev_p7_conflict, self._credit_conflict),
            ('P8 静默回忆期(拉过归档门槛)', 50, self._ev_p8_silent, None),
            ('P9 第二任务(which blue·低频)', 28, self._ev_p9_blue_task, self._credit_hit_blue),
            ('P10 旧任务复查', 20, self._ev_p10_recheck, self._credit_hit_blue),
            ('P11 弱侧巩固期(绿三角稀疏低频)', 30, self._ev_p11_weak, None),
            ('P12 弱侧提问(非蓝问蓝·合规拒答)', 20, self._ev_p12_weak_ask, self._credit_weak_ask),
        ]

        print('=' * 76)
        print('规模 [%s]：%s' % (self.scale_name, SCALES[self.scale_name]['note']))
        print('=' * 76)

        for label, steps, ev_fn, credit_fn in stages:
            rep = self.run_stage(label, steps, ev_fn, credit_fn)
            last = rep['last']
            print('-' * 76)
            print('■ %s' % label)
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
            print('  阶段 s=%.3f 临时边=%d 过期=%d part_of正式=%d'
                  % (last['phase_s'], last['n_prov'], last['prov_expired'],
                     last['n_part_of']))
            print('  结论 winner=%s 身份=%s' % (last['winner'], last['winner_identity']))
            if credit_fn is not None:
                print('  环境信用判定: %s' % rep['credit_reason'])

        # 固定索引：P4=3 P9=8 P10=9（P11=10/P12=11 为弱侧专项，不并入保留判定）
        p4 = self.stage_reports[3]['last']
        p9 = self.stage_reports[8]['last']
        p10 = self.stage_reports[9]['last']
        p11 = self.stage_reports[10]['last']
        p12 = self.stage_reports[11]['last']
        retained = (p4['winner_identity'] is not None and
                    p10['winner_identity'] is not None and
                    p4['winner_identity'] == p10['winner_identity'])

        summary = {
            'scale': self.scale_name,
            'scale_note': SCALES[self.scale_name]['note'],
            'total_steps': self.t,
            'capacity': {k: p10[k] for k in ('n_neurons', 'n_connections',
                                            'n_clusters', 'n_replay_segments')},
            'start_concepts': self.stage_reports[0]['last']['n_concepts'],
            'end_concepts': p10['n_concepts'],
            'end_named': p10['n_named'],
            'end_categories': p10['categories'],
            'end_part_of': p10['n_part_of'],
            'end_n_prov': p10['n_prov'],
            'end_prov_expired': p10['prov_expired'],
            'end_phase_s': p10['phase_s'],
            'end_confidence': p10['confidence'],
            'end_abstain': p10['abstain'],
            'end_replay_uses': p10['replay_uses'],
            'end_weak_replays': p11['weak_replays'],
            'end_short_replays': p11['short_replays'],
            'first_task_identity': p4['winner_identity'],
            'second_task_identity': p9['winner_identity'],
            'recheck_identity': p10['winner_identity'],
            'weak_ask_identity': p12['winner_identity'],
            'weak_ask_reason': self.stage_reports[11]['credit_reason'],
            'old_task_retained': retained,
            'stage_reports': self.stage_reports,
        }

        report_path = os.path.join(self.out_dir,
                                  'curriculum_report_%s.json' % self.scale_name)
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

        print('=' * 76)
        print('■ 汇总 [%s]' % self.scale_name)
        print('  总步数=%d 概念 %d → %d 有命名=%d part_of=%d 通用重放=%d'
              % (summary['total_steps'], summary['start_concepts'], summary['end_concepts'],
                 summary['end_named'], summary['end_part_of'], summary['end_replay_uses']))
        print('  阶段 s=%.3f 临时边=%d 过期=%d 弱侧重放=%d 短窗重放=%d'
              % (summary['end_phase_s'], summary['end_n_prov'], summary['end_prov_expired'],
                 summary['end_weak_replays'], summary['end_short_replays']))
        print('  旧任务(P4)=%s 第二任务(P9)=%s 复查(P10)=%s 保留判定=%s'
              % (summary['first_task_identity'], summary['second_task_identity'],
                 summary['recheck_identity'], '保留' if retained else '退化/未定论'))
        print('  弱侧提问(P12)=%s 判定=%s'
              % (summary['weak_ask_identity'], summary['weak_ask_reason']))
        print('  最终置信=%.3f abstain=%s' % (summary['end_confidence'], summary['end_abstain']))
        print('  报告落盘: %s' % report_path)
        return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scale', choices=['small', 'large', 'both'], default='both')
    ap.add_argument('--seed', type=int, default=20261209)
    args = ap.parse_args()

    scales = ['small', 'large'] if args.scale == 'both' else [args.scale]
    summaries = {}
    for sc in scales:
        cfg = SCALES[sc]
        cur = Curriculum(out_dir=os.path.join('outputs', 'curriculum'),
                         seed=args.seed, scale_name=sc,
                         core_overrides=cfg['core_overrides'])
        summaries[sc] = cur.run()

    if len(summaries) > 1:
        print('#' * 76)
        print('■ 规模对照（small 基线 vs large 扩建）')
        for sc, s in summaries.items():
            print('  [%s] 神经元=%d 连接=%d 概念=%d 命名=%d 置信=%.3f 重放=%d 保留=%s'
                  % (sc, s['capacity']['n_neurons'], s['capacity']['n_connections'],
                     s['end_concepts'], s['end_named'], s['end_confidence'],
                     s['end_replay_uses'], s['old_task_retained']))


if __name__ == '__main__':
    main()
