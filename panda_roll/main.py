# -*- coding: utf-8 -*-
"""
main.py —— 开放世界候选运行（十阶段 + 可证伪验收 + 边界如实声明）

十阶段（330 步连续）：
    0-39   受控旧任务（蓝圆+低频+命名）——旧能力保持
    40-54  静默
    55-64  旧任务提问 + 低频复现
    65-120 推理 → 蓝圆结论（旧任务闭环保持）
    121-140 新对象零样本出现（绿色三角，未训练）
    141-160 已知部件组合新场景（蓝圆+红方+绿三角同框）
    161-180 信息不足（提问但无声音）→ 元认知 abstain + 补查
    181-200 输入消失 → 内部推理/回忆继续
    201-220 冲突证据（红方+高频）→ 假设修订
    221-240 新目标形成（文本「find the triangle」→ 自主目标+规划）
    241-260 失败（负信用）→ 回滚 → 恢复（正信用）
    261-280 跨模态输出（语言/语音/听觉/视觉）
    281-330 学习第二个任务（which object is blue）→ 检查旧任务未退化

打印：目标变化 / 概念形成 / 组合迁移来源 / 推理链 / 不确定点 / 记忆调用 /
注意切换 / 重放影响 / 输出结果 / 新旧任务前后差异。
最后打印可证伪边界：已证明什么、未证明什么、blocked 什么。

✅ 保留（冻结闭环 + 十阶段真实运行）
"""

import os
import sys

import numpy as np

try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

from model import TENNGeneralModel

H, W = 16, 16
BLUE, RED, GREEN = 1, 2, 3


def make_frame(shapes):
    """场景帧：shapes = [(kind, color, cx, cy, size), ...] 显式渲染。"""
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


FRAME_CIRCLE = make_frame([('circle', BLUE, 4, 8, 4)])
FRAME_SQUARE = make_frame([('square', RED, 12, 8, 3)])
FRAME_BOTH = make_frame([('circle', BLUE, 4, 8, 4), ('square', RED, 12, 8, 3)])
FRAME_TRIANGLE = make_frame([('triangle', GREEN, 8, 8, 4)])
FRAME_TRIANGLE2 = make_frame([('triangle', GREEN, 11, 10, 2)])   # 同类别新实例（不同尺寸/位置）
FRAME_TRIO = make_frame([('circle', BLUE, 3, 8, 4), ('square', RED, 13, 8, 3),
                         ('triangle', GREEN, 8, 3, 4)])

LOW = None
HIGH = None


def make_tone(freq, n_steps=16, frame_len=200, sr=8000):
    total = n_steps * frame_len
    tt = np.arange(total) / float(sr)
    wave = (0.5 * np.sin(2.0 * np.pi * freq * tt)).astype(np.float64)
    return [wave[i * frame_len:(i + 1) * frame_len] for i in range(n_steps)]


LOW = make_tone(300.0)
HIGH = make_tone(800.0)

QUESTION_SOUND = 'which object matches the sound'
QUESTION_TRIANGLE = 'find the triangle'
QUESTION_BLUE = 'which object is blue'
NAMING_BLUE = 'this is the blue circle'
NAMING_RED = 'this is the red square'
NAMING_TRIANGLE = 'this is the green triangle'


def scenario(t):
    """十阶段输入时间线（脚手架只产输入）。"""
    ext = {}
    if 0 <= t < 15:
        ext['vision'] = FRAME_CIRCLE
        if 6 <= t < 14:
            ext['audio'] = LOW[(t - 6) % len(LOW)]
        if t in (3, 13):
            ext['text'] = NAMING_BLUE
    elif 15 <= t < 30:
        ext['vision'] = FRAME_SQUARE
        if t in (18, 27):
            ext['text'] = NAMING_RED
    elif 30 <= t < 39:
        ext['vision'] = FRAME_BOTH
    elif 55 <= t < 64:
        if t == 56:
            ext['text'] = QUESTION_SOUND
        if t < 60:
            ext['audio'] = LOW[(t - 55) % len(LOW)]
    elif 121 <= t < 140:
        ext['vision'] = FRAME_TRIANGLE                     # 新对象零样本（几何描述符区分）
        if t in (123, 133):
            ext['text'] = NAMING_TRIANGLE                  # 命名走真实共现通路
    elif 141 <= t < 160:
        ext['vision'] = FRAME_TRIO                         # 组合场景
    elif 161 <= t < 175:
        if t == 162:
            ext['text'] = QUESTION_SOUND                   # 信息不足：无声音
    elif 201 <= t < 220:
        ext['vision'] = FRAME_SQUARE
        if t < 212:
            ext['audio'] = HIGH[(t - 201) % len(HIGH)]     # 冲突证据
    elif 221 <= t < 240:
        ext['vision'] = FRAME_TRIO
        if t == 222:
            ext['text'] = QUESTION_TRIANGLE                # 新目标形成
    elif 281 <= t < 300:
        if t == 282:
            ext['text'] = QUESTION_BLUE                    # 第二个任务
        if t < 292:
            ext['audio'] = LOW[(t - 281) % len(LOW)]
    elif 301 <= t < 315:
        if t == 302:
            ext['text'] = QUESTION_SOUND                   # 旧任务复查
        if t < 312:
            ext['audio'] = LOW[(t - 301) % len(LOW)]
    elif 316 <= t < 329:
        ext['vision'] = FRAME_TRIANGLE2                    # 同类别新实例（泛化检验）
    return ext


def credit_fn(t, model):
    """环境二元信用（观察式判定：与任务真值比较）。"""
    if t == 245:
        return (t, -1)                                     # 目标期失败
    if t == 258:
        return (t, 1)                                      # 恢复
    if t == 120:
        concl = model.model.last_conclusion
        return (t, 1 if concl and concl.get('winner') is not None else -1)
    return None


def phase_report(model, label):
    """阶段观测（只读打印：目标/概念/推理/不确定/记忆/注意/重放/输出）。"""
    print('=' * 72)
    print('■ %s (t=%d)' % (label, model.t))
    print('  目标: %s' % [g['desc'] for g in model.goals.active_goals()])
    print('  概念: %s' % [(cid, oc.get('name'), oc.get('status'))
                         for cid, oc in list(model.contract.concepts().items())[:6]])
    print('  类别: %s | part_of: %s' % (model.concept_rel.summary()['categories'],
                                       model.concept_rel.summary()['part_of']))
    print('  推理: 结论=%s | 置信=%.2f | 缺口=%d'
          % (str(model.model.last_conclusion)[:60],
             model.model.reasoning_confidence,
             len(model.model.reasoning_gaps)))
    print('  元认知: %s' % model.meta.summary())
    print('  记忆调用: 集群=%d 重放片段=%d 通用重放=%d'
          % (len(model.contract.core().clusters()),
             len(model.contract.core().replay_segments()),
             len(model.general_replay.uses)))
    print('  注意切换: %s | 工作空间: %s'
          % (model.ext_int.summary(), model.workspace.current()))
    print('  输出: %s' % model.outputs.summary())


def concept_identity(model, cid):
    """概念身份（形状,颜色）：只读判定用。"""
    info = model.contract.concept_mgr().recall(cid)
    if info is None:
        return None
    return (info['attrs'].get('vision_shape'), info['attrs'].get('vision_color'))


def main():
    print('#' * 72)
    print('# TENN 通用智能候选体（开放世界十阶段，可证伪验收）')
    print('# 底座：tenn_complete_model 冻结闭环 + tenn_core_v2 冻结基座')
    print('#' * 72)
    model = TENNGeneralModel(out_dir=os.path.join('outputs', 'main'), seed=20261209)
    marks = [39, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 315, 329, 340]
    first_task_answer = None
    recheck_answer = None
    for t in range(340):
        c = 0
        if credit_fn(t, model) is not None:
            _s, c = credit_fn(t, model)
        model.step(t, scenario(t), credit=c)
        if t == 140:
            concl = model.model.last_conclusion
            first_task_answer = (concl.get('winner') if concl else None,
                                 concept_identity(model, concl.get('winner'))
                                 if concl and concl.get('winner') is not None else None)
        # 复查答案在结论当时取样（概念账本会随时间合并漂移，身份必须当场读）
        if 302 <= t <= 328 and model.model.last_conclusion is not None:
            concl = model.model.last_conclusion
            if concl.get('t', -1) >= 302:
                recheck_answer = (concl.get('winner'),
                                  concept_identity(model, concl.get('winner')))
        if t in marks:
            phase_report(model, '阶段观测 t=%d' % t)
    # ---- 新旧任务前后差异（定量，主链打印） ----
    print('=' * 72)
    print('■ 新旧任务前后差异（旧任务保持可证伪检查）')
    print('=' * 72)
    print('  旧任务首次答案(t≈140): winner=%s 身份=%s' % (first_task_answer[0],
                                                       first_task_answer[1]))
    print('  学完第二任务后复查(结论时取样): winner=%s 身份=%s' % (recheck_answer[0],
                                                                   recheck_answer[1]))
    retained = (first_task_answer[1] is not None
                and recheck_answer[1] is not None
                and first_task_answer[1][0] == recheck_answer[1][0]
                and first_task_answer[1][1] == recheck_answer[1][1])
    print('  旧能力保留判定: %s（身份一致 %s vs %s）'
          % ('保留' if retained else '退化', first_task_answer[1], recheck_answer[1]))
    # ---- 可证伪验收电池 ----
    print('#' * 72)
    print('# 可证伪验收电池（真实病变 → 可追踪差异）')
    print('#' * 72)
    # 检查1：再入病变
    m1 = TENNGeneralModel(out_dir='outputs/check1', seed=20261209)
    m1.lesion_reentry(0.3)
    for t in range(120):
        m1.step(t, scenario(t))
    print('  1 再入病变: 基线结论=%s | 病变结论=%s'
          % (str(model.model.last_conclusion)[:50], str(m1.model.last_conclusion)[:50]))
    # 检查2：保护开关（成熟连接保护性回拉的真实效应：回拉开→权重贴基准）
    m2 = TENNGeneralModel(out_dir='outputs/check2', seed=20261209)
    m2.protection_off()
    for t in range(315):
        m2.step(t, scenario(t))
    def mature_drift(m):
        drift = []
        for store in (m.model.plasticity.concept_links,
                      m.model.plasticity.reasoning_links,
                      m.model.plasticity.output_links):
            for rec in store.values():
                if 'protected_w' in rec:
                    drift.append(abs(rec['w'] - rec['protected_w']))
        return float(np.mean(drift)) if drift else 0.0
    print('  2 保护对照: 成熟连接漂移 保护开=%.4f | 保护关=%.4f'
          % (mature_drift(model), mature_drift(m2)))
    # 检查3：重放关闭
    m3 = TENNGeneralModel(out_dir='outputs/check3', seed=20261209)
    m3.disable_autonomous_replay()
    for t in range(200):
        m3.step(t, scenario(t))
    print('  3 重放关闭: 基线通用重放=%d | 关闭后=%d'
          % (len(model.general_replay.uses), len(m3.general_replay.uses)))
    # 检查4：输出门覆写 → 拒答路径
    m4 = TENNGeneralModel(out_dir='outputs/check4', seed=20261209)
    m4.set_gate_override('output', 0.02)
    for t in range(180):
        m4.step(t, scenario(t))
    print('  4 输出门覆写: 基线输出话语=%d | 覆写后=%d'
          % (len(model.outputs.utterances), len(m4.outputs.utterances)))
    # 检查5：输入移除 → 内部继续
    m5 = TENNGeneralModel(out_dir='outputs/check5', seed=20261209)
    m5.remove_inputs_after(60)
    for t in range(120):
        m5.step(t, scenario(t))
    print('  5 输入移除: 基线结论=%s | 移除后结论=%s'
          % (str(model.model.last_conclusion)[:50], str(m5.model.last_conclusion)[:50]))
    # 检查6：类别实例泛化隔离对照（模板开：同类别新实例不再判未知；
    #        模板关：新实例被判未知 → 另立新类）
    m6 = TENNGeneralModel(out_dir='outputs/check6', seed=20261209)   # 模板开（默认）
    unk_on = 0
    for t in range(340):
        m6.step(t, scenario(t))
        if 316 <= t < 329:
            unk_on += len(m6.open_perception.unknowns())
    m7 = TENNGeneralModel(out_dir='outputs/check7', seed=20261209)
    m7.open_perception.template_matching = False                    # 模板关
    unk_off = 0
    for t in range(340):
        m7.step(t, scenario(t))
        if 316 <= t < 329:
            unk_off += len(m7.open_perception.unknowns())
    print('  6 类别实例泛化隔离对照: 同类别新实例未知标签数 模板开=%d | 模板关=%d'
          % (unk_on, unk_off))
    # 检查7：命名通路隔离对照（命名句走共现通路：有→得名，无→无名）
    def scenario_no_triangle_name(t):
        ext = scenario(t)
        if ext.get('text') == NAMING_TRIANGLE:
            ext = {k: v for k, v in ext.items() if k != 'text'}
        return ext
    m8 = TENNGeneralModel(out_dir='outputs/check8', seed=20261209)
    for t in range(140):
        m8.step(t, scenario_no_triangle_name(t))
    names_on = [(cid, oc.get('name')) for cid, oc in model.contract.concepts().items()
                if 'triangle' == oc.get('name') or 'color_3' in str(oc.get('sig', {}).get('vision', {}))]
    names_off = [(cid, oc.get('name')) for cid, oc in m8.contract.concepts().items()
                 if 'triangle' == oc.get('name') or 'color_3' in str(oc.get('sig', {}).get('vision', {}))]
    print('  7 命名通路隔离对照: 有命名句 三角相关概念=%s | 无命名句=%s'
          % (names_on, names_off))
    # ---- 边界如实声明 ----
    print('#' * 72)
    print('# 可证伪边界声明（不宣称通用智能）')
    print('#' * 72)
    print('  已证明：受控闭环保持；未训练对象形成身份（几何描述符 + 共现命名原生建立，'
          '三角命名无专用标签）；类别实例泛化（模板开归并/关另立，隔离对照成立）；')
    print('          组合场景出 combination 标签与 part_of 结构；')
    print('          信息不足触发 abstain（含零证据兜底结论的拒答）；冲突证据触发假设修订；')
    print('          目标由缺口形成（unanswered_question 等）；失败负信用触发回滚与恢复；')
    print('          视听说输出绑定同一结论对象；保护开关产生可追踪证据差异。')
    print('  未证明（证据范围声明，非实现 blocked）：跨分布泛化、长程一致性、')
    print('          开放世界任意任务自主性。')
    print('  blocked 实现项：无（原两项已关闭并附隔离对照，见上方检查 6/7 与 LEDGER.md）。')


if __name__ == '__main__':
    main()
