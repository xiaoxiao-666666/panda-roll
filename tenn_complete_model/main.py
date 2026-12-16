# -*- coding: utf-8 -*-
"""
main.py —— 完整 TENN 运行入口（视听说任务 + 扰动验收电池）

任务脚本（脚手架只注入输入 / 记录数据 / 启动模型，绝不修正或美化结果）：
    0-39   视听说学习期：蓝色圆(左) + 红色方(右) 视觉场景、低频音、命名语句
    40-54  短静默（编码沉淀）
    55-64  提问期：文本问题「which object matches the sound」+ 低频音复现
    65-134 推理期：工作记忆维持目标，推理柱 假设→验证→结论（必要时回忆）
    135-149 输出期：语言/语音/听觉/视觉四路执行器真实产出文件
    150    环境二元信用（按输出与任务真值比较，只走门控/资格迹）
    151-189 巩固期：内生注入关闭 → 真实静默 → 基座自主重放 + 巩固
    190-199 冲突证据期：音高换成高频 + 再次提问（绑定冲突 → 复核）
    200-239 复核推理 + 最终输出 + 最终信用

扰动验收（只读观测 + 真实病变写入，见反验证台条款）：
    1) 削弱 L2→L1 再入通路 → 检查概念/推理变化
    2) 关闭自主重放 → 检查巩固差异
    3) 覆写记忆读门 → 检查回忆与输出变化
    4) 修改已学习概念连接 → 检查推理证据变化
    5) 移除当前输入 → 检查工作记忆与推理由内部状态继续

✅ 保留（基座全部机制，台账见 tenn_core_v2/EXPERIMENT_BASIS.md）
"""

import os
import sys

import numpy as np

try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

from model import TENNModel

# ===================================================================== #
# 场景构造（脚手架：只产输入，不碰模型状态）
# ===================================================================== #
H, W = 16, 16
BLUE, RED = 1, 2


def make_circle_frame():
    """仅蓝色圆场景。"""
    frame = np.zeros((H, W), dtype=np.int32)
    cy, cx, r = 8, 4, 4
    for y in range(H):
        for x in range(W):
            if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                frame[y, x] = BLUE
    return frame


def make_square_frame():
    """仅红色方场景。"""
    frame = np.zeros((H, W), dtype=np.int32)
    for y in range(4, 11):
        for x in range(11, 18):
            if 0 <= y < H and 0 <= x < W:
                frame[y, x] = RED
    return frame


def make_scene_frame():
    """双对象场景：蓝圆（左）+ 红方（右）。"""
    frame = np.zeros((H, W), dtype=np.int32)
    cy, cx, r = 8, 4, 4
    for y in range(H):
        for x in range(W):
            if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                frame[y, x] = BLUE
    for y in range(4, 11):
        for x in range(11, 18):
            if 0 <= y < H and 0 <= x < W:
                frame[y, x] = RED
    return frame


def make_tone(freq, n_steps=18, frame_len=200, sr=8000):
    """音频流：每步 frame_len 采样的正弦音。"""
    total = n_steps * frame_len
    t = np.arange(total) / float(sr)
    wave = (0.5 * np.sin(2.0 * np.pi * freq * t)).astype(np.float64)
    return [wave[i * frame_len:(i + 1) * frame_len] for i in range(n_steps)]


LOW_TONE = make_tone(300.0)
HIGH_TONE = make_tone(800.0)
FRAME = make_scene_frame()
FRAME_CIRCLE = make_circle_frame()
FRAME_SQUARE = make_square_frame()
QUESTION = 'which object matches the sound'
NAMING_BLUE = 'this is the blue circle'
NAMING_RED = 'this is the red square'


def scenario(t, model):
    """任务时间线：分集呈现（判别性共现）+ 提问 + 冲突 + 复核。"""
    ext = {}
    if 0 <= t < 15:                      # 子集 1：仅蓝圆 + 低频音（对齐 L1 激活后）+ 命名
        ext['vision'] = FRAME_CIRCLE
        if 6 <= t < 14:
            ext['audio'] = LOW_TONE[(t - 6) % len(LOW_TONE)]
        if t in (3, 13):
            ext['text'] = NAMING_BLUE
    elif 15 <= t < 30:                   # 子集 2：仅红方 + 命名（无音）
        ext['vision'] = FRAME_SQUARE
        if t in (18, 27):
            ext['text'] = NAMING_RED
    elif 30 <= t < 39:                   # 双对象场景（无音无语，巩固视觉绑定）
        ext['vision'] = FRAME
    elif 55 <= t < 64:                   # 提问期：低频音复现 + 问题
        if t == 56:
            ext['text'] = QUESTION
        if t < 60:
            ext['audio'] = LOW_TONE[(t - 55) % len(LOW_TONE)]
    elif 190 <= t < 209:                 # 冲突证据期：红方 + 高频音 + 再提问（20 拍窗口）
        ext['vision'] = FRAME_SQUARE
        if t == 191:
            ext['text'] = QUESTION
        if t < 200:
            ext['audio'] = HIGH_TONE[(t - 190) % len(HIGH_TONE)]
    return ext


def ground_truth_concept(concept_mgr, phase):
    """任务真值：阶段 1 = 蓝圆，阶段 2 = 红方（脚手架只读判定）。"""
    for cid, oc in concept_mgr.concepts.items():
        attrs = oc.get('attrs', {})
        if phase == 1 and attrs.get('vision_shape') == 'circle' \
                and attrs.get('vision_color') == 'color_1':
            return cid
        if phase == 2 and attrs.get('vision_shape') == 'square' \
                and attrs.get('vision_color') == 'color_2':
            return cid
    return None


def credit_fn(t, model):
    """环境二元信用：与任务真值比较（观察式判定，非监督信号）。"""
    if t == 150 or t == 235:
        concl = model.last_conclusion
        if concl is None:
            return (t, -1)
        phase = 1 if t == 150 else 2
        gt = ground_truth_concept(model.concept, phase)
        ok = (gt is not None and concl.get('winner') == gt)
        return (t, 1 if ok else -1)
    return None


# ===================================================================== #
def print_report(title, model):
    """观测打印（只读：概念/工作记忆/推理/记忆调用/选路/输出/学习差异）。"""
    print('=' * 72)
    print('■ %s' % title)
    print('=' * 72)
    print('  [概念身份]')
    for cid, oc in model.concept.concepts.items():
        print('    cid=%d name=%s status=%s attrs=%s relations=%s'
              % (cid, oc.get('name'), oc['status'], oc.get('attrs'), oc.get('relations')))
    print('  [工作记忆]')
    for row in model.wm.summary():
        print('    槽%d: 内容=%s 目标=%s 迹=%.3f 优先级=%.3f'
              % (row['slot'], row['content'], row['goal'], row['trace'], row['priority']))
    print('  [推理步骤]')
    for ch in model.reasoning.history():
        print('    t=%d %s %s' % (ch['t'], ch['stage'], ch['detail']))
    print('  [调用的基座记忆] 集群 %d | 绑定 %d | 重放片段 %d | 巩固集 %d'
          % (len(model.core.clusters()), len(model.core.bindings()),
             len(model.core.replay_segments()), model.replay.episode_count))
    print('  [选路变化]')
    for pw in model.pathway.pathways:
        print('    %-12s prob=%.3f boosted=%s' % (pw.name, pw.prob, pw.boosted))
    print('  [输出结果] 语言=%s | 语音=%s | 听觉=%s | 视觉=%s'
          % (model.lang.history()[-1]['text'] if model.lang.history() else None,
             os.path.basename(model.speech.last_file or ''),
             os.path.basename(model.audio_out.last_file or ''),
             os.path.basename(model.vision_out.last_file or '')))
    print('  [学习前后差异] 概念连接 %d 条 | 工作记忆连接 %d 条 | 推理连接 %d 条 | '
          '输出连接 %d 条 | 核心突触 %d'
          % (len(model.plasticity.concept_links), len(model.plasticity.wm_links),
             len(model.plasticity.reasoning_links), len(model.plasticity.output_links),
             model.core.synapse_count()))
    print('  [最终结论] %s' % str(model.last_conclusion))


# ===================================================================== #
def run_main_task():
    """完整任务：视听说 → 概念/记忆 → 目标维持 → 多步推理 → 四路输出 → 信用巩固。"""
    model = TENNModel(out_dir=os.path.join('outputs', 'main'))
    model.run(240, lambda t: scenario(t, model), credit=credit_fn,
              internal_policy=lambda t: not (151 <= t < 190))
    print_report('完整任务运行（240 步）', model)
    return model


# ===================================================================== #
def perturbation_battery():
    """扰动验收电池：5 项病变，只读观测前后差异。"""
    print('#' * 72)
    print('# 扰动验收电池（反验证台条款：病变必须真实改变行为）')
    print('#' * 72)

    def short_run(lesion=None):
        m = TENNModel(out_dir=os.path.join('outputs', 'check'), seed=20261209)
        if lesion:
            lesion(m)
        m.run(200, lambda t: scenario(t, m))
        return m

    # (1) 切断记忆再入通路（L2→L1 ×0.3）
    base = short_run()
    m1 = short_run(lambda m: m.lesion_reentry(0.3))
    print('  检查1 再入病变：基线证据=%s | 病变证据=%s'
          % (str(base.last_conclusion)[:70], str(m1.last_conclusion)[:70]))

    # (2) 关闭自主重放 → 巩固差异
    m2 = short_run(lambda m: m.disable_autonomous_replay())
    print('  检查2 重放关闭：基线巩固集=%d | 关闭后巩固集=%d'
          % (base.replay.episode_count, m2.replay.episode_count))

    # (3) 覆写推理门 → 推理输入被闸断，结论缺失/推迟
    m3 = short_run(lambda m: m.set_gate_override('reason', 0.02))
    print('  检查3 推理门覆写：基线结论=%s | 覆写后结论=%s'
          % (str(base.last_conclusion)[:60], str(m3.last_conclusion)[:60]))

    # (4) 修改已学习连接 → 概念连接强度减半，推理证据变化
    m4 = short_run(lambda m: m.perturb_links('concept', 0.5))
    base_w = float(np.mean([r['w'] for r in base.plasticity.concept_links.values()] or [0]))
    m4_w = float(np.mean([r['w'] for r in m4.plasticity.concept_links.values()] or [0]))
    print('  检查4 连接病变：概念连接平均强度 基线=%.4f | 病变后=%.4f | 病变证据=%s'
          % (base_w, m4_w, str(m4.last_conclusion)[:60]))

    # (5) 移除当前输入 → 内部状态继续（工作记忆与推理不依赖持续输入）
    def remove_input(m):
        m.silence_after = 60
    m5 = short_run(remove_input)
    print('  检查5 输入移除：t=60 后无输入，t=149 时结论=%s | 阶段=%s | 工作记忆=%s'
          % (str(m5.last_conclusion)[:70], m5.reasoning.stage,
             [s['content'] for s in m5.wm.summary()]))


# ===================================================================== #
if __name__ == '__main__':
    print('#' * 72)
    print('# TENN 完整类脑通用模型（视听说闭环）')
    print('# 底座：tenn_core_v2 已验证脉冲记忆基座（冻结保留）')
    print('#' * 72)
    run_main_task()
    perturbation_battery()
