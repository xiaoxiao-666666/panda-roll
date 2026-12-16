# -*- coding: utf-8 -*-
"""archive_add_663.py —— 归档 #663 共享形状对象按颜色/音高判别分开（同源归并+视觉区分证据+音高跳变）。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)
ar['#663_SHARED_SHAPE_DISCRIMINATION'] = {
    'round': 663,
    'focus': '共享"圆"的对象按颜色/音高判别分开（用户：指引到同一标签后能否分开）；'
             '同源前置归并 + 判别接视觉区分证据 + 音高跳变检测',
    'root_cause_chain': [
        '现象：共享"圆"的蓝圆/红圆，红圆图+高音被错答成蓝圆（分不开）；用课程验证的声音判别通路确认非测试口径问题',
        '根因1·同源碎片：命名使各次暴露后继通路重叠变低，form_concepts 反复新建，_merge_siblings 事后归并赶不上 → 红圆裂 11 个同源碎片互相竞争稀释判别',
        '根因2·判别只看声音：_drive_reasoning 候选排序与 ev_a/ev_b 只用 evidence_for(audio)，音频证据都 0 时退化按活性/记忆排，先学蓝圆占优',
        '根因3·连续音高无事件：AudioEncoder onset 只在静默→发声跳变触发、rhythm 限 onset 后 12 拍，连续教学(蓝圆低音→红圆高音无静默间隔)使后一个音高 onset 不触发、rhythm 超窗 → 高音无音频事件，红圆 raw.audio=0、queried_audio_tags 残留 low',
    ],
    'changes': [
        'concept.py form_concepts 新增同源前置归并：新簇与已有概念"视觉身份(形状+颜色)同源"时更新该锚点而非新建；同圆同色归一、同圆异色分化，源头避免同源碎片',
        'tenn_complete_model/model.py _drive_reasoning 判别证据 = 音频共现 + 当前视觉区分共现(颜色等)：_score(c)=ev_audio+vw*ev_vision(queried_vision_tags)，候选排序与 ev_a/ev_b 同用；共享形状的对象按颜色分开',
        'candidate/model.py 新增 _current_vision_tags：contract.step 前用 VisionEncoder 读当前帧各区域颜色标签存 model.queried_vision_tags（必须在 contract.step 前，否则 _drive_reasoning 读到上一拍旧值）',
        'candidate/reasoning_core.py _confidence 同步加视觉区分证据（外围置信读数，保持一致）',
        'tenn_complete_model/perception.py AudioEncoder 新增发声中音高跳变检测：peak>=onset_thresh 时估频，pitch!=current_pitch 即触发新 onset（无需静默间隔），后一个音高被正确编码/累积证据/更新 queried',
    ],
    'validation': [
        '共享圆分开：蓝圆图+低音→(circle,color_1)蓝圆 ✓；红圆图+高音→(circle,color_2)红圆 ✓（修复前错答蓝圆）',
        '同源前置归并：红圆由 11 个同源碎片归并为单锚点 (circle,color_2)',
        '课程回归 small/large retained=True、abstain=False、S10 弱侧正确拒答；conf 0.661→0.833（音高跳变修复让课程连续教学各音高证据正确累积，置信提升）',
        '离线 64/64 PASS；形状 M4 PASS',
    ],
    'verdict': '共享特征/共享权重/共享类别标签是正常能力（用户理念成立），关键在"共享后按条件分开"；'
               '经同源前置归并(表征归一)+判别接视觉区分证据(按颜色分开)+音高跳变检测(连续音高正确编码)，'
               '共享"圆"的蓝圆/红圆已能按颜色/音高稳定分开，且课程判别置信提升。',
    'residual_blockers': [
        '推理柱从静默恢复到结论约 22 拍延迟仍在（红圆 t=141 才 concluded）',
        '判别现依赖"当前视觉颜色+音频"证据，多对象同场时区分度与候选分流需进一步实测',
        '连续多组合自主学习（红圆之后蓝方/黄圆）仍是独立卡点，不因本轮判别修复而自动打通',
    ],
    'main_chain_change': 'concept.py 同源前置归并(概念账本归属，脉冲共现派生)；model.py 判别证据组合(共现证据读取)；'
                         'perception.py 前端音高跳变编码；均不写突触权重、不改 LIF/STDP/三态/量子释放/本地闸门终裁；'
                         '无反传/梯度/统计判别头/旁路主模型。',
    'next': '多对象同场判别分流实测 + 连续多组合自主学习',
}
with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
