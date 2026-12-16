# -*- coding: utf-8 -*-
"""archive_add_650.py —— 归档 #650 持续学习/自主学习能力实测与自主命名模块落地。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)
ar['#650_CONTINUAL_AUTONOMOUS'] = {
    'round': 650,
    'focus': '持续学习+自主学习能力实测定边界；统计口径修复；自主命名回路落地',
    'changes': [
        'concept_relation.update 增(0)步：prune categories.members 里已被 _merge_siblings 删除的陈旧 cid，'
        '修正"归并后正常概念数被误读成概念分裂"的统计虚高（自主/持续学习评估口径前提）',
        '新增 autonomous_naming.py 自主命名回路并接入 model.step（contract.step 前，无外部 text 时生效）：'
        '检测当前视觉签名组合与已有概念互斥(新组合)→持续激活 delay=12 拍→每 interval=6 拍自主生成'
        '身份标签注入 text 模态，复用命名锚定通路，直到组合独立(进入 known_sigs)自动停止；默认 enabled=False',
    ],
    'capability_boundary_measured': [
        '自主·全新特征对象(蓝圆/红方/绿三角)：独立 ✓（新神经元簇自然分离，无需命名/信用）',
        '自主·已知特征新组合(红圆/蓝方/黄圆)：纯感知不独立 ✗（无新神经元，共现被已有簇吸收）',
        '扩规模无效：xlarge 690 神经元与 small 276 同样组合不独立 → 非容量问题，是组合绑定机制问题',
        '内生 credit(无命名)无效、独特音频无效 → 信用/音频独特性都不是组合独立的关键',
        '命名(无信用 credit=0)即使组合独立 ✓ → 语言命名是组合概念独立的充分身份锚点',
        '自主命名(延迟锚定)红圆独立+无污染；固化模块(autoname_enabled=True)红圆纯自主独立、绿三角保持',
    ],
    'validation': [
        'probe_634~649 系列实测：自主形成/保持/识别 PASS；组合概念命名锚定独立 PASS',
        '固化自主命名模块：红圆纯自主暴露独立(视觉身份 circle+color_2)，自主命名账本 log 记录完整',
        'autoname 默认 False 时现有课程 small/large retained=True、conf=0.675；离线 64/64；形状 M4 PASS',
    ],
    'verdict': '持续学习(有教师命名)与自主全新对象学习能力本通；自主组合概念学习经"自主命名"打通'
               '(语言锚定是组合概念独立的充分条件，符合认知规律)。',
    'residual_blockers': [
        '连续多个组合概念(红圆之后的蓝方/黄圆)自主命名仍难独立：命名/表征通路对连续组合的承载受限',
        '自主命名存在轻度名字标签污染(不影响视觉身份独立)：命名时机与多概念活跃窗重叠所致',
        '根因指向核心"组合绑定/模式分离"能力：已知特征新组合无独立神经元表征，需更深机制增强',
    ],
    'main_chain_change': '仅候选层新增 autonomous_naming 挂主链派生账本 + concept_relation 统计 prune；'
                         '深层 LIF/突触/三态/共现归并/本地闸门零改动；无反传/梯度/统计头/旁路主模型。',
    'next': '组合绑定与命名通路容量增强，攻连续多组合自主学习',
}
with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
