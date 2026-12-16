# -*- coding: utf-8 -*-
"""归档 #688：听觉理解——纯听觉概念形成 + 音频身份门控复现选择性。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)

ar['#688_AUDIO_CONCEPT_FORMATION_AND_SELECTIVITY'] = {
    'round': 688,
    'focus': '听觉理解两处卡点修复：(1) 纯听觉（无视觉）输入无法形成任何概念（实测概念数=0）；'
             '(2) 听觉复现串扰（复现某音档把别音档概念一起带活跃）。',
    'diagnosis': [
        'probe_694：纯听觉分三段喂 LOW/HIGH/WEAK，训练后概念数=0、复现活跃=0——非视觉模态'
        '无法独立形成概念。根因：form_concepts 证据量闸 sum(raw["vision"]) < raw_new_min 一律'
        'continue，纯听觉簇视觉 raw 恒为 0 → 永远被跳过。',
        '概念主锚点是视觉，听觉只能作视觉概念附属特征；纯听觉场景（无视觉概念）需要独立的'
        '听觉概念形成通道。',
    ],
    'changes': [
        'concept.py::form_concepts 证据量闸分流：视觉证据充足→过闸（原行为）；视觉弱但非零→'
        '维持原闸挡弱视觉碎片（原行为）；完全无视觉证据的纯非视觉簇→新增“凭自身模态（audio/'
        'text）原始证据过闸”通道。视觉课程行为零变化，纯听觉/纯文本可独立形成概念。',
        'concept.py::_classify_all 活跃身份门控扩展到音频：当前拍无视觉身份标签（纯听觉场景）'
        '时，按音频身份门控——当前拍音档与概念 attrs["audio"] 不匹配的共享听觉概念活跃清零，'
        '匹配的保持。视觉场景仍走视觉身份门控，不受影响。',
    ],
    'validation': [
        '纯听觉概念形成：0 → seed1=8 个、seed3=13 个听觉概念，带音频签名（high/mid/low/rhythm）'
        '与 attrs["audio"] 身份。',
        '听觉复现选择性：音频身份门控后复现 low 活跃概念主导标签全为 low、high 全为 high'
        '（修复前 low 会带出一堆 high），串扰消除、“共享后按音高分开”达成。',
        '全回归：离线 74/74 PASS；多对象 joint 双 seed PASS；主课程三规模 retained=True、置信 1.000。',
    ],
    'negative_results': [
        '证据量闸第一思路“取各模态 max”可能让音视共现簇的 audio 证据改变视觉课程行为；'
        '改为“仅完全无视觉证据的纯非视觉簇走新通道”，视觉课程零变化。',
    ],
    'residual_blockers': [
        '听觉概念分裂：同一音档裂成多个近同概念（seed3 有 7 个 high、4 个 low），复现时同身份'
        '多概念齐活跃——需听觉概念的同源归并（_merge_siblings 当前偏视觉签名匹配，待扩展）。',
        'weak 弱音档表征弱：seed1 复现 weak 活跃 0、seed3 复现 weak 落到 mid——弱音证据不足/'
        '与 mid 混淆，需弱侧巩固。',
        '听觉仍为 3 档音高 + onset/rhythm，多音同时、连续音高、音色未支持；开放域语义未实质推进。',
    ],
    'main_chain_change': '改动在概念形成的证据量闸与活跃读出的身份门控，LIF/共现生长/归并数值未改；'
                         '离线/多对象/主课程全回归通过。',
    'next': '听觉概念同源归并（消分裂）+ 弱音档巩固；长程链式推理控制器；开放域语义组合泛化/指代。',
}
with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
