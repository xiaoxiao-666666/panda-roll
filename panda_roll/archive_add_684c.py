# -*- coding: utf-8 -*-
"""归档 #684c：多对象同场完整收口（当前周期证据闸 + 全回归通过）。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)

ar['#684c_MULTI_OBJECT_SELECTIVE_ACTIVATION_SOLVED'] = {
    'round': 684,
    'focus': '在 #684b（身份独立达成、选择性激活残留）上，用“当前形成周期新视觉证据闸”'
             '收口复现选择性激活，多对象同场全判据通过，且全量回归不破。',
    'changes': [
        'concept.py：新增 _current_period_vision_raw（当前形成周期内与该簇共现的视觉原始证据，'
        '时效加权）。_assign_concept 的 merge/bind 分支前加 cur_ok 闸——当前周期新证据 < raw_new_min '
        '的簇（仅靠历史残留存活）不得归属已有概念；新建分支不受闸（学习期新对象有真实输入）。',
        '根因：raw_new_min=0.1 偏松 + 签名归一化，使某偏向簇在复现单对象时微弱激活、'
        '归一化把历史残留放大成主导身份→误归属。当前周期证据闸精准挡住残留簇。',
    ],
    'validation': [
        '多对象同场 PASS（joint seed=1/3）：训练后身份独立 circle/1+square/2、零伪概念；'
        '复现单圆段末活跃仅 circle/1、单方仅 square/2（选择性激活达成）、joint 双激活。',
        'solo 单对象对照 PASS（无退化），且单对象分别学过后同场 joint 复现也能双激活（泛化）。',
        '全回归：离线 74/74 PASS；500/1000 拍静默 seed=1/3 双 PASS（总身份 12）；'
        '主课程三规模 retained=True、abstain 最终 False，置信 small 0.752 / large 0.755 / xlarge 0.797'
        '（对 #680 的 0.753/0.725/0.782 保持或略升）。',
    ],
    'negative_results': [
        '单纯概念层拆分（#684b）只能分开身份标签、分不开共享表征驱动的复现激活；'
        '单纯注意串行化（感知层防同拍共现）也不够——最终由“当前周期新证据闸”在归属层收口。'
        '三者是互补层次：注意串行化减少同拍绑死、概念拆分分开身份、证据闸挡住残留误归属。',
    ],
    'residual_blockers': [
        '多对象同场当前验证为 2 对象、不同色（前端同色相邻连通域会并）；>2 对象、同色相邻、'
        '对象持续移动/遮挡下的同场稳定性未测。',
        '开放域语义理解、长程难推理、听觉理解、概念成员高重叠仍是各自独立的后续卡点。',
    ],
    'main_chain_change': '改动仍在概念账本归属与输入注意门控层；LIF/共现生长/归并数值公式未改；'
                         '全部已验证能力（离线/长静默/持续学习三规模）回归通过。',
    'next': '智能剩余卡点（长程难推理、听觉、开放域语义、概念重叠）→ 工程实时性 → 规模。',
}
with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
