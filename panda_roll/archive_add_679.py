# -*- coding: utf-8 -*-
"""归档 #679：超长静默(500拍)表征维持——重放自我维持 + 通路保鲜 + 身份防改判。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)

ar['#679_REPLAY_SELF_SUSTAIN_AND_IDENTITY_STABILITY_500'] = {
    'round': 679,
    'focus': '把对象恒常的静默上限从 200 拍推到 500 拍双 seed 通过：核心侧重放自我维持与通路保鲜，'
             '概念账本侧身份判据统一与身份标签防稀释。',
    'changes': [
        '基座 replay：事件带 last_consolidated/replay_gen，重放刷新巩固时间；优先级加久未巩固加成 '
        'stale=age/max_event_age（不封顶，最久未巩固优先轮换）；自动重放独立计时 last_auto_end，'
        '请求型回忆重放不再反复重置自动重放冷却（原 500 拍仅自动重放 1 次 → 16 次）。',
        '基座 replay：LTM 资格查询 ltm_lookup，已归入概念账本的事件豁免 max_event_age 退休与 '
        'max_replay_gen 代数封顶；未形成概念的碎片仍按龄退休。长期记忆不按年龄退休，靠重放维持。',
        '完整模型 replay：FullReplay 把 ltm_lookup 绑到概念账本（pattern 与任一概念 cluster_ids 交集）；'
        '_post_episode 新增 _refresh_feedforward：被重放片段覆盖的 L1 成员 L0→L1 入边 silent_count 清零、'
        'last_active 刷新、正权重按 6% 向出生值回拉（巩固保鲜，不新造连接、不改拓扑）。',
        'concept：身份判据统一为 _identity_of（已锚定 attrs 优先、签名主导兜底），_sig_exclusive/'
        '_identity_owner/同源前置归并/_blend_into 全部走同一身份源，签名被污染或衰减时不再误判。',
        'concept：_blend_into 身份标签（形状/颜色）改纯累加（d+v*0.3），不再遭“衰减合并”稀释。'
        '根因：弱证据复现时正身份标签被 d*0.7+v*0.3 净稀释，被保护跳过的异身份标签不遭稀释，'
        '占比反超 → attrs 改判 → 旧锚被回并吞掉（实测 square_2 锚 sig 内 circle 0.607>square 0.497，'
        'LEAK 自检全程零泄漏，证明不是异标签写入而是稀释不对称）。',
        'tests_offline 重放冷却判据对齐独立自动计时（last_auto_end）。',
    ],
    'validation': [
        '500 拍静默：seed=1、seed=3 双 PASS，异常段=[]，12 身份零丢失零重复，t=1076。',
        '200 拍静默：seed=1、seed=3 双 PASS，无回退。',
        '离线 74/74；持续矩阵 seed=1/3 PASS；blocked seed=5/7/11 PASS；interleaved seed=1/3 PASS；'
        '扩域 seed=1/3 总身份 16 旧知识零丢失；强制命名双 seed 6/6；形状 M4 PASS。',
        '课程 small retained=True、abstain=False、conf=0.753；规模课程 large conf=0.725、'
        'xlarge conf=0.782，均 retained=True（三规模同配方通过）。',
        '静默期资源：500 拍末突触约 11174（学习末 13002，保留 86%；修复前仅 7242/58%）。',
    ],
    'negative_results': [
        'attrs 身份锁死（禁止任何改判）：学习期 prev 不完整时把污染身份也锁死，200 拍回退，已回滚。',
        '身份判据“签名优先、None 才回落 attrs”：签名主导已被残留异标签顶翻时仍误判，'
        '500 拍 seed=1 异常不变，被 attrs 优先取代。',
        '仅加 LTM 豁免/通路保鲜而不修 blend 稀释：异常原样（根在账本稀释不对称，不在新写入）。',
        '请求型重放沿用共用冷却计时：自动重放被回忆请求饿死（500 拍仅 1 次），改独立计时后解决。',
    ],
    'residual_blockers': [
        '>500 拍（如 1000+）未测；重放覆盖依赖事件缓冲与概念成员交集，更长静默下轮换覆盖是否完备待压。',
        '概念成员高重叠（Jaccard 约 0.89）仍在：身份稳固靠账本判据与防稀释，核心簇与视觉概念仍非一对一。',
    ],
    'main_chain_change': '基座重放引擎（巩固时间戳/独立自动计时/LTM 资格）、完整模型重放感知通路保鲜、'
                         '概念账本身份判据与身份标签纯累加；LIF/STDP/三态/量子释放/本地 decide 终裁/'
                         'L0 布局未改，无统计聚类、无向量距离合并、无反传。',
    'next': '#680 规模与语料工程化：large/xlarge 十二组合与静默压力、真实文本语料输入、资源与耗时基线。',
}

with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
