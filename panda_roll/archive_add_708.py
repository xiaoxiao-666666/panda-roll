# -*- coding: utf-8 -*-
"""#708 归档：开放域（未见形状/音高/词）+ 跨模态迁移（音↔形↔词）一次性落账。"""
import json
import os

P = r'..\tenn_mvp\runs\boundary_archive.json'

entry = {
    "round": 708,
    "focus": ("把\"跨模态迁移 + 开放域，要像人一样\"落成可验证能力：未见的形状 / 音高 / 词"
              "各自立独立概念且不污染旧概念；教会\"形状=音高=词\"后，只给任一模态能说出另两模态。"
              "标准是人学东西的方式——没见过的对象也能当场立概念，不是只在训练集里查表。"),
    "root_causes": [
        # —— 三道硬墙
        "VisionEncoder._classify_shape 把一切形状硬判成 5 类（circle/triangle/square/quad/blob）："
        "未见形状必被压成其中之一，概念层最多只能分出 5 个形状成员",
        "AudioEncoder._pitch_of 用 450/700Hz 两个分界把音高压成 low/mid/high 三档；"
        "concept.py 里 _PITCH_TAGS/_AUDIO_PITCH_TAGS/_audio_identity_pairs_near/_update 四处硬编码三档",
        "TextEncoder.anchor_dim 默认 20（TXT_N），词表 >20 就撞 L0 通道；"
        "concept_relation._concept_of_sig 与 concept.py 的 _dominant_labels/_sig_exclusive/_identity_owner/"
        "_blend_into/_update_attrs 共 10 处按 _SHAPE_TAGS 字符串集合判形状",
        # —— 几何桶第一版失败
        "_geo_key 第一版用 (min(corner,6), 闭合度3档, 曲率峰3档)：角点被 6 截断 + 档位太粗，"
        "star5/ring/cross/diamond 实测全部落进 g6p0k2，未见形状只立出 2 个概念",
        # —— 纯听觉概念立不住（真机制问题）
        "open_pitch 把每个音高桶映射到 1 个 AUD 通道（带宽 0），原三档是 6 个通道的群体编码；"
        "L0 神经元每拍最多发 1 个脉冲，1 个槽注入权重再大也只有 1 个突触前脉冲 → "
        "实测 24 拍簇数恒为 0、纯听觉概念 0 个（先试\"注入权重×4\"无效，证实瓶颈是突触前脉冲个数不是权重）",
        # —— 跨模态串扰（用户\"名字污染\"命题的实证）
        "概念簇成员高重叠（square 与 triangle 概念共享同一批 92 个簇），_blend_into 对音频/文本无条件混合："
        "square 概念吃进 triangle 的 p12 与词 'cedar'，形→音互查 3/4、词→音 3/4，"
        "且 _sig_exclusive 的纯听觉分支只在\"两边都无视觉身份\"时才比音高，纯听觉输入可被任意视觉概念吞并",
        # —— 探针自身错误
        "probe_708 的 pitch_tag 写 model.perception（外层 TENNGeneralModel 无该属性，只有 .model 有）；"
        "段 C 课程 color=(i%12)+1 与 shape=i%3 使 i 与 i+12 同色同形，30 个对象只有 12 个唯一身份 → "
        "C1 概念数 12 被判 FAIL（是课程设计撞身份，不是模型丢对象）",
    ],
    "changes": [
        "tenn_complete_model/perception.py：VisionEncoder 加 open_geo/geo_chan_n，新增 _poly_area（鞋带公式）、"
        "_geo_key(corner,convexity,circ)；_region_features 新增 convexity=area/hull_area 与 geo/geo_idx；"
        "标签改 g{角点0-12}v{凸度0-3}k{闭合度0-5}（凸度档 <.52/<.62/<.85/>=.85，闭合度档 "
        "<.25/.35/.45/.55/.65/>=.65）；模块级 LEGACY_GEO_KEY 保留旧 5 类映射",
        "tenn_complete_model/perception.py：AudioEncoder 加 open_pitch/pitch_oct_step=1/6/pitch_ref_hz=220/"
        "pitch_bin_lim=24；_pitch_of 开放时返回 p<bin>=clip(round(log2(f/220)/step),±24)；"
        "新增 _bin_of（同口径桶号）；音频事件在开放模式下带 pbin 字段（核心侧要靠它做稀疏码，"
        "因为 20 个通道装不下 49 个桶）",
        "tenn_complete_model/model.py：感知参数透传（open_geo/open_pitch/geo_chan_n/pitch_oct_step/"
        "pitch_ref_hz/pitch_bin_lim/txt_anchor_dim）；新增 self.open_pitch；"
        "_inject_audio_band 改为吃事件对象，开放模式走 _pitch_slots 稀疏分布式码",
        "tenn_complete_model/model.py 新增稀疏音高码（SDC）：5 个细槽（16 槽内 (3*(b%16)+{0,1,6,11,14})%16）"
        "+ 1 个组槽（16+(b//16)），每桶 6 槽同时发放、容量 16×4=64 ≥ 49 桶全唯一、"
        "驱动量与旧三档\"一带 6 槽\"持平。表层固定编码，无学习、事件驱动、不写核心硬连接",
        "tenn_complete_model/concept.py：新增 _LEGACY_GEO/_is_shape_tag/_geo_vec/_shape_same/_is_pitch_tag，"
        "把 _dominant_labels/_dominant_pitch/_sig_exclusive/_identity_owner/_blend_into/_sibling_match/"
        "_update_attrs 等 10 处三档/五类硬编码换成判定函数；_shape_same 用\"角点档容差 1 + 凸度/闭合度必须同档\""
        "（不能用加权距离阈值 0.2：star5(8,0,0) 与 cross(8,1,2) 距离仅 0.18 会被误并）",
        "tenn_complete_model/concept.py：_sig_exclusive 补单向判据——纯听觉簇（无视觉证据）撞已有视觉身份的概念时，"
        "若该概念已确立音高且不同 → 互斥（原来只在两边都无视觉身份时才比音高，导致只听到 900Hz 也能改写方形的音高）",
        "tenn_complete_model/concept.py：_blend_into 把\"主锚点保护\"从视觉身份扩到音高与词——"
        "已确立的 attrs['audio'] / attrs['text'] 只允许同值累加，异值不进签名也不进原始证据；"
        "这样共享簇带来的异身份证据不会再把音高/词顶翻",
        "panda_roll/concept_relation.py：_concept_of_sig 遍历 sig 里所有形状键走 _shape_key_dist，"
        "不再只遍历 legacy 5 类",
        "panda_roll/open_perception.py：_geo_of 输出 g{c}v{v}k{k}；_LEGACY_SHAPE 改字符串映射；"
        "_parse_shape_key/_shape_key_dist 按新桶重写",
        "新增 panda_roll/cross_modal.py：CrossModalRecall（只读概念账本 sig/attrs，"
        "打分即标签权重 argmax，不做归一化/距离/聚类）：attributes/recall_by/best/translate/"
        "cid_of_modality/binding_report/summary；挂在 model.py 的 self.xm",
        "新增 panda_roll/probe_708_open_world.py：shape_frame 渲染 10 种形状 + 五段验收 "
        "A(开放形状)/B(开放音高)/C(开放词表 30 词, txt_anchor_dim=64)/D(跨模态迁移)/E(旧课程不回退)",
    ],
    "validation": [
        "段 A 开放形状：3 个已知形状先各立 1 概念（cid0/1/2），再喂 5 个未见形状（star5/ring/cross/lshape/diamond）"
        "→ 新增 5 个概念、旧 3 个身份不变、按几何桶召回 5/5 → PASS（桶表实测 10 种形状全部唯一："
        "circle g8v3k5 / square g4v3k5 / triangle g3v3k2 / star5 g8v2k0 / ring g12v2k0 / cross g8v3k2 / "
        "lshape g5v3k2 / diamond g8v3k3 / hexagon g8v3k4 / hitarget g4v3k2）",
        "段 B 开放音高：3 个已知音高各立概念（p3/p6/p12），再喂 6 个未见音高 → 新增 6 个概念、"
        "命中桶 5/6、按桶召回 5/6、旧 3 档不被回并 → PASS。少的那 1 个是 520Hz 过零率估成 p8 而非 p7"
        "（±1/6 倍频程量化误差，非机制错误）",
        "段 C 开放词表：30 个不同 (色,形,词) 对象 → 概念 28 个（C1 判据 >=25）、按词召回颜色 28/30 → PASS",
        "段 D 跨模态迁移：4 个对象各教 26 拍（形状+颜色+音高+词）→ 4 概念 4 条多模态绑定；"
        "音→形 4/4、形→音 4/4、词→音 4/4 → PASS（修复前 4/4、3/4、3/4）",
        "段 E 旧课程（三开关全关）：3 个对象各立概念、形状仍是 circle/square/triangle 字符串 → PASS（未引入桶标签）",
        "回归：tests_offline 74/74 PASS；probe_705_four_caps 双 seed（A 同身份锚点/B 纯听觉音色/C 双音解声源/D 空间指代）PASS；"
        "probe_702_audio_dedup 双 seed（同档 1 概念、三档 3 概念、逐档复现选择性）PASS；"
        "probe_706_eng ONLY=A 后端等价 90 拍 diff_ticks=0 PASS",
        "五段全量重跑：A PASS / B PASS / C PASS / D PASS / E PASS，用时 29.5s（CPU，small 规模）",
    ],
    "negative_results": [
        "\"单槽 + 注入权重×4\"补驱动量的方案失败：24 拍簇数恒为 0。根因是 L0 神经元每拍最多发 1 个脉冲，"
        "权重只决定发不发，不决定发几个 → 驱动量必须靠\"同时发放的槽数\"给，不能靠权重给。"
        "这条证伪直接决定了必须做 6 槽稀疏码",
        "几何桶第一版 (min(corner,6), 闭合度3档, 曲率峰3档) 失败：star5/ring/cross/diamond 全落 g6p0k2，"
        "A1 只立出 2 个概念。加细角点上限到 12、凸度 4 档、闭合度 6 档后才唯一",
        "_shape_same 用加权距离阈值 0.2 会误并：star5(8,0,0) 与 cross(8,1,2) 距离仅 0.18。"
        "改用\"角点容差 1 + 凸度/闭合度同档\"这两条离散硬规则",
        "只靠 _sig_exclusive 修串扰不够：加完纯听觉单向互斥后形→音仍是 3/4，"
        "因为污染发生在学习期的 _blend_into（共享簇的 p12/cedar 被无条件混进 square 签名）。"
        "必须同时做音高/词的主锚点保护才修到 4/4",
    ],
    "residual_blockers": [
        "音高分辨率上限 1/6 倍频程（200 音分），且过零率估计抖动 ±1 桶（实测 520Hz 落 p8 而非 p7）。"
        "要再细必须换基频估计前端（自相关/YIN），不是加通道能解决的",
        "几何桶是手写档位（角点 13 档 × 凸度 4 档 × 闭合度 6 档 = 312 桶，实际只用到其中十几个）。"
        "同桶不同形（理论上存在）会被判同形；桶外形状（例如带内孔的复杂拓扑）无定义",
        "稀疏音高码是固定码（无学习）：容量 64 桶，超出 -24..+24 桶范围会截断到端点桶",
        "跨模态迁移是\"标签级绑定\"（同一概念的 sig 里同时有形状/音高/词），不是\"语义相似度泛化\"："
        "能答\"这个形状是什么声\"，不能答\"这种声像哪个没见过的形状\"（后者本就不该有唯一答案）",
        "段 C 的 28/30 有 2 个没立住概念（30 个对象里 2 个簇成员数没到 3 的门槛），未逐个归因",
        "本轮只在 small 规模（L0 88 / L1 96）跑通；放大到 L1 上千后，几何桶/音高桶是否还需要重新标定未测",
    ],
    "main_chain_change": "none",
    "next": ("① 换自相关基频估计，把音高抖动从 ±1 桶压到 ±0 桶；② 几何桶改成\"凸包顶点序列 + 内孔数\""
             "让拓扑形状也有定义；③ 用 #707 的 SoA 后端在 10k 神经元上复跑段 A/B/C，看桶数是否要随规模重标定；"
             "④ 把 cross_modal 接到输出层，做\"说出句\"而不是只返回标签元组"),
}

d = json.load(open(P, encoding='utf-8'))
d['#708_OPEN_WORLD_XMODAL'] = entry
json.dump(d, open(P, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('keys', len(d))
