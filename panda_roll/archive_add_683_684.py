# -*- coding: utf-8 -*-
"""归档 #683 超长静默突破 + #684 多对象同场根因确诊。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)

ar['#683_ULTRA_LONG_SILENCE_1000_2000'] = {
    'round': 683,
    'focus': '把 #679 的 500 拍静默边界往外推，实测 1000/2000 拍无输入静默后旧知识保持与再认。',
    'changes': ['复用 probe_684_long_silence.py，SIL=1000 / 2000，SCALE=small，seed=1/3。无新增机制。'],
    'validation': [
        '1000 拍静默 seed=1/3 双 PASS：异常段=[]、总身份 12、t=1576。',
        '2000 拍静默 seed=1/3 双 PASS：异常段=[]、总身份 12、t=2576。',
        '结论：#679 的“自动重放独立计时 + 久未巩固优先轮换 + LTM 资格豁免 + 感知通路保鲜”'
        '在 2000 拍尺度仍稳，长静默保持边界由 500 拍扩到 2000 拍。',
    ],
    'negative_results': [],
    'residual_blockers': [
        '静默时长未继续上探（>2000 拍）；静默期无新学习，纯保持。',
        '多对象同场、并发、开放域语义仍不在本轮范围。',
    ],
    'main_chain_change': '无机制改动，仅扩展实测边界。',
    'next': '多对象同场身份独立（#684 根因已确诊）；工程化实时性；规模。',
}

ar['#684_MULTI_OBJECT_COOC_MERGE_DIAGNOSIS'] = {
    'round': 684,
    'focus': '多对象同场：测核心能否在同拍多对象下形成并区分多个独立身份。结果 FAIL，根因确诊到机制点。',
    'changes': [
        '新增 probe_685_multi_object.py：joint（圆蓝+方红同帧）vs solo 对照，'
        '判据=两身份齐 + 单对象复现区分 + 同场双激活。',
        '新增 probe_686_multi_diag.py：同场训练后 dump 全部概念 attrs 与复现归属。',
    ],
    'validation': [
        'joint seed=1/3 均 FAIL：同场训练后只有 1 个概念（square/color_2），circle 未独立成形；'
        '单圆复现 current_stimulus=[]，circle 身份是复现时才临时新建；'
        'joint 复现时 circle/1+square/2 又能同场双激活——说明表征层面两对象可分，'
        '是概念归属把同拍对象并成一个。',
        '根因定位：前端已按颜色连通域分割、且形状/颜色走不同 L0 槽（SHAPE_BASE/COLOR_BASE 分开注入），'
        '但 signal_flow.forward_step 采集事件片段时把当拍所有 L1 发放归进同一 event_rec.pattern（不分对象），'
        '同源归并又由后继共现驱动——同场两对象恒同拍高共现，被归并成单一概念，强对象(square)占身份。',
    ],
    'negative_results': [
        '同场同拍共现 → 概念归并：现有“同源归并靠共现”机制把同场独立对象误判为同源，'
        '这是共现判据的固有副作用，非 bug，但不符合“同场是多个独立对象”的语义。',
    ],
    'residual_blockers': [
        '修复需“对象槽位/事件片段按对象分离”：让同拍不同对象形成并行独立事件片段与概念，'
        '共现归并限定在同一对象的不同时刻，跨对象不强行归并。属架构级改动，须保对象恒常与静默回归不破。',
        '前端边界：同色且相邻的多对象会被 _regions 并成一个连通域（本轮用不同色避开）。',
    ],
    'main_chain_change': '本轮只诊断未改主链；修复切口已定位到“事件片段按对象槽分离 + 归并限同对象”。',
    'next': '落地对象槽位（前端连通域→稳定 slot→并行 L1 子表征/事件片段），'
            '同场多对象各自成概念，复现区分；回归持续学习/多组合/长静默不破。',
}
with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
