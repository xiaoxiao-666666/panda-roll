# -*- coding: utf-8 -*-
"""归档 #687c：长程链式推理通用化——双向 + 任意起止。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)

ar['#687c_CHAIN_BIDIRECTIONAL_ANY_ENDPOINTS'] = {
    'round': 687,
    'focus': '把链式推理从“单一向右链”推广为通用多步推理：rel 方向参数（right_of/left_of）'
             '+ 任意起止，实测全对，证明机制通用而非死记一条链。',
    'changes': [
        'ChainReasoner.start 加 rel 参数（默认 right_of，向后兼容）；_best_successor 按方向取'
        '右侧/左侧最近邻（证据 exp(-|d|/tau)），支持向左链。',
    ],
    'validation': [
        'probe_700：5 圆空间链，正向全程(1→5,4步)、反向全程(5→1,4步)、中间起止(2→4,2步)、'
        '中间反向(4→2,2步) —— 双 seed 4/4 全对，path 精确、步数正确、不跑偏、脱离输入。',
        '离线 74/74 PASS（双向改动向后兼容、平时零影响）。',
    ],
    'residual_blockers': [
        '任意长链（时序/因果，不受空间帧同场对象数限制）的关系提取与链式迁移仍未做；'
        '分叉/回溯的多步推理未测；>4 对象密集同场概念形成是独立瓶颈。',
    ],
    'main_chain_change': '仅扩展链式调度的方向与起止，LIF 推理柱与核心数值未改。',
}
with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
