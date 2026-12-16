# -*- coding: utf-8 -*-
"""归档 #678：身份否决判据 + 超长静默(500拍)残留定责。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)

ar['#678_IDENTITY_VETO_AND_500_SILENCE_RESIDUAL'] = {
    'round': 678,
    'focus': '给同源回并加身份否决（防长静默后身份码撞码把不同对象硬并），并把静默压力从 200 拍推到 500 拍定责边界。',
    'changes': [
        '_sibling_match 新增身份否决：双方都已确立视觉身份（形状+颜色）且不同 → 不同对象，不论身份码是否撞码、签名主导是否被衰减模糊，一律不回并。',
        'probe_684 支持 SIL 环境变量（默认 200），可在同一课程上做 200/500 拍静默对照。',
    ],
    'validation': [
        '200 拍静默：seed=1、seed=3 双 PASS，异常段=[]，12 身份，t=776。',
        '500 拍静默：seed=3 PASS；seed=1 FAIL（复现段出现同身份双锚点 square_2/triangle_3，末态身份 12→10），强边修剪后 synapses 7242、簇 62。',
        '离线 74/74；十二组合 seed=1/3/5/7/11 全 PASS；interleaved 交错 seed=1/3 PASS；扩域 seed=1/3 总身份 16 零丢失；课程 small retained=True、abstain=False、conf=0.752；强制命名双 seed 6/6；形状 M4 PASS。',
    ],
    'negative_results': [
        '身份不衰减（形状/颜色标签豁免 raw/sig 衰减）：500 拍仍 FAIL，且对 200 拍无增益，未保留。',
        '身份属性同时查 attrs 与主导标签：200 拍 seed=1 出现 square_3 双锚点回归，未保留。',
        '回看窗收窄到 form_period+2lag（6 拍）：证据不足，200 拍 seed=1 也 FAIL，未保留。',
        '新锚预置身份属性：未消除 200 拍 seed=1 的 square_3 双锚点，未保留。',
    ],
    'residual_blockers': [
        '超长静默 500 拍边界：seed=3 过、seed=1 不过。表现为复现期同身份双锚点与 1 拍级认错，根因方向在核心侧（200 拍后 L1 复现通路稀疏、簇重组、强边修剪后连接从 8648 降到 7242），不是概念账本单层可解。',
        '需要核心侧“长静默巩固/重放”机制：静默期按簇重放维持 L1 通路，才能把静默上限从 200 拍推高；这属于下一轮核心工作，不在本轮账本判据范围内。',
    ],
    'main_chain_change': '仅 _sibling_match 增加身份否决（读概念账本已确立身份，不写突触权重）；LIF、STDP、三态、量子释放、本地闸门终裁、L0 布局均未改。',
    'next': '下一轮做核心侧长静默巩固：静默期低频簇重放 + 通路维持；目标是 500 拍双 seed 通过，同时 200 拍与十二组合零回退。',
}

with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
