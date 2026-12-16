# -*- coding: utf-8 -*-
"""归档 #707：规模地基（SoA 等价验收 + 密度实测 + 规模账修正）。"""
import json

P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)

ar['#707_SCALE_SOA_BASELINE'] = {
    'round': 707,
    'focus': '把"要记住更多就得把规模调到上亿甚至上万亿"落成有实测支撑的规模账：'
             '先验收 SoA 张量化后端与标量 LIF 的逐拍等价（规模化的地基），'
             '再实测 f（扇入密度）的真实上限与代价，修正"先提 f 比堆 N 划算"的旧论断。',
    'root_causes': [
        'probe_707_soa_equiv 导入 soa_backend 失败：soa_backend.py 在 tenn_core_v2/ 下，'
        '探针只把仓库根与 panda_roll 加进 sys.path（与 diag_706_spikes 同类老坑）',
        'SoA 张量化版与标量 step_fast 在 t=16 起 state 分歧（最大 |Δ|=2）：标量是 if/elif 链，'
        '一拍只走一个状态分支；张量版用"更新后的 st"做掩码，导致 QUIET→EXCITED 的神经元'
        '在同一拍又被当 EXCITED 处理一次',
        'f 无法通过放大 max_total_conn 提高：初始接线由层对 conn_prob 矩阵与层规模共同决定，'
        'max_total_conn 只是事后截断，五档 66/132/264/528/1056 全部只得 18008 突触、f=60',
        'probe_707_scale_curve 的 RSS 恒为 0：ctypes 调用 GetProcessMemoryInfo 未声明 '
        'argtypes/restype，结构体未正确填充（与 #680 修 psapi 同类问题）',
    ],
    'changes': [
        'tenn_core_v2/soa_backend.py：三态转换改为按进入本步时的原始状态 st0 分派三个分支'
        '（等价于标量 if/elif 链），其余九步（不应期泄漏/泄漏+兴奋/抑制电导/静默基底自持/'
        '三条互斥边界/发放复位/越界截断）保持 numpy 无分支向量化',
        'probe_707_soa_equiv.py：把 tenn_core_v2 动态插入 sys.path；判据改为"发放集逐拍相等 + '
        '六状态 float64 位级相等"，首个分歧打印拍号/字段/神经元/两侧值',
        'probe_707_soa_bench.py（新增）：SoA 与标量在同一批随机参数下 300/1k/3k/10k/50k 神经元'
        '的每拍耗时对比',
        'probe_707_density.py（新增）：固定层规模、放大 conn_prob（封顶 1.0）实测 f 的真实上限与'
        '延迟/事件代价；同时证明"只放大 max_total_conn 改不动 f"',
        'probe_707_scale_curve.py：psapi 声明 argtypes/restype，RSS 读回真值',
        'SCALING_707.md：新增第 9 节（SoA 验收、SoA 规模曲线、f 撞墙实测、内存账、诚实边界），'
        '并修正第 1 节"先提 f"的推论',
    ],
    'validation': [
        'soa_equiv：80 拍、small（300 神经元）、六状态 max|Δ|=0.000e+00、不一致拍数 0 → PASS',
        'soa_bench（ms/拍，SoA / 标量 / 加速比）：300 0.234/0.816/3.5×；1k 0.285/3.022/10.6×；'
        '3k 0.489/9.514/19.5×；10k 1.176/27.586/23.5×；50k 9.374/144.336/15.4×',
        'density（固定 300 神经元，放大 conn_prob）：ratio1.0 18008 突触 f=60.0 26.5ms；'
        '1.4 24179 f=80.6 43.7ms；1.8 26840 f=89.5 52.8ms；2.2 29290 f=97.6 47.1ms；'
        '2.8 32471 f=108.2 54.4ms；每拍发放 5.5→6.9（几乎不涨）',
        'scale_curve（RSS 修好后）：600 39.6k 56.6ms +62MB；1200 79.2k 119.3ms +107MB；'
        '2400 158.4k 241.2ms +210MB；4800 316.8k 283.6ms +426MB（≈89KB/神经元）',
    ],
    'negative_results': [
        '"先把 f 从 66 提到 10³，收益比堆神经元大 15 倍"被实测推翻：f_max = Σ_iΣ_j(L_iL_j)/N，'
        'small 层结构下 = 38560/300 ≈ 129，是硬上限；f 从 60 顶到 108 容量仅 ×1.8、延迟 ×2.05，'
        '而 N 从 300 到 2400 容量 ×8.8。结论改为：f 被 N 绑着走，不能单独拧。',
        '提 f 提的是"汇聚量"不是"活跃率"：f 60→108 时每拍发放只 5.5→6.9 事件。'
        '"扩规模=更聪明"这条链不成立，N/f/r 三个量要分别设计。',
        '放大 max_total_conn 完全无效（五档同值），说明旧文档里"连接上限"与"实际密度"两件事被混为一谈。',
        'SoA 在 5 万神经元时加速比从 23.5× 回落到 15.4×：float64 全数组扫描开始压 L2/L3，'
        '再往上必须换 float32 + 活跃掩码索引，届时等价判据要从位级相等放宽到 |Δ|<1e-6。',
    ],
    'residual_blockers': [
        'SoA 只覆盖"神经元一拍"，未覆盖突触投递/资格迹/STDP/生长修剪的整拍链路，也未接进 '
        'TENNRuntime；"10k 神经元 1.18ms"是 LIF 层数，不是整拍数（整拍还要加投递与周期任务）。',
        '等价性只在 80 拍、单 seed、small 规模验过；跨规模（10^4 层）与长跑（10^4 拍）等价未验。',
        'f 实测上限 108 是"当前层结构 + 当前生长规则 40 拍内"的上限；生长允许的层对 '
        'grow_mask=[(1,1),(2,2),(2,1),(4,4)] 长期能否突破 129 未测。',
        '内存仍是 Python 对象后端 89KB/神经元，10^5 需 8.9GB；SoA 布局理论 20B/突触尚未实测。',
    ],
    'main_chain_change': '本轮无核心机制改动：soa_backend.py 只是把同一套 LIF 三态方程换成数组执行'
                        '（等价性 80 拍位级零差）；其余为探针与文档。主链沿用 #706b 状态。',
    'next': 'SoA 覆盖整拍链路（投递/迹/STDP/生长）并接 TENNRuntime；跨 10^4 规模与 10^4 拍的长跑等价；'
            'float32 + 活跃掩码；把 f 与 N 的绑定改为"随机长程投射"以解开 f_max=0.43N。',
}

with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
