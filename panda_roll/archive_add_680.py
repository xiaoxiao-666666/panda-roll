# -*- coding: utf-8 -*-
"""归档 #680：规模与语料工程化实测（large/xlarge 500 静默 + 真实语料 + 资源基线）。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)

ar['#680_SCALE_AND_REAL_CORPUS_ENGINEERING'] = {
    'round': 680,
    'focus': '在 #679 打通 500 拍静默后，验证 large/xlarge 规模与真实开放句式语料的可复现性，'
             '并给出资源/耗时工程化基线。',
    'changes': [
        '探针口径修正：probe_684/probe_697/probe_698 原先只把 scale_name 当标签、未合并 SCALES 的 '
        'core_overrides，导致 large/xlarge 实为 small；改为合并规模参数（层规模/连接上限/并发槽位）'
        '后重测，所有规模数字为真规模结果。',
        '新增 probe_697_resource_baseline.py：三规模学习/静默/复现分段 wall time + Windows psapi '
        '工作集内存（修正 64 位 SIZE_T 结构体与句柄类型），给出每拍耗时与内存基线。',
        '新增 probe_698_real_corpus.py：真实开放句式语料（每对象 6 训练句 + 2 保留句），'
        '检索口径为归一化占比 + 形状/颜色合取（min），测共享内容词检索与保留句式泛化及新词抑制。',
    ],
    'validation': [
        '课程三规模：small conf=0.753 / large 0.725 / xlarge 0.782，均 retained=True、abstain=False。',
        '500 拍静默三规模双 seed 全 PASS：large 突触 15619/15209、簇 135/113；'
        'xlarge 突触 12083/11880、簇 148/149；复现异常段=[]、总身份 12。',
        '真实语料：small seed=1/3、large seed=1 学习检索 6/6、保留句式（训练未出现新句式）检索 6/6、'
        '身份 6 零丢失零重复、未学新词证据 0.0000。',
        '资源基线（seed=1，学习432拍+静默500拍+复现144拍，独占）：'
        'small 300 神经元 学习207/静默251/复现288 ms/拍、峰值 68MB；'
        'large 552 神经元 542/451/860 ms/拍、峰值 87MB；'
        'xlarge 690 神经元 686/580/1180 ms/拍、峰值 100MB。三规模复现异常段均 0。',
    ],
    'negative_results': [
        '真实语料检索最初用“绝对共现量求和 argmax”：共享词高频概念（如 circle_yellow）抢走第一名，'
        '学习检索仅 3/6；改“绝对量合取”5/6；最终“归一化占比+形状/颜色合取”才 6/6。'
        '这是检索度量口径修正，未改模型账本（共享特征指引到同一权重正常，合取负责分开）。',
        '内存读取初版失败：64 位下 WorkingSetSize 是 8 字节 SIZE_T、GetCurrentProcess 句柄被 int 截断，'
        '修正结构体字段宽度与 argtypes/restype 后实测成功。',
    ],
    'residual_blockers': [
        '当前为 Python+NumPy 纯 CPU 参考实现，单拍 0.2–1.2s，距实时商用有数量级差距；'
        '商用需把事件驱动核心迁到稀疏/C 或 GPU 批处理（机制不变只换后端）。',
        '复现（多概念检索）比学习/静默更贵，是优化首要目标。',
        '真实语料验证的是共现绑定与检索，不是开放域语义理解；>500 拍静默、多对象同场、'
        '并发与开放语料能力仍未证明。',
    ],
    'main_chain_change': '本轮无核心机制改动，仅探针/测量口径修正与新增；主链沿用 #679 状态。',
    'next': '工程化后端优化（稀疏事件驱动/C 或 GPU）与更长静默、多对象同场、开放语料压力。',
}

with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
