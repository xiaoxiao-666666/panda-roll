# -*- coding: utf-8 -*-
"""归档 #682：三态 LIF 向量化后端 + GPU 批量并行实测（等价逐位一致，批量 51x）。"""
import json
P = r'..\tenn_mvp\runs\boundary_archive.json'
with open(P, encoding='utf-8-sig') as f:
    ar = json.load(f)

ar['#682_GPU_VECTORIZED_LIF_BACKEND'] = {
    'round': 682,
    'focus': '把三态 LIF 的确定性数值部分（积分/泄漏/抑制分流/三态转换/发放/资格迹）用 torch '
             '向量化，device 可切 cpu/cuda；随机部分（量子释放/通路放行）仍留 CPU 顺序消耗 RNG，'
             '保证同 seed 可复现。实测单实例与批量加速，明确“两个核心配合”的甜点。',
    'changes': [
        '新增 gpu_lif.py：GpuLIFLayer，float64 张量实现完整三态 LIF + 资格迹，'
        '公式与 neuron.py 逐步对应；三态转换按“进入时 state”做 if/elif 互斥掩码，'
        '不应期分支不更新 v_quiet（与原 refrac 提前 return 一致）。仅用 torch 数学运算，'
        '无 nn/optim/反传/梯度，非替代模型。',
        '新增 probe_701_gpu_equiv.py：随机初始三态/不应期/电导 + 随机输入序列，'
        '逐拍比对 CPU/GPU 与原 LIFNeuron 的 spike/state/v_exc/trace；并测单实例与批量速度。',
        '环境：官方源 cu124 下载过慢且 C 盘空间不足（安装一度 Errno 28），'
        '改在 D 盘建 venv（D:\\tenn_gpu_env）、临时目录指 D 盘，从阿里云镜像直链装 '
        'torch 2.6.0+cu124；torch.cuda.is_available()=True，识别 GTX 1650。',
    ],
    'validation': [
        '等价性：CPU-torch 与 CUDA-torch 均与原 LIFNeuron 逐位一致——'
        'spike_mismatch=0、state_mismatch=0、max|dv|=0、max|dtrace|=0；'
        '多 seed（1/2/7/42）+ n=96/T=500 复测全 PASS。',
        '速度（ms/拍，T 拍均值）：单实例 300 神经元 py-cpu 2.19 / torch-cpu 0.87 / CUDA 5.82；'
        'B=8(2400) py-cpu 18.63 → CUDA 5.87（3.2x）；'
        'B=32(9600) py-cpu 74.14 → CUDA 6.74（11x）；'
        'B=128(38400) py-cpu 307.09 → CUDA 5.97（51.4x）。',
        'GPU 每拍耗时几乎不随批量增长（5.82→5.97ms，38400 神经元仍约 6ms），表明显存/算力远未饱和，'
        '批量还有扩展空间。',
    ],
    'negative_results': [
        '单实例小规模 GPU 更慢（5.82ms vs torch-cpu 0.87ms）：kernel 启动/同步开销主导，'
        '单模型上 GPU 不划算；批量并行才是 GPU 甜点。',
        'nvcc 零依赖 PTX 路线受阻：即便 -ptx 也需 host 的 cl.exe，本机无 MSVC，'
        '故采用 torch CUDA（venv 隔离，不污染主工程 CPU 环境）。',
    ],
    'residual_blockers': [
        '当前迁移覆盖 LIF 神经元层（含资格迹）；完整模型端到端 GPU 化还需把突触延迟队列传递、'
        'STDP/资格迹信用、pathway、记忆与概念账本向量化，且 _emit 的 RNG 序列耦合使逐拍一致'
        '的 GPU 化需改用计数器式随机流——这些是后续工程，不在本轮宣称完成。',
        '单实例推理仍以 CPU（优化后 #681）为优；GPU 价值在批量推理/多 seed/多输入并行。',
        '>500 拍静默、多对象同场、并发、开放域语义等既有边界不变。',
    ],
    'main_chain_change': '无数值规则改动：GpuLIFLayer 与 LIFNeuron 逐位等价，为可选执行后端；'
                         '主链默认仍走 #681 优化后的 CPU 路径，GPU 作批量并行后端。',
    'next': '把突触传递/STDP/记忆向量化并接入批量引擎，用计数器式随机流保证 GPU 逐拍可复现；'
            '在真实课程上做 CPU+GPU 混合调度（单模型 CPU、批量 GPU）。',
}
with open(P, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(ar, f, ensure_ascii=False, indent=2)
print('归档完成，总键数 =', len(ar))
