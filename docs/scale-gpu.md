# GPU 与规模测试

## 1. 适用范围

`probe_730_native_scale.py` 用于测试固定拓扑的原生三态 LIF 核心，包括：

- 神经元状态更新；
- 延迟事件队列；
- 量子释放；
- 突触迹和相关可塑性；
- 大规模张量在 CUDA 上的显存与耗时表现。

它不是完整高层认知系统的 30 万神经元端到端实时性测试。概念形成、工作记忆、课程调度、输出执行和完整记忆维护等模块没有全部包含在这个压力探针内。

## 2. 环境

参考实测环境：

- Windows；
- NVIDIA GTX 1650；
- CUDA 12.4；
- PyTorch 2.6.0 + cu124；
- GPU Python 虚拟环境。

安装与驱动匹配的 PyTorch，例如：

```bash
pip install -r requirements-gpu.txt
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

验证 CUDA：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 3. 运行 30 万核心压力测试

```bash
cd panda_roll
python probe_730_native_scale.py scale 300000 40 64 0.0005 1
```

参数顺序：

```text
scale N TICKS FANOUT DRIVE_RATE PLASTICITY
```

本例表示：

- `N=300000`：30 万神经元；
- `TICKS=40`：运行 40 个核心节拍；
- `FANOUT=64`：每神经元固定扇出 64；
- `DRIVE_RATE=0.0005`：外部驱动率；
- `PLASTICITY=1`：开启探针内可塑性路径。

结果写入：

```text
panda_roll/outputs/native_730_scale_300000_f64_d0.0005_p1.json
```

## 4. 单次参考结果

以下数据来自一次特定环境下的 40 拍实测，只作为复现参考，不是所有硬件上的承诺值：

| 指标 | 参考值 |
| --- | ---: |
| 神经元数 | 300,000 |
| 分配突触数 | 19,200,000 |
| 完成节拍 | 40 / 40 |
| 初始化耗时 | 约 2.26 秒 |
| 持久状态显存 | 约 0.57 GB |
| 峰值已分配显存 | 约 1.00 GB |
| 峰值保留显存 | 约 1.56 GB |
| 平均耗时 | 约 631 ms/tick |
| P95 耗时 | 约 850 ms/tick |
| 有限值检查 | 通过 |
| 核心压力状态 | `pass_core_stress=true` |

不同驱动、PyTorch 版本、功耗策略、后台占用和扇出参数都会改变结果。公开视频或报告中应同时展示运行命令、JSON 路径、设备信息和完整边界。

## 5. 不能外推的结论

不能把该结果表述为：

- “Panda Roll 完整高层系统已经在 30 万规模实时运行”；
- “30 万神经元训练/推理已经达到生产级吞吐”；
- “所有课程、记忆和多模态模块都通过了同等规模验收”。

完整高层后端适配和端到端实时性仍需单独探针与台账验收。
