# Panda Roll

Panda Roll 是一个事件驱动、脉冲神经网络方向的类脑认知研究原型。项目围绕本地神经元主链、事件时序、概念形成、记忆回放、持续学习和可追溯实验记录展开；远端大模型只作为自然语言外壳或参考意见，不替代本地核心状态与裁决闸门。

> 当前仓库是研究代码与实验入口，不是经过完整工程化验证的生产系统。公开指标均对应特定探针、规模、硬件和时间窗口，不能直接外推为完整高层系统的端到端性能。

## 快速开始

环境建议：Windows / Linux，Python 3.10 或 3.11。

```bash
git clone https://gitee.com/liaoxianglleoxiang/panda-roll.git
cd panda-roll
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
cd panda_roll
python main.py
```

也可以在仓库根目录直接运行：

- `run_demo.bat`：启动内置主控演示与对照检查。
- `train_small.bat`：运行小规模课程训练。
- `train_large.bat`：运行一轮 large 课程训练。

课程训练常用参数：

```bash
cd panda_roll
python train_curriculum.py --scale small --rounds 1
python train_curriculum.py --scale large --rounds 1
python train_curriculum.py --scale both --seed 7
```

训练结果、JSON 汇总和模型快照默认写入 `panda_roll/outputs/`。该目录中的二进制产物不进入 Git，需要从 Release 单独下载。

## 目录结构

```text
panda-roll/
├─ panda_roll/            # Panda Roll 主程序、课程、探针和训练入口
├─ tenn_complete_model/   # 主程序依赖的冻结基础模型模块
├─ tenn_core_v2/          # 核心结构与神经元实现依赖
├─ docs/                  # 训练、语言外壳、GPU 扩规模和证据说明
├─ config/                # 配置模板
└─ *.bat                  # Windows 快速启动脚本
```

`tenn_*` 是开发期保留的内部模块名。保留这些名称是为了兼容既有导入路径、实验脚本和 `.pkl` 检查点；对外项目名称统一为 **Panda Roll**。

## 远端语言外壳

远端模型只承担自然语言翻译、状态叙述或参考意见，不直接改写神经元权重、记忆结构或本地裁决结果。

复制配置模板并通过环境变量注入网关信息：

```bash
cp config/language-gateway.example.env .env
```

详细边界和参数见 [docs/language-shell.md](docs/language-shell.md)。不要把真实 API Key、私有代理地址或 `.env` 提交到仓库。

## GPU 与规模测试

CPU 环境可以运行主控和小规模课程。30 万神经元原生核心压力测试需要 CUDA 版 PyTorch 和 NVIDIA GPU：

```bash
pip install -r requirements-gpu.txt
cd panda_roll
python probe_730_native_scale.py scale 300000 40 64 0.0005 1
```

参数顺序为：

```text
scale N TICKS FANOUT DRIVE_RATE PLASTICITY
```

实测口径、显存和延迟边界见 [docs/scale-gpu.md](docs/scale-gpu.md)。该探针验证的是固定拓扑原生三态 LIF 核心压力，不等同于完整高层课程系统在 30 万规模下的实时性验收。

## 模型检查点

公开模型快照通过 Gitee Release 发布，不直接提交到 Git 历史。下载后放到：

```text
panda_roll/outputs/tenn_roll_scale_512_320_b3_final.pkl
```

模型加载使用 Python pickle，只应加载你信任的、来自本项目官方 Release 的文件。校验值和发布说明见 [docs/release-notes.md](docs/release-notes.md)。

## 文档

- [训练与课程流程](docs/training.md)
- [远端语言外壳](docs/language-shell.md)
- [GPU 与规模测试](docs/scale-gpu.md)
- [实验证据与输出口径](docs/evidence.md)
- [Release 与模型校验](docs/release-notes.md)

## 许可证

源码基于 [MIT License](LICENSE) 开放。模型权重、实验数据、商标和文档中的特定素材除非另有声明，不自动视为同一授权范围。
