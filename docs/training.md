# 训练与课程流程

## 1. 安装

主控和小规模课程主要依赖 NumPy：

```bash
cd panda_roll
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r ..\requirements.txt
```

如果要运行 GPU 原生核心探针，再安装 CUDA 版 PyTorch：

```bash
pip install -r ..\requirements-gpu.txt
```

## 2. 启动主控演示

```bash
cd panda_roll
python main.py
```

主控会运行内置场景、阶段观测、旧任务保持对照和可证伪验收电池。它适合观察事件驱动循环、工作空间、记忆调用、元认知弃权和输出锚定，但不是固定时长的性能基准。

## 3. 课程训练

```bash
# 小规模基线，1 轮
python train_curriculum.py --scale small --rounds 1

# large 规模，1 轮
python train_curriculum.py --scale large --rounds 1

# small 与 large 对照
python train_curriculum.py --scale both

# 指定随机种子和多轮课程
python train_curriculum.py --scale large --seed 7 --rounds 3
```

参数：

- `--scale {small,large,xlarge,both}`：课程规模配置。
- `--seed`：随机种子。
- `--rounds`：同一课程模型连续运行的课程轮数，用于间隔复习和持续学习观察。

## 4. 课程设计口径

课程脚本按连贯事件流组织，而不是把互不相干的样本一次性打乱灌入：

1. 单对象呈现，让形状、颜色、声音和名称在同一时间窗口共现。
2. 短间隔复现并加入位置、尺寸等轻变式。
3. 引入多对象同框、部件关系、声音区分和提问—反馈闭环。
4. 拉长复习间隔，观察表征是否漂移。
5. 对弱侧对象和旧任务进行回归检查。

环境反馈只作为课程层的二元成败信号；中心神经元结构、资格迹和门控规则不通过反向传播或外部统计头直接拟合标签。

## 5. 输出位置

默认输出目录：

```text
panda_roll/outputs/
```

常见产物包括：

- `scale_*.pkl`：课程模型快照。
- `*.json`：规模、课程轮次、保持率和验收指标汇总。
- `*.pgm` 等场景可视化文件。
- 运行过程中生成的台账或记录文件。

`.pkl` 和运行输出不进入 Git。需要复现实验时，应同时保存命令、种子、代码版本、JSON 结果和对应模型快照。

## 6. 旧课程保持怎么判断

持续学习相关输出会比较旧任务在学习新任务前后的关键身份结论，例如形状和颜色绑定是否一致。控制台中的“旧能力保留判定”只代表当前种子、课程顺序和验收场景下的结果，不能无条件推广到所有课程分布。

若要做公开结论，建议至少保留：

- 随机种子；
- 新旧课程顺序；
- 训练轮数和规模；
- 旧任务前后两次结构化结论；
- 对应 JSON 报告和模型快照。
