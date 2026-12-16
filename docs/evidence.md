# 实验证据与输出口径

## 1. 证据不是只看控制台截图

控制台输出适合录屏展示，但可复核证据应包含程序生成的结构化文件。一次完整演示建议保留：

1. 实际执行命令和参数；
2. 随机种子、规模和轮数；
3. 控制台完整输出或录屏；
4. `outputs/` 下对应 JSON；
5. 模型快照或运行 ID；
6. 如脚本生成 ledger，则保留追加记录。

## 2. 常用探针

下列脚本可作为不同能力方向的入口；具体参数以各文件头部说明和 `argparse` 为准：

| 方向 | 参考脚本 |
| --- | --- |
| 持续学习 / 旧能力保持 | `probe_636_continual.py`、`probe_651_retention.py` |
| 自主学习与命名 | `probe_634_autonomous.py`、`probe_646_autoname.py` |
| 时序与长程因果链 | `probe_703_long_temporal_chain.py`、`probe_715_long_credit.py` |
| 远端语言外壳 | `probe_717_shell.py` |
| GPU 与规模压力 | `probe_730_native_scale.py` |
| 完整课程高层适配 | `probe_734_full_course.py` |

运行示例：

```bash
cd panda_roll
python probe_717_shell.py
python probe_730_native_scale.py scale 300000 40 64 0.0005 1
```

## 3. JSON 字段口径

不同探针字段不完全一致，但公开结论应优先引用：

- `run_id` / 时间戳；
- `seed`；
- `scale`、`n`、`ticks`、`rounds`；
- `overall_pass`、`pass_core_stress` 或脚本实际使用的通过字段；
- 关键对照前后值；
- `failure`、`abstain`、`degraded` 等异常或降级标记；
- 输出文件路径和源 JSON 校验值。

如果脚本只打印过程而没有写 JSON，应把它视为演示日志，而不是完整可追溯实验报告。

## 4. 台账说明

开发期原始 `LEDGER.md`、内部规划文档和一次性归档脚本不默认随公开仓库发布，因为其中可能包含本机路径、未整理的开发推断和历史中间结论。本地原始台账仍由开发者保留。

公开发布时建议使用经过筛选的 `docs/`、Release 报告和结构化 JSON，避免把历史猜测表述成已验证结论。

## 5. 录屏建议

录屏前先清空终端或使用新的窗口标题，执行时让以下信息可见：

- 当前目录；
- 完整 Python 命令；
- 输入或课程动作；
- 关键输出和 PASS/FAIL；
- JSON 写入路径；
- 运行结束后的文件列表或报告摘要。

不要在录屏中展示真实 API Key、`.env`、私有代理地址或个人访问令牌。
