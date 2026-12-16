# 远端语言外壳

Panda Roll 可以把远端大模型用作自然语言翻译器、状态叙述器或参考意见来源，但远端模型不是本地认知主链。

## 1. 边界

允许远端模型做的事：

- 把自然语言指令解析成结构化查询参数；
- 根据本地已经产生的事实生成回答文本；
- 在本地裁决服务不可用时提供辅助排序意见。

不允许远端模型做的事：

- 直接写入突触权重、神经元状态或记忆结构；
- 替代本地闸门、硬约束和可追溯验收；
- 把远端文本直接当成中心学习标签或训练梯度；
- 在回答中编造本地状态里不存在的步数、位置、颜色或到达结果。

## 2. 调用优先级

`language_shell.py` 中的语言链路按以下顺序降级：

1. `RemoteShell`：OpenAI 兼容的远端网关或本地代理。
2. `OllamaShell`：本机 Ollama 服务。
3. 规则解析：离线词典和正则兜底。

远端不可用、返回内容无法解析或叙述未通过事实校验时，会进入降级路径并标记来源和错误，而不是假装远端成功。

## 3. 环境变量

复制模板：

```bash
cp config/language-gateway.example.env .env
```

配置项：

```text
PANDA_LANGUAGE_GATEWAY_URL=http://127.0.0.1:8787
PANDA_LANGUAGE_MODEL=your-model-name
PANDA_LANGUAGE_API_KEY=your-local-gateway-token
```

代码会在网关根地址后拼接 `/v1/chat/completions`，因此 `PANDA_LANGUAGE_GATEWAY_URL` 通常只填到端口或域名根路径，不要提前拼接完整接口路径。

真实密钥、私有代理地址和 `.env` 不应提交到 Gitee。

## 4. 离线检查

不需要真实远端密钥也可以运行离线外壳探针：

```bash
cd panda_roll
python probe_717_shell.py
```

该探针使用离线测试对象检查解析、降级和外壳边界。若要验证真实网关，应先自行启动受信任的 OpenAI 兼容代理，再通过环境变量配置，不要把个人 API Key 写进源码或截图。

## 5. 与本地裁决的关系

在 Panda Roll 的设计口径中，本地 decide 结果是主裁决；远端意见只在本地服务不可用或明确需要辅助参考时使用。即使远端给出排序，也不能绕过本地硬闸门、状态约束和事后证据归档。
