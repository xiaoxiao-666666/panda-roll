# Release 说明

## v2026.12.16 模型检查点

文件名：

```text
tenn_roll_scale_512_320_b3_final.pkl
```

参考大小：

```text
12,501,279 bytes
```

SHA-256：

```text
5FEEE13794D22D25D728814842E272D94A542B570FAB8DC4C2750AD14B412B5B
```

该发布副本由原始检查点脱敏得到，仅替换检查点元数据中的本机绝对路径字段；模型张量、课程状态和参数数值未通过脱敏脚本修改。

## 安装位置

从 Gitee Release 下载 `.pkl` 后放到：

```text
panda_roll/outputs/tenn_roll_scale_512_320_b3_final.pkl
```

## 安全提示

Pickle 文件不是普通文本模型格式，加载时可能执行对象反序列化代码。只加载本项目官方 Release 或你自己训练并信任的检查点，不要加载来源不明的 `.pkl`。

## 源码与模型授权

源码按 MIT License 开放。模型权重、文档中的视觉素材、商标和第三方依赖不当然适用 MIT；如后续单独发布模型权重，应在 Release 页面补充对应的使用、商用和再分发条款。
