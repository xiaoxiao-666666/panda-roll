# -*- coding: utf-8 -*-
"""台账条目 78：#720 远端语言外壳恢复与红线验收。"""
import io
import os
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'LEDGER.md')
TXT = '''

## 条目 78 —— #720 远端语言外壳恢复：翻译归外壳，认知归本地

远端 DeepSeek 恢复后，语言壳重新接入，但接线口径没有变：**远端只做自然语言与结构化
目标/状态之间的翻译；本地 LIF 主链继续做感知、概念、决策、动作和事件驱动学习。**

### 实测结果

- 普通指令解析 4/4；长句、指代、否定 4/4；“随便看看，没有目标”正确返回双 None。
- 三条中文指令驱动本地智能体到达目标 3/3；状态叙述为“目标红色已到达，共4步，6个概念。”
- 连续外壳调用前后：concept_links 344→344、reasoning_links 8→8、tagged 352→352、
  核心突触 12374→12374，act_w 与 act_ctx 完全一致。
- 纯语言输入 40 拍，概念数 4→4，动作信用不变。语言本身没有变成认知生长信号。
- 28 次调用全部由 remote 成功回答，last_error=None；响应体实际模型字段记录为 deepseek-flash。

### 防呆与降级

RemoteShell → OllamaShell → rule_parse 三级链保留。远端异常、无合法 JSON、空叙述都向下一层
降级；翻译不到目标保持 None，不硬猜。叙述校验从“沾到一个事实词”收紧为逐项核对本地硬锚点：
目标色、到达状态、步数、概念数必须全部对上。离线规则兜底、未知指令双 None、错色错步拒收
三段均 PASS。日志：outputs/shell_remote_720b.log；归档键：#720_LANGUAGE_SHELL。

### 边界

这证明的是语言外壳可用且不越红线，不证明核心获得了远端模型的开放域知识或推理能力。
远端不可用时，规则壳只剩有限颜色/形状词典，degraded=True 必须保留，不能伪装成全能力在线。
'''
with io.open(P, 'a', encoding='utf-8') as f:
    f.write(TXT)
print('LEDGER 追加 #720，现', len(io.open(P, encoding='utf-8').readlines()), '行')
