# -*- coding: utf-8 -*-
"""归档 #720：远端语言外壳恢复、全闭环与红线验收。"""
import io
import json
import os

A = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 'tenn_mvp', 'runs', 'boundary_archive.json')
ENTRY = {
    'round': '#720',
    'focus': '远端 DeepSeek 恢复后接回语言外壳；语言只翻译，本地核心继续感知、决策与学习。',
    'implementation': [
        'RemoteShell → OllamaShell → rule_parse 三级降级；远端异常、无合法 JSON、空叙述均抛给下一层，未知目标保持 color=None/shape=None，不硬猜。',
        'RemoteShell 保存响应体 model 字段；本轮实际响应模型为 deepseek-flash，不只凭请求配置命名。',
        '_describe_ok 改为逐项核对本地事实：目标颜色、到达状态、步数、概念数缺一或写错即拒绝并降级；错色错步对照已验证会被拒。',
        '外壳仅把自然语言译为颜色/形状目标或把本地状态译成文本；不把远端隐藏状态、向量、损失或标签写进核心。',
    ],
    'validation': {
        'ordinary_parse': '4/4（含无目标指令双 None）',
        'long_reference_negation': '4/4',
        'language_driven_agent': '3/3 条中文指令均由本地智能体到达目标',
        'state_description': '目标红色已到达，共4步，6个概念。source=remote, degraded=False',
        'core_snapshot': {
            'concept_links': [344, 344], 'wm_links': [0, 0],
            'reasoning_links': [8, 8], 'output_links': [4, 4],
            'tagged': [352, 352], 'core_synapses': [12374, 12374],
            'act_w_identical': True, 'act_ctx_identical': True,
        },
        'language_only_40_ticks': '概念 4→4；act_w/act_ctx 不变',
        'fallback_abstain_hallucination': '离线规则兜底 PASS；未知指令双 None PASS；错色错步叙述拒绝 PASS',
        'calls': '28 次由 remote 成功回答；last_error=None；总判 PASS',
        'log': 'panda_roll/outputs/shell_remote_720b.log',
    },
    'red_line': '通过。远端没有核心权重写接口，实测连接数、突触数、动作信用均不变；本地闸门保留最终裁决权。认知生长仍由环境事件驱动。',
    'residual_boundaries': [
        '证明的是自然语言翻译与本地执行的分工，不等于远端提高了核心推理或概念容量。',
        '远端不可用时规则壳只能识别有限颜色/形状词典，开放句法能力会降级；该状态以 degraded=True 明示。',
        '外壳只覆盖当前目标解析与状态叙述；长对话上下文、复杂多目标约束仍需由本地结构化任务状态承载。',
    ],
}
with io.open(A, encoding='utf-8') as f:
    arc = json.load(f)
arc['#720_LANGUAGE_SHELL'] = ENTRY
with io.open(A, 'w', encoding='utf-8') as f:
    json.dump(arc, f, ensure_ascii=False, indent=1)
print('归档 #720 写入，现', len(arc), '键')
