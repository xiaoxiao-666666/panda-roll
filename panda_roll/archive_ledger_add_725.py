# -*- coding: utf-8 -*-
"""归档 #725：静默侧漏三种“优化”均为负收益，默认回退。"""
import io
import json
import os
BASE = os.path.dirname(os.path.abspath(__file__))
ENTRY = {
    'round': '#725',
    'focus': '静默侧漏全表/全集计算优化尝试与负向回退。',
    'trials': [
        {'name': '神经元→概念对计数倒排', 'equivalent': True, 'speedup': 0.55,
         'decision': '否决：高重叠时几乎所有概念对都需 Python 计数，比 C set 交集更贵。'},
        {'name': '每拍一次合格静默神经元全集', 'equivalent': True, 'speedup': 0.99,
         'decision': '否决：集合构建/交集成本抵消少做的属性读取。'},
        {'name': '共享成员达到 share_min 即提前退出', 'equivalent': True, 'speedup': 0.97,
         'decision': '否决：Python 逐项探测比一次性 C 集合交集更慢。'},
    ],
    'equivalence': '24 身份全课程逐拍 latent/strength/last_pre/promote_log 完全一致；64 身份全状态等价；81/81 离线回归 PASS。',
    'final_default': {'sl_event_index': False, 'sl_quiet_set_index': False,
                      'behavior': '恢复原 set 交集；试验代码仅作对照，不进默认主路径。'},
    'boundary': 'cProfile 的 silent_leak 42s 含大量解释器调用开销，不能据此推断某种 Python 索引一定加速；本项不宣称运行时提升。',
    'artifacts': ['panda_roll/silent_leak.py',
                  'panda_roll/probe_725_silent_index.py',
                  'outputs/tests_after_silent_index.log'],
}
A = os.path.join(os.path.dirname(BASE), 'tenn_mvp', 'runs', 'boundary_archive.json')
with io.open(A, encoding='utf-8') as f:
    arc = json.load(f)
arc['#725_SILENT_INDEX_NEGATIVE'] = ENTRY
with io.open(A, 'w', encoding='utf-8') as f:
    json.dump(arc, f, ensure_ascii=False, indent=1)
P = os.path.join(BASE, 'LEDGER.md')
with io.open(P, 'a', encoding='utf-8') as f:
    f.write('''

## 条目 83 —— #725 静默侧漏三种优化均未获益，默认回退

概念对计数倒排、每拍合格静默全集、共享数凑够即停三条路都做了逐拍等价验证，
但 64 身份真实课程分别只有 0.55×、0.99×、0.97×。高重叠场景里 Python 逐项计数/
探测不如原 C set 交集。默认 sl_event_index=False、sl_quiet_set_index=False，恢复原
集合运算，试验只留对照。结论：此处没有真实提速，不拿 cProfile 的 42s 包装收益。
归档 #725_SILENT_INDEX_NEGATIVE。
''')
print('归档 #725，现', len(arc), '键')
