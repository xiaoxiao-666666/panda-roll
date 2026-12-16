# -*- coding: utf-8 -*-
"""归档追加：#631 九卡点机制件真实落地接入主链 + small 课程验证 + 基线回归。"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ARCH = os.path.join(ROOT, 'tenn_mvp', 'runs', 'boundary_archive.json')

with open(ARCH, 'r', encoding='utf-8-sig') as f:
    arch = json.load(f)

key = '#631_NINE_BLOCKERS_IMPLEMENTED'
arch[key] = {
    "date": "2026-12-11",
    "kind": "mechanism_implementation_and_course_validation",
    "scope": "把 #630 v2 规格的 9 项卡点从设计落成真实代码并接入活跃候选 panda_roll 主链：新增 anchor_graph.py/permanence.py/time_sync.py/goal_stack.py/silent_leak.py/growth_bounds.py/output_anchor.py/stability.py 八个外围件，reasoning_core.py 加探测/决策双支路分级闸门，model.py 按 16 相接线。全部复用冻结闭环真实状态与合法写入口（request_recall_replay），不改三态 LIF/核心簇形成/STDP/推理柱，不引入反传/梯度/逐样本标签/统计判别头。",
    "ledger": "LEDGER.md 条目 44；V3 §8/§9 #631",
    "main_chain_change": "model.py 接入 8 件 + ts_enabled 开关；reasoning_core.py 加 last_branch 双支路（conf_decide 0.55/margin_decide 0.25，conf_explore 0.30/margin_explore 0.10，高 conf 低 margin 只探测不决策）。核心学习规则零改动。",
    "artifact": "panda_roll/{anchor_graph,permanence,time_sync,goal_stack,silent_leak,growth_bounds,output_anchor,stability}.py, model.py, reasoning_core.py, probe_631_mechanisms.py",
    "evidence": {
        "validation": "small 课程 1 轮跑通不崩（ts_enabled False/True 各一）；离线回归 PASS 64/64；形状验证 M4 PASS。基线未破。",
        "anchor_graph": "72 锚点 / 69 次同源归并（ts=False），同源判定复用基座 _sibling_match，归并只改账本归属不动成员群体。",
        "permanence": "恒常池维持 4 对象（held=4），消失后经合法回忆重放维持，未直接写核心电导。",
        "goal_stack": "目标栈深度 1，9 次重锚定，4 次跑偏判定（drift），τ_plan=60 空转回弹。",
        "silent_leak": "promoted=671 次隐性关联转正（ts=False）。根因修复：core.neurons 为 list 而非 dict（原 .get 全返回 None），且 QUIET 迹实测 max≈0.126，阈值由 0.3 标定到 0.05；共享后继集 cid0&1=46、cid0&69=36，语义由成员簇交集改为共享后继 QUIET 迹成员。",
        "growth_bounds": "protect=493 条连接信用收敛停止增权（ε_conv=0.005，近 10 次窗），protect 为账本标志位非硬写权重。",
        "output_anchor": "actions=95，前置条件不满足 40（弱侧合理拒发）。前置证据由 evidence_for(text) 改为概念活性+全模态原始共现证据（命名走 name 字段非 raw text）。",
        "stability": "stab=0（课程未触发死锁，正常）；六类死锁检测与异常输入降级已接线待命。",
        "time_sync": "默认关（ts_enabled=False）。发现默认开启会把同步成组到达的输入也缓冲延迟，conf 0.653→0.333、S9 首任务丢失；同步课程本身同拍共现无需再缓冲，对齐仅在多模态异步场景启用。"
    },
    "compliance_boundary": [
        "深层仅同类 LIF；8 件全部挂在主链派生账本/合法回忆重放通路上，无旁路独立模型。",
        "无反传/全局损失/优化器/逐样本标签/统计聚类或向量距离判别头；同源归并只经基座脉冲后继共现。",
        "三态/量子释放/p_floor 沿用基座未动；protect、latent_link 均为账本标志，落权仍走既有资格迹-门控-延迟信用通道。",
        "本地分级闸门终裁；远端意见仅兜底参考。"
    ],
    "open_blockers": [
        "判别闭环老卡点仍在：small 课程末拍 abstain=True、旧任务保留 retained=False（#619-#628 弱侧 margin/长程保留线），不属本次九项架构卡点范畴，需继续沿混绑根因线攻。",
        "ts=False 时 conf=0.653、named=3、S9 首任务=(circle,color_1) 正确，较 #624 基线(conf 0.333)改善；但改善未隔离到单件，须逐件边际隔离后方可归因。",
        "静默侧漏 promoted=671 频次偏高，需观察是否在更大规模引入噪声；恒常/静默互通采用账本+合法重放而非规格字面核心回环/弱电导，等效性待行为验证。"
    ]
}

with open(ARCH, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(arch, f, ensure_ascii=False, indent=2)

print('已追加 %s，键数=%d' % (key, len(arch)))
