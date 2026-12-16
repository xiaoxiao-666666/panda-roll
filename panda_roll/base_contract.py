# -*- coding: utf-8 -*-
"""
base_contract.py —— 已验证闭环冻结契约（通用件只能经真实接口接入）

职责：
    载入 tenn_complete_model 的已验证闭环（其内部又冻结载入 tenn_core_v2
    基座），把它连同全部真实状态、读写接口、时序与不变量固化为契约。
    本工程的通用件只允许通过本契约接入：读真实状态、写真实状态（WM 目标、
    注意优先级、问题 token、门控增益、扩展连接、重放请求），禁止绕过。

契约内容（三项）：
    1) 真实状态与接口（哪些已正结果迁移 / 哪些仅隔离成立）；
    2) 时序与不变量（每拍 14 相固定顺序、静默 = QUIET 独立态、量子释放
       上下限 0.05~0.95、信用只经资格迹/门控、账本由真实共现派生）；
    3) 接入点白名单（step_inject 之外，通用件允许写入的共享状态）。

✅ 保留（tenn_complete_model 实测正结果：概念/身份/属性/关系、WM 目标
    维持、假设-验证-结论推理、四路视听说输出、扰动五查全部可观测）
✅ 保留（tenn_core_v2 台账 A-01~H-04 全部已迁主链）
⚠ 隔离成立未迁主链（如实标注）：冲突复核/推理修正钩子（replay.py）在
    受控冲突期验证，跨任务长程复核未验证 —— 本工程 replay_general 才接入。
"""

import importlib.util  # noqa: E402
import os             # noqa: E402
import sys            # noqa: E402

_COMPLETE_DIR = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'tenn_complete_model'))
if _COMPLETE_DIR not in sys.path:
    sys.path.insert(0, _COMPLETE_DIR)

# 完整模型模块按原名载入；其 model.py 经 importlib 直载为 cmodel（避免与本
# 工程同名 model.py 冲突）
import base_memory          # noqa: E402,F401
import perception           # noqa: E402,F401
import concept              # noqa: E402,F401
import working_memory       # noqa: E402,F401
import reasoning            # noqa: E402,F401
import attention            # noqa: E402,F401
import gating               # noqa: E402,F401
import pathway              # noqa: E402,F401
import plasticity           # noqa: E402,F401
import replay               # noqa: E402,F401
import output_language      # noqa: E402,F401
import output_speech        # noqa: E402,F401
import output_audio         # noqa: E402,F401
import output_vision        # noqa: E402,F401

_spec = importlib.util.spec_from_file_location(
    'cmodel', os.path.join(_COMPLETE_DIR, 'model.py'))
_cmodel_raw = importlib.util.module_from_spec(_spec)
sys.modules['cmodel'] = _cmodel_raw
_spec.loader.exec_module(_cmodel_raw)

# 加载完毕：移除兄弟目录，避免污染后续同名模块解析（模块已缓存于 sys.modules）
if _COMPLETE_DIR in sys.path:
    sys.path.remove(_COMPLETE_DIR)

from cmodel import TENNModel  # noqa: E402,F401


class BaseContract:
    """冻结契约：完整模型实例 + 真实状态访问器 + 接入点白名单。"""

    # ---- 已正结果迁移（主链真实运行，非隔离） ----
    MIGRATED_POSITIVE = [
        ('三态神经元 + 电导分流抵消', 'base_memory/LIFNeuron'),
        ('6 层拓扑 + 相关性生长/静默修剪', 'base_memory/NetworkTopology'),
        ('再入融合 + 表征自持 + 事件驱动延迟队列', 'base_memory/SignalFlow'),
        ('四门 + E-I 平衡', 'gating'),
        ('通路竞争 + 量子释放 + 并发仲裁', 'pathway'),
        ('STDP/资格迹/门控固化/稳态缩放', 'plasticity'),
        ('自主重放三条件 + 隔离重激活 + 低倍率巩固', 'replay'),
        ('脉冲群体集群/身份码/跨时间匹配', 'base_memory/RepresentationManager'),
        ('跨模态概念签名/属性/关系/冲突（共现派生）', 'concept'),
        ('WM 槽组真实活性 + 刷新/竞争/遗忘 + 目标维持', 'working_memory'),
        ('推理柱假设-验证-结论 + 子目标递归 + 兜底', 'reasoning'),
        ('五单元注意竞争 + 连续增益', 'attention'),
        ('四路视听说输出执行器', 'output_*'),
    ]

    # ---- 仅隔离成立（受控冲突期验证，未跨任务长程联调） ----
    ISOLATION_ONLY = [
        ('冲突复核/推理修正重放钩子', 'replay.py 的 _recheck_conflict（本工程由 replay_general 接入主链）'),
        ('概念账本重放巩固', 'replay.py _post_episode'),
    ]

    # ---- 每拍 14 相时序（完整模型，冻结） ----
    PHASES = [
        '感知事件形成', '注意竞争', '全模型门控', '内生通路竞争',
        '内生事件合成', '事件注入（门控×通路×注意）', '基座 forward',
        '重放钩子', '概念形成', '工作记忆更新', '推理柱推进',
        '扩展可塑性', '输出执行', '门控指标更新',
    ]

    # ---- 不变量（冻结） ----
    INVARIANTS = [
        '静默 = 三态 QUIET 独立态（泄漏 + 噪声地板继续演化），非清零',
        '囊泡释放概率上下限 [0.05, 0.95]，膜电位驱动，禁止 0/1 锁定',
        '中心权重只由事件能量/身份绑定/局部因果/资格迹/门控/巩固改变',
        '环境反馈 = 二元成败延迟信用，只经资格迹与门控作用已发生事件',
        '统计只在前端编码/输出执行/只读账本；账本由真实脉冲-事件共现派生',
        '主链仅 Python 标准库 + NumPy',
    ]

    def __init__(self, out_dir='outputs', seed=None, core_overrides=None):
        self.model = TENNModel(out_dir=out_dir, seed=seed,
                               core_overrides=core_overrides)
        self.t = 0
        # 通用件接入点白名单（真实状态写入口，全部被下一拍读取）
        self.allowed_writes = {
            'wm_goal': self.model.wm.set_goal,            # 目标进入工作记忆
            'wm_clear_goal': self.model.wm.clear_goal,
            'question_tokens': None,                      # 由 model.last_question_tokens 赋值
            'attention_request': None,                    # 由 model.attention 信号赋值
            'gate_override': self.model.set_gate_override,
            'link_perturb': self.model.perturb_links,
            'replay_request': self.model.replay.request_recall_replay,
            'silence_after': None,
        }

    # ------------------------------------------------------------------ #
    # 真实状态访问器（通用件读取，全部指向冻结实例）
    # ------------------------------------------------------------------ #
    def core(self):
        return self.model.core

    def perception(self):
        return self.model.perception

    def concepts(self):
        return self.model.concept.concepts

    def concept_mgr(self):
        return self.model.concept

    def wm(self):
        return self.model.wm

    def reasoning_engine(self):
        return self.model.reasoning

    def attention_sys(self):
        return self.model.attention

    def gating_sys(self):
        return self.model.gating

    def pathway_sys(self):
        return self.model.pathway

    def plasticity_sys(self):
        return self.model.plasticity

    def replay_sys(self):
        return self.model.replay

    def outputs(self):
        return {'lang': self.model.lang, 'speech': self.model.speech,
                'audio': self.model.audio_out, 'vision': self.model.vision_out}

    def last_conclusion(self):
        return self.model.last_conclusion

    def step(self, t, external):
        """推进冻结闭环一拍（完整模型 14 相）。"""
        self.model.step(t, external)
        self.t = int(t)

    def contract_report(self):
        """契约自检报告（边界如实声明）。"""
        return {
            'migrated_positive': self.MIGRATED_POSITIVE,
            'isolation_only': self.ISOLATION_ONLY,
            'phases': self.PHASES,
            'invariants': self.INVARIANTS,
            'n_concepts': len(self.concepts()),
            'n_clusters': len(self.core().clusters()),
            'n_bindings': len(self.core().bindings()),
        }
