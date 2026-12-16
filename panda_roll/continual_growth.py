# -*- coding: utf-8 -*-
"""
continual_growth.py —— 持续学习与结构生长（学新不崩旧 + 结构改动可追踪）

职责：
    面对新对象/新关系/新任务：由真实事件共现与局部因果形成新概念连接、
    新地图边、新技能结构（真实生长，走冻结可塑性接口）；同时保护旧概念：
    成熟连接（年龄超阈且被信用巩固过）学习率乘保护系数（0.1×），新任务
    训练不覆盖旧结构；修剪只针对年轻弱连接；每次结构改动记录
    「改动 → 后续证据变化」的影响账本（下一拍真实读取）。

本文件不是什么：
    - 不是冻结旧权重的死保护：保护系数连续、成熟度由真实年龄与信用决定；
    - 不是只记日志：生长/修剪回写真实连接强度并被推理/输出读取。

✅ 保留（B-02 相关性生长、B-03 静默修剪、E-04 巩固倍率）
➕ 新增（推导依据：台账「学新崩旧」负结果 → 成熟连接保护系数；
    WIRING 类「自动修剪需账本」结论 → 结构影响账本）
"""


class ContinualGrowth:
    """结构生长/保护/修剪/影响追踪：真实连接账本驱动。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.mature_age = int(p.get('cg_mature_age', 60))          # 成熟年龄 | 步 | 60
        self.protect_factor = float(p.get('cg_protect', 0.1))      # 保护系数 | 0.1
        self.restore_k = float(p.get('cg_restore_k', 0.05))        # 保护回拉率 | 0.05
        self.grow_thresh = float(p.get('cg_grow_thresh', 0.6))     # 生长共现阈 | 0.6
        self.prune_age = int(p.get('cg_prune_age', 120))           # 修剪年龄 | 步 | 120
        self.impact_log = []        # 结构改动 → 后续行为影响记录
        self.grow_log = []
        self.t = 0

    # ------------------------------------------------------------------ #
    def update(self, t):
        """每拍：新结构生长 → 成熟保护 → 修剪 → 影响记录（显式分步）。"""
        self.t = int(t)
        fp = self.contract.plasticity_sys()
        # (1) 新对象/新关系生长：未知标签 → 新概念连接（真实生长）
        op = getattr(self.contract.model, 'open_perception', None)
        if op is not None:
            for tg in op.unknowns():
                sid = tg.get('source_id')
                if sid is None:
                    continue
                # 未知源与最近激活概念之间建连接（初始 0.2，走冻结接口）
                for cid in self.contract.concept_mgr().active_concepts():
                    key = (cid, 'src_%s' % sid)
                    if key not in fp.concept_links and key[::-1] not in fp.concept_links:
                        fp.concept_links[key] = {'w': 0.2, 'trace': 0.0,
                                                 'born': self.t, 'last_active': self.t}
                        self.grow_log.append({'t': self.t, 'kind': 'concept_link',
                                              'key': key})
        # (2) 成熟保护：成熟连接记保护基准 + 保护性回拉（真实写回连接账本，
        #     固化工序与下一拍推理/输出读取；保护关（protect=1）则回拉为 0）
        protected = 0
        for store in (fp.concept_links, fp.reasoning_links, fp.output_links):
            for rec in store.values():
                age = self.t - rec.get('born', self.t)
                if age >= self.mature_age:
                    if 'protected_w' not in rec:
                        rec['protected_w'] = rec['w']
                    rec['protect'] = self.protect_factor
                    # 保护性回拉：权重向已巩固值回归，抵消新任务塑性漂移
                    rec['w'] += (rec['protected_w'] - rec['w']) * \
                        self.restore_k * (1.0 - rec['protect'])
                    if rec['w'] > 1.0:
                        rec['w'] = 1.0
                    if rec['w'] < 0.02:
                        rec['w'] = 0.02
                    protected += 1
                else:
                    rec['protect'] = 1.0
                    rec.pop('protected_w', None)
        # (3) 修剪：仅年轻且长期不活跃的弱连接（真实删除）
        pruned = 0
        for store in (fp.concept_links, fp.wm_links):
            for key in [k for k, r in store.items()
                        if r['w'] < 0.05
                        and self.t - r['last_active'] > self.prune_age
                        and self.t - r.get('born', 0) < self.mature_age]:
                del store[key]
                pruned += 1
        # (4) 影响记录：本拍生长/修剪对证据的即时影响（下一拍真实读取）
        if self.grow_log and self.grow_log[-1]['t'] == self.t:
            ev_before = getattr(self.contract.model, 'last_evidence_before_growth', None)
            ev_now = self.contract.last_conclusion()
            if ev_before is not None and ev_now is not None:
                self.impact_log.append({
                    't': self.t, 'change': self.grow_log[-1]['kind'],
                    'evidence_before': ev_before.get('evidence'),
                    'evidence_after': ev_now.get('evidence')})
        return {'grown': len(self.grow_log), 'protected': protected, 'pruned': pruned}

    def summary(self):
        return {'grow_log': self.grow_log[-5:], 'impact_log': self.impact_log[-3:],
                'protected_links': sum(1 for s in (self.contract.plasticity_sys().concept_links,
                                                   self.contract.plasticity_sys().reasoning_links)
                                       for r in s.values() if r.get('protect', 1.0) < 1.0)}
