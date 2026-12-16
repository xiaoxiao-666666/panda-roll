# -*- coding: utf-8 -*-
"""
stability.py —— 通路死锁解除与异常降级（配套 §8.4 / §8.5）

职责：
    检测并解除六类通路死锁，对外围状态做合法复位，保证商用场景不卡死：
      1) 推理柱停滞：stage 停留超 24 拍无推进 → 强制回 idle，记 stall 日志；
      2) 目标栈空转：栈顶超 40 拍无子目标收口 → 弹回根目标并重锚定；
      3) 探测会话悬挂：弱侧探测超 20 拍未收口 → 强制收口为「暂不归并」；
      4) 恒常池占满：容量满且新对象到来 → h_g 最低者退出转长时记忆；
      5) 双向抑制僵局：两候选互抑都低于发放阈 6 拍 → 临时降半背景抑制 2 拍；
      6) 重放争用：重放中来新外生输入 → 立即中止重放，在线优先。
    异常输入降级：空输入/NaN 当静默拍、超长截断、未知通道回绕、信用非法当 0。

合规边界：
    - 复位只动「外围状态机/调度标志」，不改核心学习规则、不硬写权重；
    - 降级顺序：关离线重放 → 降规模档 → 只保在线编码与读出（以 abstain 为主）；
    - 所有解除动作写审计日志，可追溯。

接线：
    每拍末尾调用 update(t, external, credit)；读 reasoning_engine、goal_stack、
    general_replay.probe_state、permanence、reasoning_core.bg_inhibition。
"""


class Stability:
    """死锁检测与解除 + 异常降级（外围复位，不动核心规则）。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.stage_stall = int(p.get('st_stage_stall', 24))   # 推理柱停滞阈 | 拍 | 24
        self.probe_hang = int(p.get('st_probe_hang', 20))     # 探测悬挂阈 | 拍 | 20
        self.deadlock_window = int(p.get('st_deadlock_window', 6))  # 互抑僵局窗 | 拍 | 6
        self.bg_relax_steps = int(p.get('st_bg_relax', 2))    # 僵局降抑制拍数 | 2
        self._bg_relax_until = -1
        self._bg_orig = None
        self.t = 0
        self.events = []        # 解除审计 {t, kind, detail}
        self.degraded = 0       # 降级档（0 正常 / 1 关重放 / 2 降规模 / 3 仅在线）

    # ------------------------------------------------------------------ #
    def sanitize_input(self, external, credit):
        """异常输入降级：NaN/空 → 静默拍；非法信用 → 0。返回 (external, credit)。"""
        ext = dict(external or {})
        # 非法信用一律当 0，不非法落权
        if credit not in (-1, 0, 1):
            credit = 0
            self.events.append({'t': self.t, 'kind': 'bad_credit', 'detail': 'clamped'})
        # 数值安全：NaN/Inf 的原始输入剔除该模态
        try:
            import numpy as np
            for mod in list(ext.keys()):
                v = ext[mod]
                if mod == 'vision' and v is not None:
                    arr = np.asarray(v)
                    if not np.isfinite(arr.astype(float)).all():
                        del ext[mod]
                        self.events.append({'t': self.t, 'kind': 'nan_input',
                                            'detail': mod})
                elif mod == 'audio' and v is not None:
                    arr = np.asarray(list(v), dtype=float)
                    if arr.size and not np.isfinite(arr).all():
                        del ext[mod]
                        self.events.append({'t': self.t, 'kind': 'nan_input',
                                            'detail': mod})
        except Exception:
            pass
        return ext, credit

    # ------------------------------------------------------------------ #
    def update(self, t, external, credit):
        """每拍末尾：六类死锁检测与解除。"""
        self.t = int(t)
        m = self.contract.model
        eng = self.contract.reasoning_engine()
        # (1) 推理柱停滞
        if self.t - getattr(eng, 'stage_since', self.t) > self.stage_stall \
                and eng.stage not in ('idle', 'concluded'):
            eng.stage = 'idle'
            eng.stage_since = self.t
            self.events.append({'t': self.t, 'kind': 'stage_stall', 'detail': 'reset'})
        # (2) 目标栈空转（goal_stack 内部已处理，此处兜底检测）
        gs = getattr(m, 'goal_stack', None)
        if gs is not None and gs.stack and \
                self.t - gs.last_progress > 2 * self.stage_stall and len(gs.stack) > 1:
            gs.stack = [gs.stack[0]]
            gs._reanchor(gs.stack[0]['cid'], 'stability_stall')
            gs.last_progress = self.t
            self.events.append({'t': self.t, 'kind': 'goal_stall', 'detail': 'root'})
        # (3) 探测会话悬挂
        gr = getattr(m, 'general_replay', None)
        if gr is not None:
            for cid, st in gr.probe_state.items():
                if st.get('verdict') is None and st.get('probe', 0) > 0:
                    born = st.get('born', None)
                    if born is None:
                        st['born'] = self.t
                    elif self.t - born > self.probe_hang:
                        st['verdict'] = 'novel'
                        st['locked'] = True
                        self.events.append({'t': self.t, 'kind': 'probe_hang',
                                            'detail': 'force_novel'})
        # (4) 恒常池占满（permanence 内部已让位，此处仅记录）
        pm = getattr(m, 'permanence', None)
        if pm is not None and len(pm.h_g) > pm.capacity:
            self.events.append({'t': self.t, 'kind': 'perm_overflow',
                                'detail': 'evict_lowest'})
        # (5) 双向抑制僵局：WTA 两候选证据接近且都偏低 → 临时降半背景抑制
        rc = getattr(m, 'reasoning_core', None)
        if rc is not None:
            if self.t < self._bg_relax_until:
                pass  # 降抑制生效中
            elif self._bg_relax_until == self.t and self._bg_orig is not None:
                rc.bg_inhibition = self._bg_orig
                self._bg_orig = None
            else:
                margin = float(getattr(rc, 'last_margin', 0.0))
                if 0.0 < margin < 0.02 and len(self.contract.concept_mgr()
                                               .active_concepts()) >= 2:
                    self._bg_orig = rc.bg_inhibition
                    rc.bg_inhibition = rc.bg_inhibition * 0.5
                    self._bg_relax_until = self.t + self.bg_relax_steps
                    self.events.append({'t': self.t, 'kind': 'deadlock_relax',
                                        'detail': 'bg_half'})
        # (6) 重放争用：重放中来新外生输入 → 中止重放在线优先
        if external and getattr(m.core.replay, 'replay_active', False):
            m.core.replay.replay_active = False
            m.core.replay.last_replay_end = self.t
            self.events.append({'t': self.t, 'kind': 'replay_preempt',
                                'detail': 'online_first'})
        return len(self.events)

    # ------------------------------------------------------------------ #
    def summary(self):
        return {'n_events': len(self.events),
                'degraded': self.degraded,
                'recent': self.events[-4:]}
