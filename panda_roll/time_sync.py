# -*- coding: utf-8 -*-
"""
time_sync.py —— 多模态时序对齐缓冲（卡点 8：视听说到达时间差对齐）

职责：
    视觉、听觉、文本编码延迟不同，若各自立即注入核心，到达时间差会超出资格迹
    对齐窗，导致同一对象的三模态证据绑不到一起。本件在每拍注入前加一道对齐
    缓冲：把 T_sync 拍窗内到达的多模态输入暂存，到同一窗末才合并放行，使同窗
    的三模态事件在同一拍成组到达核心，共现判定窗（±lag）必然覆盖彼此。

    迟到超过 2·T_sync 的输入打 late 标记：只更新证据、不参与本次绑定，避免
    迟到事件把两个不同对象误绑。

合规边界：
    - 纯外围输入调度，不碰核心动力学；对齐的是「何时放行输入」，不是改表征；
    - 不丢证据：被缓冲的输入最终都会放行（合并帧取并集、音频段拼接、文本合并）；
    - 对齐窗与概念共现 lag 取一致（默认都 = T_sync），保证同窗即同迹窗。

接线：
    候选 model.step 在调用 contract.step 前，把 external 交给 align(t, external)，
    用返回值作为本拍真正注入的输入（可能为空 dict = 本拍静默等待窗末）。
"""


class TimeSync:
    """模态对齐缓冲：T_sync 窗合并放行 + 迟到打 late。"""

    def __init__(self, params=None):
        p = {} if params is None else params
        self.t_sync = int(p.get('ts_window', 4))       # 对齐窗宽 | 拍 | 4
        self.late_after = int(p.get('ts_late_after', 2))  # 迟到阈（窗宽的倍数） | 2
        self.buf = []          # 窗内缓冲 [(t_emit, external)]
        self.last_flush = -1   # 上次放行拍
        self.t = 0

    # ------------------------------------------------------------------ #
    def _merge(self, items):
        """把窗内多拍输入合并成一拍：视觉帧取逐像素并集（后到非零覆盖），
        音频段按到达顺序拼接，文本合并为空格连接。返回合并后的 external。"""
        merged = {}
        texts = []
        for _t, ext in items:
            for mod, val in ext.items():
                if mod == 'vision':
                    import numpy as np
                    if mod not in merged:
                        merged[mod] = np.array(val, copy=True)
                    else:
                        cur = merged[mod]
                        new = np.array(val)
                        mask = new != 0
                        cur[mask] = new[mask]
                        merged[mod] = cur
                elif mod == 'audio':
                    merged.setdefault(mod, [])
                    merged[mod] = merged[mod] + list(val)
                elif mod == 'text':
                    texts.append(str(val))
        if texts:
            merged['text'] = ' '.join(texts)
        return merged

    # ------------------------------------------------------------------ #
    def align(self, t, external):
        """每拍调用。返回本拍应注入核心的 external（空 dict 表示本拍静默等待）。

        规则：
          - 有输入则进缓冲，记录到达拍 t_emit；
          - 到窗末（t 是 T_sync 的整数倍边界）或距上次放行已满 T_sync 拍 → 合并放行；
          - 迟到超过 late_after·T_sync 的缓冲项打 late 标记后单独放行（不参与合并绑定）。
        """
        self.t = int(t)
        ext = {k: v for k, v in dict(external or {}).items() if v is not None}
        # 本拍是否有任何模态输入（numpy 视觉帧不能用 bool(v)，按键存在与非空判定）
        has_input = False
        for v in ext.values():
            if isinstance(v, (list, tuple)) and len(v) == 0:
                continue
            has_input = True
            break
        if has_input:
            self.buf.append((self.t, ext))
        # 是否到放行点：窗边界，或缓冲已攒满一个窗宽
        due_window = (self.t % self.t_sync == 0)
        due_full = (self.last_flush >= 0 and
                    self.t - self.last_flush >= self.t_sync and self.buf)
        if not self.buf:
            return {}
        if not (due_window or due_full):
            return {}
        # 拆分：迟到的单独放行（打 late），其余的合并放行
        late_cut = self.t - self.late_after * self.t_sync
        normal = [(te, e) for te, e in self.buf if te >= late_cut]
        late = [(te, e) for te, e in self.buf if te < late_cut]
        self.buf = []
        out = {}
        if normal:
            out = self._merge(normal)
        if late:
            # 迟到证据：合并后打 late 标记，仅更新证据不参与本次绑定
            late_merged = self._merge(late)
            for mod, val in late_merged.items():
                out.setdefault(mod, val)
            out['_late'] = True
        self.last_flush = self.t
        return out

    # ------------------------------------------------------------------ #
    def flush(self):
        """强制放行缓冲（课程阶段末/收尾用），返回合并输入。"""
        if not self.buf:
            return {}
        out = self._merge(self.buf)
        self.buf = []
        self.last_flush = self.t
        return out

    def summary(self):
        return {'t_sync': self.t_sync, 'buffered': len(self.buf),
                'last_flush': self.last_flush}
