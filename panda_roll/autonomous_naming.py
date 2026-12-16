# -*- coding: utf-8 -*-
"""autonomous_naming.py —— 自主命名回路（自主组合概念学习增强，默认关闭）。

能力边界（实测 #642/#645/#648 定锤）：TENN 概念形成是"感知共现 + 语言锚定"双驱动。
感知上可区分的对象（新神经元簇）可自主形成；感知上与已有对象部分重叠的"已知特征
新组合"（如学会蓝圆/红方后再遇红圆）因无新神经元、共现被已有簇吸收，纯感知无法独立。
教师文本命名可提供身份锚点使其独立（命名无信用即充分）。本模块把"外部教师命名"
替换为"模型自主命名"：检测到当前视觉签名组合与所有已有概念互斥（新组合）并持续
激活后，自主生成内部身份标签注入 text 模态，复用同一命名锚定通路，使组合概念在
无外部教学下独立。

合规：命名文本仅作身份锚点（与外部命名同通路），不写突触权重、不作统计标签回灌、
不动核心动力学；默认 enabled=False，不影响既有课程；已知边界——对"连续多个组合
概念"的承载受命名/表征通路限制（见台账残留卡点）。
"""
import os, sys


class AutonomousNaming:
    """自主命名：新组合持续激活 → 自主生成身份标签 → 命名锚定独立概念。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.enabled = bool(p.get('autoname_enabled', False))  # 默认关，可开
        self.delay = int(p.get('autoname_delay', 12))          # 新组合持续激活拍数后才命名
        self.interval = int(p.get('autoname_interval', 6))     # 命名间隔拍
        self.combo = None          # 当前跟踪的新组合签名
        self.run = 0               # 该组合连续激活拍数
        self.named = set()         # 已自主命名过的组合（避免重复）
        self.log = []              # 自主命名账本（只读）
        self._enc = None           # 前端分类器（懒加载，无状态）

    def _encoder(self):
        if self._enc is None:
            base = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                '..', 'tenn_complete_model'))
            if base not in sys.path:
                sys.path.append(base)
            from perception import VisionEncoder
            self._enc = VisionEncoder({})
        return self._enc

    def _sig_of(self, frame):
        """当前帧的单对象视觉签名 (shape, color)；多区域/空帧返回 None。"""
        try:
            rs = self._encoder()._regions(frame)
            if len(rs) != 1:
                return None
            f = self._encoder()._region_features(rs[0])
            col = int(frame[rs[0][0][0], rs[0][0][1]])
            return (f['shape'], 'color_%d' % col)
        except Exception:
            return None

    def _known_sigs(self):
        return {(oc['attrs'].get('vision_shape'), oc['attrs'].get('vision_color'))
                for oc in self.contract.concepts().values()}

    def before_step(self, t, ext):
        """contract.step 前调用：无外部 text 且为新组合时注入自主命名。"""
        if not self.enabled or 'text' in ext or 'vision' not in ext:
            return ext
        sig = self._sig_of(ext['vision'])
        if sig is None:
            return ext
        if sig in self._known_sigs():
            # 已独立成概念：停止跟踪与命名（有限探测收口）
            self.combo, self.run = None, 0
            return ext
        # 新组合（未独立）：累计连续激活拍数
        if self.combo == sig:
            self.run += 1
        else:
            self.combo, self.run = sig, 1
        # 持续激活达 delay 后按 interval 反复命名，直到独立（多次共现压实，非一次）
        if self.run >= self.delay and (self.run - self.delay) % self.interval == 0:
            ext['text'] = 'this is the %s_%s' % (sig[0], sig[1])
            self.named.add(sig)
            self.log.append({'t': int(t), 'sig': sig, 'text': ext['text']})
        return ext

    def summary(self):
        return {'enabled': self.enabled, 'autonamed': sorted(self.named),
                'log_len': len(self.log)}
