# -*- coding: utf-8 -*-
"""
output_audio.py —— 听觉输出执行器（声音事件 → 节律/音高 → 波形 → WAV）

职责：
    执行出口之三：把结论概念的听觉属性（音高标签、节律起始）组织成声音
    事件序列，显式合成波形（正弦叠加 + 包络）并写 WAV 文件。执行器侧
    DSP，不反向改写中心。

本文件不是什么：
    - 不是中心：只读概念听觉属性，产出音频文件；
    - 不是外部音频模型：合成公式显式写在本文件。

✅ 保留（执行器统计/DSP 允许）
➕ 新增（推导依据：E-02 事件能量与关联度 → 输出音高取概念签名主导标签）
"""

import math
import struct
import wave

import numpy as np


class AudioOutput:
    """听觉出口：概念听觉属性 → 音高/节律 → 波形 → WAV。"""

    def __init__(self, params=None):
        p = {} if params is None else params
        self.sr = int(p.get('audio_out_sr', 8000))          # 采样率 | Hz | 8000
        self.low_freq = float(p.get('audio_low_hz', 300.0)) # 低音频率 | Hz | 300
        self.high_freq = float(p.get('audio_high_hz', 800.0))  # 高音频率 | Hz | 800
        self.tone_dur = float(p.get('audio_tone_dur', 0.4))    # 单音时长 | s | 0.4
        self.gap_dur = float(p.get('audio_gap_dur', 0.15))     # 音间隙 | s | 0.15
        self.last_file = None
        self.last_events = []

    # ------------------------------------------------------------------ #
    def build_events(self, conclusion, concept_mgr):
        """结论概念 → 声音事件序列（音高主导标签 + 节律重复）。"""
        if conclusion is None or conclusion.get('winner') is None:
            return []
        info = concept_mgr.recall(conclusion['winner'])
        if info is None:
            return []
        tag = info.get('attrs', {}).get('audio', 'low')
        freq = self.high_freq if tag == 'high' else self.low_freq
        evs = []
        for k in range(2):                      # 双音节律应答
            onset = k * (self.tone_dur + self.gap_dur)
            evs.append({'onset': onset, 'freq': freq, 'tag': tag, 'dur': self.tone_dur})
        self.last_events = evs
        return evs

    # ------------------------------------------------------------------ #
    def synthesize(self, events, fname):
        """波形合成：正弦叠加 + 指数包络（显式逐采样）→ WAV。"""
        if not events:
            events = [{'onset': 0.0, 'freq': self.low_freq, 'tag': 'low',
                       'dur': self.tone_dur}]
        total = int((max(e['onset'] + e['dur'] for e in events) + 0.1) * self.sr)
        wave_out = np.zeros(total)
        for e in events:
            n = int(e['dur'] * self.sr)
            start = int(e['onset'] * self.sr)
            for i in range(n):
                env = math.exp(-i / (0.35 * self.sr))
                wave_out[start + i] += env * math.sin(
                    2.0 * math.pi * e['freq'] * i / self.sr)
        wave_out = wave_out / (np.max(np.abs(wave_out)) + 1e-9) * 0.8
        pcm = (wave_out * 32767).astype(np.int16)
        with wave.open(fname, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sr)
            wf.writeframes(struct.pack('<%dh' % len(pcm), *pcm))
        self.last_file = fname
        return fname, len(pcm)
