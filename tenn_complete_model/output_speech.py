# -*- coding: utf-8 -*-
"""
output_speech.py —— 语音输出执行器（文本 → 音系序列 → 共振峰合成 → WAV）

职责：
    执行出口之二：把语言输出的句子事件序列转为发声动作（音系表）、音高/
    时长计划，再用显式共振峰合成（每采样点差分方程）生成波形并写 WAV
    文件。全部为执行器侧 DSP，不反向改写中心。

本文件不是什么：
    - 不是外部 TTS：音系表是小型执行器知识，无预训练模型；
    - 不是中心：只读句子 token，产出音频文件。

✅ 保留（执行器统计/DSP 允许；F-05 输出带宽受信用调制）
➕ 新增（推导依据：G-01 身份唯一绑定 → 音系序列按 token 身份查表，
    无训练教师）
"""

import math
import struct
import wave

import numpy as np


class SpeechOutput:
    """语音出口：音系 → 共振峰差分方程合成 → WAV。"""

    def __init__(self, params=None):
        p = {} if params is None else params
        self.sr = int(p.get('speech_sr', 8000))            # 采样率 | Hz | 8000
        self.base_f0 = float(p.get('speech_f0', 120.0))    # 基频 | Hz | 120
        # 音素表：音素 → (时长秒, F1, F2, F3, 浊音)
        self.phonemes = {
            'dh': (0.08, 400, 1600, 2600, True), 'ah': (0.12, 700, 1200, 2500, True),
            'b': (0.06, 300, 1100, 2300, True), 'l': (0.10, 350, 1200, 2600, True),
            'uw': (0.12, 300, 900, 2300, True), 's': (0.10, 400, 1800, 3000, False),
            'k': (0.06, 500, 1600, 2800, False), 'r': (0.08, 500, 1400, 2400, True),
            'ay': (0.14, 600, 1600, 2500, True), 'ih': (0.08, 400, 2000, 2700, True),
            'm': (0.10, 300, 1100, 2500, True), 'ae': (0.12, 800, 1600, 2600, True),
            'ch': (0.08, 500, 2000, 3200, False), 't': (0.06, 500, 1800, 3000, False),
            'ow': (0.12, 500, 1000, 2400, True), 'n': (0.08, 350, 1600, 2600, True),
            'd': (0.06, 400, 1400, 2400, True), 'z': (0.10, 400, 1800, 3000, True),
            'th': (0.08, 400, 1600, 2600, False), 'p': (0.06, 400, 1200, 2400, False),
            'f': (0.10, 400, 1600, 2800, False), 'g': (0.06, 400, 1300, 2500, True),
            'h': (0.08, 400, 1500, 2800, False),
        }
        # 词 → 音素序列（小型执行器词典；未见词按字母查表回退）
        self.word_phonemes = {
            'the': ['dh', 'ah'], 'blue': ['b', 'l', 'uw'], 'red': ['r', 'ae', 'd'],
            'circle': ['s', 'ah', 'r', 'k', 'l'], 'square': ['s', 'k', 'uw', 'ah', 'r'],
            'matches': ['m', 'ae', 'ch', 'ah', 'z'],
            'sound': ['s', 'ow', 'n', 'd'], 'low': ['l', 'ow'], 'high': ['h', 'ay'],
            'tone': ['t', 'ow', 'n'], 'object': ['ah', 'b', 'ch', 'ae', 'k', 't'],
        }
        self.last_file = None
        self.last_seq = []

    # ------------------------------------------------------------------ #
    def _phoneme_seq(self, tokens):
        """文本 token → 音素序列（词典 + 字母查表回退，显式循环）。"""
        seq = []
        for tok in tokens:
            tok = str(tok).lower()
            if tok in self.word_phonemes:
                seq += self.word_phonemes[tok]
            else:
                for ch in tok:
                    if ch in self.phonemes:
                        seq.append(ch)
        return seq

    # ------------------------------------------------------------------ #
    def _resonator(self, x, freq, sr):
        """单共振峰 IIR 差分方程（显式逐采样滤波）。"""
        r = 0.97
        theta = 2.0 * math.pi * freq / sr
        a1 = -2.0 * r * math.cos(theta)
        a2 = r * r
        gain = (1.0 - r) * (1.0 - r)
        out = np.zeros_like(x)
        y1 = 0.0
        y2 = 0.0
        for i in range(len(x)):
            out[i] = gain * x[i] - a1 * y1 - a2 * y2
            y2 = y1
            y1 = out[i]
        return out

    # ------------------------------------------------------------------ #
    def synthesize(self, tokens, fname):
        """语音合成：浊音源 + 三共振峰级联（显式差分方程）→ WAV 文件。"""
        seq = self._phoneme_seq(tokens)
        if not seq:
            seq = ['ah']
        self.last_seq = seq
        total = int(sum(self.phonemes[ph][0] for ph in seq) * self.sr) + self.sr // 10
        wave_out = np.zeros(total)
        pos = 0
        for ph in seq:
            dur, f1, f2, f3, voiced = self.phonemes[ph]
            n = int(dur * self.sr)
            src = np.zeros(n)
            if voiced:
                period = max(2, int(round(self.sr / self.base_f0)))
                for i in range(n):
                    if i % period == 0:
                        src[i] = 1.0
                src = src - 0.3 * np.roll(src, 1)      # 声门波形整形
            else:
                rng = np.random.default_rng(7)
                src = rng.standard_normal(n) * 0.4
            env = np.exp(-np.arange(n) / (0.25 * self.sr))  # 幅度包络
            shaped = self._resonator(self._resonator(self._resonator(src, f1, self.sr),
                                                     f2, self.sr), f3, self.sr)
            wave_out[pos:pos + n] += shaped * env
            pos += n
        wave_out = wave_out / (np.max(np.abs(wave_out)) + 1e-9) * 0.8
        pcm = (wave_out * 32767).astype(np.int16)
        with wave.open(fname, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sr)
            wf.writeframes(struct.pack('<%dh' % len(pcm), *pcm))
        self.last_file = fname
        return fname, len(pcm)
