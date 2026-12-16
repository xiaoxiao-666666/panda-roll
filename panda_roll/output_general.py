# -*- coding: utf-8 -*-
"""
output_general.py —— 视听说通用出口（理解/计划/不确定/结果 显式表达）

职责：
    在冻结四路执行器之上加通用表达：语言输出能表达 当前理解 / 计划 /
    不确定性 / 结果（abstain 时输出“我不确定…”而非硬编答案）；视觉输出
    组织对象/空间/场景与状态（未知/遮挡区域显式标记）；听觉/语音沿用
    冻结合成并接通用状态。输出全部来自当前概念、目标、推理证据与元认知
    状态，禁止写死答案。

本文件不是什么：
    - 不是外部教师/TTS：合成与表达规则全部显式；
    - 不是答案打印机：abstain/证据/计划都来自真实状态。

✅ 保留（四路执行器机制）
➕ 新增（推导依据：元认知 abstain 规律 → 语言显式表达不确定；
    G-03 三档决策 → 结果句携带证据与置信）
"""

import os

import numpy as np


class GeneralOutputs:
    """通用出口：真实状态 → 视听说表达（含不确定/计划/证据）。"""

    def __init__(self, contract, params=None):
        self.contract = contract
        p = {} if params is None else params
        self.abstain_text = str(p.get('go_abstain_text', 'I am not sure yet'))
        self.utterances = []
        self.last_vision = None
        self._last_recorded = None      # (结论t, abstain标志)：每次状态只记一条
        self.t = 0

    # ------------------------------------------------------------------ #
    def language(self, t, confidence, plan, meta_states):
        """语言表达：abstain / 结论+证据+置信 / 计划 三支（真实状态组装）。"""
        concl = self.contract.last_conclusion()
        outs = self.contract.outputs()
        abstain = bool(meta_states.get('abstain', False))
        key = (concl.get('t') if concl else None, abstain)
        if key == self._last_recorded:
            return None
        text = None
        if abstain:
            # abstain 优先：即使存在零证据兜底结论也拒答（元认知边界真实生效）
            text = '%s: not enough evidence, I will re-examine' % self.abstain_text
        elif concl is not None:
            base = outs['lang'].assemble(
                t, concl, self.contract.concept_mgr(),
                self.contract.model.last_question_tokens,
                queried_tags=self.contract.model.queried_audio_tags)[0]
            if base:
                ev = concl.get('evidence', {})
                text = ('%s (evidence %.2f vs %.2f, confidence %.2f)'
                        % (base, ev.get('A', 0.0), ev.get('B', 0.0), confidence))
        if text:
            self._last_recorded = key
            self.utterances.append({'t': int(t), 'text': text, 'plan': plan[:2]})
        return text

    def speech(self, tokens):
        return self.contract.outputs()['speech'].synthesize(
            tokens, os.path.join(self.contract.model.out_dir, 'utterance_general.wav'))

    def audio(self):
        concl = self.contract.last_conclusion()
        evs = self.contract.outputs()['audio'].build_events(
            concl, self.contract.concept_mgr())
        return self.contract.outputs()['audio'].synthesize(
            evs, os.path.join(self.contract.model.out_dir, 'reply_general.wav'))

    def vision(self, unknown_sigs=None):
        """视觉场景组织：结论对象渲染 + 未知/遮挡区域显式标记。"""
        concl = self.contract.last_conclusion()
        winners = [concl.get('winner')] if concl and concl.get('winner') is not None else []
        fname = os.path.join(self.contract.model.out_dir, 'scene_general.pgm')
        grid = None
        if winners:
            fname, grid = self.contract.outputs()['vision'].render(
                winners, self.contract.concept_mgr(), fname)
        self.last_vision = {'file': fname,
                            'unknowns': (unknown_sigs or [])[:3]}
        return fname

    def summary(self):
        return {'utterances': self.utterances[-3:],
                'vision': self.last_vision}
