# -*- coding: utf-8 -*-
"""
open_perception.py —— 开放感知（未知/遮挡/新组合/噪声/冲突/缺失，显式未知）

职责：
    在冻结感知层（区域/包络/锚点事件流）之上加开放语义分析：对每一拍
    原始输入与生成事件做未知对象、部分遮挡、新组合、噪声、模态冲突、
    缺失输入的显式标记。分析结果是前端标签账本（open_tags），供概念关系、
    认知地图、内在驱动、元认知读取；中心仍然只消费事件流本身，未知项
    不会被强行归入旧概念（保留 unknown 标签由 concept_relation 建新概念）。

本文件不是什么：
    - 不是中心识别器：不做分类决策，只做可证伪的前端特征标记；
    - 不是把未知硬塞进旧概念：未知 = 显式 unknown 标签。

✅ 保留（L40 负结果：连续值映射失败 → 感知走脉冲事件；本层只加标签）
➕ 新增（推导依据：G-01「身份唯一性校验」规律 → 未知判定用
    签名距离超阈，拒绝强行归并；台账遮挡/噪声类结论 → 遮挡与噪声标签）
"""

import math

import numpy as np


class OpenPerception:
    """开放感知标签层：未知/遮挡/新组合/噪声/冲突/缺失 显式标记。"""

    def __init__(self, perception_layer, params=None):
        self.perc = perception_layer
        p = {} if params is None else params
        self.unknown_dist = float(p.get('op_unknown_dist', 0.55))    # 未知签名距离阈 | 0.55
        self.noise_area_min = float(p.get('op_noise_area', 6.0))     # 噪声区域面积阈 | 像素 | 6
        self.occl_fill_lo = float(p.get('op_occl_fill_lo', 0.45))    # 遮挡填充率下限 | 0.45
        self.combo_dist = int(p.get('op_combo_dist', 8))             # 组合空间判定距离 | 通道 | 8
        self.missing_gap = int(p.get('op_missing_gap', 12))          # 缺失判定间隙 | 步 | 12
        # 几何描述符分箱（前端统计，非对象名标签）：按包围盒填充率
        self.geo_bins = [('pointed', 0.40, 0.62), ('round', 0.62, 0.85),
                         ('square', 0.85, 1.01)]
        self.known_sigs = {}        # 已知签名（含通配模板）→ 类别
        self.sig_counts = {}        # 签名共现计数（模板泛化依据，真实观测）
        self.known_min = int(p.get('op_known_min', 3))      # 签名已知计数 | 3
        self.template_min = int(p.get('op_template_min', 6))  # 类别模板计数 | 6
        self.template_matching = bool(p.get('op_templates', True))  # 类别实例泛化开关
        self.open_tags = []         # 本拍开放标签（账本，供通用件读取）
        self.last_event_step = {m: -10 ** 9 for m in ('vision', 'audio', 'text')}
        self.t = 0

    # ------------------------------------------------------------------ #
    def _geo_of(self, fill, feats=None):
        """几何描述符：开放桶键 g{c}v{v}k{k}（角点档 / 凸度档 / 闭合度档）。

        与 `perception.VisionEncoder._geo_key` 同一口径（必须一致，否则
        `_region_sig` 与 tags 里的 geo 键对不上）。三档规则：
        - c: min(角点数, 12)
        - v: 区域面积/凸包面积 分 4 档（<.52 / <.62 / <.85 / ≥.85）
        - k: 闭合度 4π·area/perim² 分 6 档（<.25/.35/.45/.55/.65/≥.65）
        纯前端几何统计，无对象名标签；feats 缺失时退回旧 fill 分箱（兼容）。
        """
        if feats and 'corner_n' in feats:
            c = max(0, min(int(feats.get('corner_n', 0)), 12))
            conv = float(feats.get('convexity', 1.0))
            circ = float(feats.get('circularity', 0.0))
            v = 0 if conv < 0.52 else (1 if conv < 0.62 else (2 if conv < 0.85 else 3))
            k = 0 if circ < 0.25 else (1 if circ < 0.35 else (2 if circ < 0.45
                                                            else (3 if circ < 0.55
                                                                  else (4 if circ < 0.65 else 5))))
            return 'g%dv%dk%d' % (c, v, k)
        for name, lo, hi in self.geo_bins:
            if lo <= fill < hi:
                return name
        return 'blob'

    # ------------------------------------------------------------------ #
    def register_known_signature(self, sig_key, category):
        """概念关系回填已知签名（未知判定基准）。"""
        self.known_sigs[sig_key] = category

    # ------------------------------------------------------------------ #
    def _region_sig(self, feats, tags):
        """区域签名：几何描述符 + 颜色 + 面积分档（显式构造，无对象名标签）。

        形状与颜色独立通道：geo 分量只来自几何四特征，颜色只进自身分量，
        距离加权 0.6(形)/0.4(色)，颜色永不过权形状。"""
        geo = self._geo_of(feats.get('fill', 0.0), feats)
        color = [t for t in tags if t.startswith('color_')]
        area_bin = int(feats['area'] // 20)
        return ('%s|%s|a%d' % (geo, color[0] if color else '?', area_bin))

    # ---- 旧形状标签 → 几何桶键（legacy 编码对照，供跨层签名比对） ----
    _LEGACY_SHAPE = {'circle': 'g8v3k5', 'triangle': 'g3v3k1', 'quad': 'g4v3k3',
                     'square': 'g4v3k5', 'blob': 'g8v1k2'}

    @staticmethod
    def _parse_shape_key(s):
        """'g8v3k5' → (8,3,5)；旧标签 → legacy 映射；缺失 → None。"""
        if not isinstance(s, str):
            return None
        if s in OpenPerception._LEGACY_SHAPE:
            s = OpenPerception._LEGACY_SHAPE[s]
        try:
            c = int(s[1:s.index('v')])
            v = int(s[s.index('v') + 1:s.index('k')])
            k = int(s[s.index('k') + 1:])
            return (c, v, k)
        except (ValueError, AttributeError, IndexError):
            return None

    @staticmethod
    def _shape_key_dist(ka, kb):
        """形状分量距离（0~1）：角点档为主判据，凸度/闭合度档作次级。

        与概念层 `_shape_same` 同口径：角点差 1 视为同类（距离 0.15），
        凸度/闭合度不同档即视为不同形状（各贡献 0.4）。
        """
        if ka == kb or ka == '*' or kb == '*':
            return 0.0
        va = OpenPerception._parse_shape_key(ka)
        vb = OpenPerception._parse_shape_key(kb)
        if va is None or vb is None:
            return 1.0                       # 不可解析异构标签 → 完全异
        dc = abs(va[0] - vb[0]) / 3.0
        dv = 0.0 if va[1] == vb[1] else 0.4
        dk = 0.0 if va[2] == vb[2] else 0.4
        return min(1.0, 0.2 * dc + dv + dk)

    def _sig_distance(self, key_a, key_b, n_comp=2):
        """签名距离：加权分量比对，'*' 通配距离为 0。

        n_comp=2（模板泛化）：0.6·形状 + 0.4·颜色（形状权重 ≥ 颜色）；
        n_comp=3（全分量）：0.5·形状 + 0.25·颜色 + 0.25·面积
        （面积差单项 0.25 > 未知阈 0.2，保持「面积差异构成未知」固化判据）。"""
        pa = key_a.split('|')
        pb = key_b.split('|')
        d_shape = self._shape_key_dist(pa[0] if pa else '?',
                                       pb[0] if pb else '?')
        d_color = 0.0
        if len(pa) > 1 and len(pb) > 1 and \
                pa[1] != '*' and pb[1] != '*' and pa[1] != pb[1]:
            d_color = 1.0
        if int(n_comp) >= 3:
            d_area = 0.0
            if len(pa) > 2 and len(pb) > 2 and \
                    pa[2] != '*' and pb[2] != '*' and pa[2] != pb[2]:
                d_area = 1.0
            return 0.5 * d_shape + 0.25 * d_color + 0.25 * d_area
        return 0.6 * d_shape + 0.4 * d_color

    @staticmethod
    def _has(x):
        """输入存在判定（numpy 数组/列表/字符串通用，零值保护）。"""
        if x is None:
            return False
        if hasattr(x, '__len__'):
            try:
                return len(x) > 0
            except Exception:
                return True
        return True

    # ------------------------------------------------------------------ #
    def analyze(self, t, external):
        """每拍：原始输入 + 感知事件 → 开放标签账本（显式分步）。"""
        self.t = int(t)
        tags = []
        events = self.perc.step_events
        frame = external.get('vision')
        # (1) 缺失输入：模态长期无事件且无原始信号 → missing 标签
        for mod, key in (('vision', 'vision'), ('audio', 'audio'), ('text', 'text')):
            has = self._has(external.get(key))
            if has:
                self.last_event_step[mod] = self.t
            elif self.t - self.last_event_step[mod] > self.missing_gap:
                tags.append({'kind': 'missing', 'modality': mod, 't': self.t,
                             'intensity': 0.3})
        # (2) 噪声：过小区域（面积低于阈值）
        # (3) 未知：区域签名与已知签名距离超阈
        # (4) 遮挡：填充率异常（低填充 blob）
        # (5) 新组合：同拍多个已知签名空间相邻
        region_evs = [e for e in events if e['modality'] == 'vision']
        sig_keys = []
        for e in region_evs:
            feats = e.get('feats', {})
            if not feats:
                continue
            if feats['area'] < self.noise_area_min:
                tags.append({'kind': 'noise', 'modality': 'vision',
                             'source_id': e['source_id'], 't': self.t, 'intensity': 0.2})
                continue
            key = self._region_sig(feats, e['tags'])
            sig_keys.append((e['channel'], key))
            if feats.get('fill', 1.0) < self.occl_fill_lo and 'blob' in e['tags']:
                tags.append({'kind': 'occluded', 'modality': 'vision',
                             'source_id': e['source_id'], 't': self.t, 'intensity': 0.6})
            # 签名共现计数（真实观测）→ 已知 / 类别模板注册（泛化开关控制）
            self.sig_counts[key] = self.sig_counts.get(key, 0) + 1
            if self.sig_counts[key] >= self.known_min:
                self.known_sigs[key] = 'sig_%s' % key.replace('|', '_')
            if self.template_matching and self.sig_counts[key] >= self.template_min:
                pa = key.split('|')
                self.known_sigs['%s|%s|*' % (pa[0], pa[1])] = 'template_%s_%s' % (pa[0], pa[1])
            # 未知判定：与全部已知签名/类别模板比对（泛化开→2 分量；关→3 分量）
            if self.known_sigs:
                n_comp = 2 if self.template_matching else 3
                thresh = 0.5 if self.template_matching else 0.2
                dists = [self._sig_distance(key, k, n_comp) for k in self.known_sigs]
                unknown = (min(dists) >= thresh) if self.template_matching \
                    else (min(dists) > thresh)
                if unknown:
                    tags.append({'kind': 'unknown', 'modality': 'vision',
                                 'source_id': e['source_id'], 'sig': key,
                                 'geo': key.split('|')[0],
                                 't': self.t, 'intensity': 0.8})
            else:
                tags.append({'kind': 'unknown', 'modality': 'vision',
                             'source_id': e['source_id'], 'sig': key,
                             'geo': key.split('|')[0],
                             't': self.t, 'intensity': 0.5})
        # 音频事件纳入未知判定（#621 模态覆盖补齐）：音高档位签名按观测次数注册
        # 已知；未达已知阈的音档组合打 unknown（音频），喂内生信用 novel 分量。
        # 前端编码层集合判定，不读外部标签、不写权重、不直连判别通路。
        aud_evs = [e for e in events if e['modality'] == 'audio']
        for e in aud_evs:
            pitch = next((x for x in e['tags'] if x in ('low', 'mid', 'high')), None)
            if pitch is None:
                continue
            akey = 'audio|%s' % pitch
            self.sig_counts[akey] = self.sig_counts.get(akey, 0) + 1
            if self.sig_counts[akey] >= self.known_min:
                self.known_sigs[akey] = 'audio_%s' % pitch
            if akey not in self.known_sigs:
                tags.append({'kind': 'unknown', 'modality': 'audio',
                             'source_id': e['source_id'], 'sig': akey,
                             'geo': pitch, 't': self.t, 'intensity': 0.6})
        # (5) 新组合：两个已知签名（或任一未知）空间相邻
        for i in range(len(sig_keys)):
            for j in range(i + 1, len(sig_keys)):
                if abs(sig_keys[i][0] - sig_keys[j][0]) <= self.combo_dist:
                    tags.append({'kind': 'combination', 't': self.t,
                                 'parts': [sig_keys[i][1], sig_keys[j][1]],
                                 'intensity': 0.7})
        # (6) 模态冲突：听觉起始点与视觉遮挡同拍出现
        has_onset = any(e['modality'] == 'audio' and 'onset' in e['tags'] for e in events)
        has_occl = any(t['kind'] == 'occluded' for t in tags)
        if has_onset and has_occl:
            tags.append({'kind': 'modality_conflict', 't': self.t, 'intensity': 0.9})
        self.open_tags = tags
        return tags

    def unknowns(self):
        return [tg for tg in self.open_tags if tg['kind'] == 'unknown']

    def combos(self):
        return [tg for tg in self.open_tags if tg['kind'] == 'combination']

    def conflicts(self):
        return [tg for tg in self.open_tags if tg['kind'] in
                ('modality_conflict', 'conflict')]

    def gaps(self):
        return [tg for tg in self.open_tags if tg['kind'] == 'missing']
