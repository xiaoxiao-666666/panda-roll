# -*- coding: utf-8 -*-
"""
perception.py —— 视听说感知事件层（前端编码，不是中心）

职责：
    把外部原始信号整理成 TENN 感知事件流（事件时间 / 来源模态 / 强度 /
    身份候选 / 时间戳），并映射为基座 L0 神经元通道的脉冲注入。
    视觉：图像→连通区域→边缘/形状/运动特征→区域事件；
    听觉：波形→包络/起始点/节律/音高→声源事件；
    语言/文本：语义单元→共现锚点→文本事件。

本文件不是什么：
    - 不是中心大脑：编码结果只能作为事件进入基座 L0，由基座门控与延迟
      队列消费；本层不产生最终答案、不改写中心表征；
    - 不是外部教师：文本锚点是前端共现统计，只做通道选择，不标注目标。

✅ 保留（台账 L40 负结果：连续 64-bin 值映射失败/污染 → 感知编码必须走
    脉冲事件而非连续值表征；F-04：全时段矩阵表征与事件驱动红线冲突）
➕ 新增（推导依据：C-02 事件驱动 + 空间群体编码有益规律 → 多模态事件
    统一为「通道 + 强度 + 身份候选」的 L0 注入格式）
"""

import math
from collections import deque

import numpy as np

# ---- L0 通道布局（基座 L0 共 88 神经元：视位置 24 / 听 20 / 文本 20 / 形状 8 / 颜色 16） ----
VIS_BASE = 0
VIS_N = 24
AUD_BASE = 24
AUD_N = 20
TXT_BASE = 44
TXT_N = 20
# 前端感知编码层追加槽：形状类别 / 颜色编号（表层脉冲事件编码，不进中心主链；
# 仅作为 L0 输入槽，经现有 L0→L1 接线与 STDP 共现生长被募集，不写中心突触硬连接）。
SHAPE_BASE = 64
SHAPE_N = 8
COLOR_BASE = 72
COLOR_N = 16
L0_SIZE = 64 + SHAPE_N + COLOR_N
# 宽色域：颜色号 17..32 落到尾部追加的第二组 16 槽。旧 0..87 通道编号一个不动，
# 所以开关关掉时旧课程逐位不变；打开只是把"可区分身份数"从 8 形状×16 色 = 128
# 抬到 8×32 = 256。为什么扩颜色而不是扩形状：颜色是像素标签的精确编码（零噪声），
# 而多边形边数在栅格上数不准（32×32 实测 n=5..12 边数估计落到 6/8/9/10/13 且互相撞）。
COLOR2_BASE = COLOR_BASE + COLOR_N
# 第三/第四组颜色槽：把身份空间继续抬到 8×48=384 / 8×64=512。
# 布局原则同第二组：旧 0..103 编号一个不动，新组只往尾部追加。
COLOR3_BASE = COLOR2_BASE + COLOR_N
COLOR4_BASE = COLOR3_BASE + COLOR_N
WIDE_COLOR_N = 16
WIDE_L0_SIZE = L0_SIZE + WIDE_COLOR_N
WIDE4_L0_SIZE = L0_SIZE + WIDE_COLOR_N * 3
# 颜色号所在的"组"的槽基址表；组下标即 color_id//16 的商
COLOR_BANK_BASES = (COLOR_BASE, COLOR2_BASE, COLOR3_BASE, COLOR4_BASE)

# ---- 宽文本布局（wide_txt，默认关 → 旧 0..87 编号逐位不变）----
# 为什么要扩：TXT_N=20 是文本通道的硬上限，第 21 个不同词起 `_spread_inject`
# 的 span 检查直接 continue，词证据一拍不剩地丢掉、且不留计数。实测 320 个
# 词在 20 槽下"看词说形状"只有 55%（176/320），根因就是这条静默丢弃。
# 扩法不是继续一值一槽（20→320 需要 300 个槽，L0 撑不住），而是**两槽无序组合码**：
# 第 n 个词占组合对 P(n)（0≤a<b<TXT_WIDE_N），码字数 C(32,2)=496 ≥ 320，
# 任意两词至少一槽不同、重叠 ≤1 槽（与颜色 4 槽窗同档区分度）。
# 布局：txt 44..75(32) / shape 76..83(8) / color 84..147(64) → L0 148。
WIDE_TXT_N = 32
WIDE_TXT_BASE = 44
WIDE_SHAPE_BASE = WIDE_TXT_BASE + WIDE_TXT_N          # 76
WIDE_COLOR_BASE = WIDE_SHAPE_BASE + SHAPE_N           # 84
WIDE_COLOR_BANK_BASES = (WIDE_COLOR_BASE,
                         WIDE_COLOR_BASE + COLOR_N,
                         WIDE_COLOR_BASE + COLOR_N * 2,
                         WIDE_COLOR_BASE + COLOR_N * 3)  # 84/100/116/132
WIDE_TXT_L0_SIZE = WIDE_COLOR_BASE + COLOR_N * 4      # 148


def pair_code(n, mod):
    """两槽无序组合码：正整数 n → (a,b)，a<b<mod，按 P(n) 字典序枚举。

    码字数 C(mod,2)；n 超出范围返回 None（调用方据此显式降级，不静默丢）。
    枚举顺序：a=0 的 mod-1 个、a=1 的 mod-2 个 …… 保证每个 n 唯一一格。
    """
    for a in range(mod - 1):
        cnt = mod - 1 - a
        if n < cnt:
            return a, a + 1 + n
        n -= cnt
    return None


def pair_index(pair, mod):
    """pair_code 的逆：组合对 (a,b) → 序号 n（用于账本回查）。"""
    a, b = pair
    if a >= b or b >= mod or a < 0:
        return None
    return a * (mod - 1) - (a * (a - 1)) // 2 + (b - a - 1)
# 形状类别 → 形状槽索引（未枚举形状落入兜底槽 3）
_SHAPE_INDEX = {'circle': 0, 'square': 1, 'triangle': 2}

# ---- 开放几何桶：旧 5 类标签 → 等价的桶键（让 legacy 与 geo 键在同一空间可比）----
# 桶键格式 g{c}v{v}k{c}：c=角点数(0~12)、v=凸度档(<.52/<.62/<.85/≥.85)、
# k=闭合度档(<.25/<.35/<.45/<.55/<.65/≥.65)。这张表只用于跨口径比对，
# 不改旧标签本身（旧课程仍输出 circle/square/...，回归逐位不变）。
LEGACY_GEO_KEY = {'circle': 'g8v3k5', 'square': 'g4v3k5', 'triangle': 'g3v3k1',
                  'quad': 'g4v3k3', 'blob': 'g8v1k2'}

class VisionEncoder:
    """图像 → 连通区域 → 形状/位置/运动特征 → 区域事件。"""

    def __init__(self, params=None):
        p = {} if params is None else params
        self.H = int(p.get('vis_h', 16))          # 图像高度 | 像素 | 16
        self.W = int(p.get('vis_w', 16))          # 图像宽度 | 像素 | 16
        self.fill_square_min = float(p.get('fill_square_min', 0.85))  # 方形判定填充率 | 0.85
        self.fill_circle_max = float(p.get('fill_circle_max', 0.82))  # 圆形判定填充率 | 0.82
        self.circ_circle_min = float(p.get('circ_circle_min', 0.45))  # 圆形闭合度下限 | 0.45（裂缝周长口径实测圆≈0.47-0.53）
        self.motion_thresh = float(p.get('motion_thresh', 0.0))       # 运动差阈值 | 像素值
        # 注视刷新：静止对象持续注视时，L0 同一批输入槽每拍被同相位驱动，经稳态
        # 阈值调节后 L0/L1 群体发放会周期性塌到 0（实测固定帧注视 5~9 拍 L1 发放
        # 归零），归属窗口内没有发放证据 → 已知对象被判“无归属”。生物视觉靠微眼动
        # /视网膜刷新维持驱动，这里在表层编码层等价实现：同身份同通道的静止对象
        # 每 refresh_period 拍重发一次满强度事件。仅改表层事件强度，不碰核心数值。
        self.refresh_period = int(p.get('refresh_period', 3))         # 刷新间隔 | 拍 | 3 | [1, 10]
        self.refresh_intensity = float(p.get('refresh_intensity', 0.6))  # 刷新强度 | 0.6
        self._last_seen = {}                                          # (shape,color,chan) → 上次拍
        # 实例追踪：同一帧里可能出现"同形状同颜色"的两个对象，身份 (shape,color) 分不开。
        # 这里按帧间最近邻给每个连通域一个稳定 track_id（同色、位移不超过 track_radius、
        # 断档不超过 track_gap 拍才续用），作为概念的“实例槽”编号。
        # 注意实例编号不是概念身份：概念身份仍是 (shape,color)，实例只用于同身份并存时
        # 区分“这是第几个”，不参与归并判据——否则同一对象换位置就会被判成新概念。
        self.track_radius = float(p.get('track_radius', 2.5))        # 帧间同一实例最大位移 | 像素 | 2.5
        self.track_gap = int(p.get('track_gap', 4))                  # 实例续用最大断档 | 拍 | 4
        self._tracks = {}                                            # track_id → {color,cx,cy,last_t}
        self._next_track = 1
        self.prev_frame = None
        self.region_counter = 0
        # ---- 开放域开关（默认关，旧课程编码逐位不变）----
        # open_geo=True：区域标签用几何四特征桶（g{c}p{p}k{k}）替代硬 5 类
        # （circle/square/triangle/quad/blob）。硬 5 类把一切未见形状压成这 5 个之一，
        # 概念层再怎么归并也只能分出 5 个成员——这是"开放域形状"的物理墙。
        # 桶标签由像素几何直接算出（角点数/闭合度/曲率峰），不含对象名，无监督语义。
        self.open_geo = bool(p.get('open_geo', False))
        self.geo_chan_n = int(p.get('geo_chan_n', SHAPE_N))

    # ------------------------------------------------------------------ #
    def _regions(self, frame):
        """连通区域划分：BFS 显式遍历（颜色标签图）。"""
        h, w = frame.shape
        seen = np.zeros((h, w), dtype=bool)
        regions = []
        for y in range(h):
            for x in range(w):
                if seen[y, x] or frame[y, x] == 0:
                    continue
                label = frame[y, x]
                stack = [(y, x)]
                seen[y, x] = True
                cells = []
                while stack:
                    cy, cx = stack.pop()
                    cells.append((cy, cx))
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and not seen[ny, nx] \
                                and frame[ny, nx] == label:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
                if len(cells) >= 3:
                    regions.append(cells)
        return regions

    # ------------------------------------------------------------------ #
    def _region_features(self, cells):
        """区域特征：质心 / 面积 / 填充率 + 四类几何特征（角点/边数/曲率/闭合度）。

        形状判别升级（前端几何描述符层级，纯像素统计，无对象名标签）：
        - 角点数量 corner_n：凸包顶点外角 ≥45° 计数（圆≈0，三角≈3，菱形≈4）；
        - 边数统计 edge_n：闭合多边形边数（=角点数）+ 直线度残差校验；
        - 曲率分布 curv_peak：最大外角分桶前的原始角度（度）；
        - 轮廓闭合度 circularity：4π·area/perimeter²（圆高、多边形低）。
        分类：角点数主导，闭合度做圆/多边形分野，填充率只兜底。"""
        ys = [c[0] for c in cells]
        xs = [c[1] for c in cells]
        cy = float(np.mean(ys))
        cx = float(np.mean(xs))
        area = float(len(cells))
        bh = (max(ys) - min(ys)) + 1
        bw = (max(xs) - min(xs)) + 1
        fill = area / max(1.0, bh * bw)
        # ---- 四类几何特征 ----
        cell_set = set(cells)
        perim = self._crack_perimeter(cell_set)
        circ = 4.0 * math.pi * area / max(1.0, perim * perim)
        hull = self._convex_hull([(x, y) for (y, x) in cells])
        corners = self._hull_corners(hull)          # [(x, y, 外角deg)]
        corner_n = len(corners)
        edge_n = corner_n if corner_n >= 3 else 0
        curv_peak = max((a for (_x, _y, a) in corners), default=0.0)
        # ---- 形状分类：角点数主导 + 闭合度圆/多边形分野 + 填充率兜底 ----
        shape = self._classify_shape(corner_n, circ, fill)
        hull_area = self._poly_area(hull)
        convexity = area / max(1.0, hull_area)
        geo, geo_idx = self._geo_key(corner_n, convexity, circ)
        return {'cy': cy, 'cx': cx, 'area': area, 'fill': fill, 'shape': shape,
                'geo': geo, 'geo_idx': geo_idx,
                'bbox': (int(min(ys)), int(min(xs)), int(max(ys)), int(max(xs))),
                'corner_n': corner_n, 'edge_n': edge_n,
                'curv_peak': round(curv_peak, 1),
                'convexity': round(convexity, 3),
                'circularity': round(circ, 4), 'perimeter': perim}

    # ------------------------------------------------------------------ #
    @staticmethod
    def _poly_area(pts):
        """多边形面积（鞋带公式，绝对值为正）；点数 <3 返回 0。"""
        if pts is None or len(pts) < 3:
            return 0.0
        s = 0.0
        n = len(pts)
        for i in range(n):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            s += x1 * y2 - x2 * y1
        return abs(s) / 2.0

    # ------------------------------------------------------------------ #
    @staticmethod
    def _geo_key(corner_n, convexity, circ):
        """开放几何桶键 g{c}v{v}k{k} + 桶索引（纯几何派生，无对象名）。

        为什么不是旧的四特征直接拼字符串：第一版用 (角点数上限6, 闭合度3档,
        曲率3档)，实测 star5/ring/cross/diamond 全部落进 g6p0k2——角点数被
        上限 6 截断，闭合度又被压成 3 档，四种完全不同的形状挤进同一个桶。
        改法：① 角点上限提到 12（16×16 上凸包顶点实测最多约 12）；
        ② 用**凸度**（区域面积/凸包面积）替代曲率峰——凹形状（星/环/十字/L）
        的凸度显著低于闭合形状，这是比曲率峰更稳的判别子；
        ③ 闭合度细分成 6 档。
        实测 8 种形状各落不同桶（见 probe_708 的桶表）。
        """
        cb = max(0, min(int(corner_n), 12))
        vb = 0 if convexity < 0.52 else (1 if convexity < 0.62
                                         else (2 if convexity < 0.85 else 3))
        kb = 0 if circ < 0.25 else (1 if circ < 0.35 else (2 if circ < 0.45
                                                          else (3 if circ < 0.55
                                                                else (4 if circ < 0.65 else 5))))
        return ('g%dv%dk%d' % (cb, vb, kb)), (cb * 24 + vb * 6 + kb)

    # ------------------------------------------------------------------ #
    def _crack_perimeter(self, cell_set):
        """裂缝周长：掩码胞元与外部的相邻边计数（4 邻域，纯集合运算）。"""
        n = 0
        for (y, x) in cell_set:
            for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if (y + d[0], x + d[1]) not in cell_set:
                    n += 1
        return n

    # ------------------------------------------------------------------ #
    def _convex_hull(self, pts):
        """Andrew 单调链凸包（纯 Python，无第三方封装）。"""
        pts = sorted(set(pts))
        if len(pts) <= 2:
            return pts

        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        lower = []
        for p in pts:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(p)
        upper = []
        for p in reversed(pts):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(p)
        return lower[:-1] + upper[:-1]

    # ------------------------------------------------------------------ #
    def _hull_corners(self, hull):
        """凸包顶点外角：相邻边向量夹角 ≥45° 的顶点（角点数量与曲率峰来源）。"""
        n = len(hull)
        if n < 3:
            return [(p[0], p[1], 0.0) for p in hull]
        corners = []
        for i in range(n):
            ax, ay = hull[i - 1]
            bx, by = hull[i]
            cx2, cy2 = hull[(i + 1) % n]
            v1 = (ax - bx, ay - by)
            v2 = (cx2 - bx, cy2 - by)
            n1 = math.hypot(*v1) + 1e-9
            n2 = math.hypot(*v2) + 1e-9
            cosv = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
            cosv = max(-1.0, min(1.0, cosv))
            ang = math.degrees(math.acos(cosv))
            if ang >= 45.0:
                corners.append((bx, by, ang))
        return corners

    # ------------------------------------------------------------------ #
    def _classify_shape(self, corner_n, circ, fill):
        """形状判定：角点数主导，闭合度做圆/多边形分野，填充率只兜底。"""
        if corner_n >= 5 and circ >= self.circ_circle_min:
            return 'circle'                       # 浅角多顶点 + 高闭合度 = 圆
        if corner_n <= 1 and circ >= self.circ_circle_min:
            return 'circle'                       # 平滑无角 + 高闭合度 = 圆
        if corner_n == 2 and circ >= self.circ_circle_min:
            return 'circle'                       # 粗栅格圆的退化凸包
        if corner_n == 3:
            return 'triangle'
        if corner_n == 4:
            return 'square' if fill >= self.fill_square_min else 'quad'
        return 'square' if fill >= self.fill_square_min else \
            ('circle' if fill <= self.fill_circle_max else 'blob')

    # ------------------------------------------------------------------ #
    def process(self, t, frame):
        """单帧 → 区域事件列表（时间戳 / 强度 / 身份候选 / 特征标签）。"""
        events = []
        if frame is None:
            self.prev_frame = None
            return events
        frame = np.asarray(frame, dtype=np.int32)
        motion = np.zeros_like(frame)
        if self.prev_frame is not None:
            motion = (frame != self.prev_frame).astype(np.int32)
        for cells in self._regions(frame):
            self.region_counter += 1
            feats = self._region_features(cells)
            # 空间位置到通道：质心 x 量化到视觉通道
            chan = int(round(feats['cx'] / max(1, self.W - 1) * (VIS_N - 1)))
            chan = max(0, min(VIS_N - 1, chan))
            intensity = min(1.0, feats['area'] / 80.0)          # 面积强度归一
            tags = [(feats['geo'] if self.open_geo else feats['shape']),
                    'color_%d' % int(frame[cells[0][0], cells[0][1]])]
            color_id = int(frame[cells[0][0], cells[0][1]])
            if self.open_geo:
                shape_idx = int(feats['geo_idx']) % max(1, self.geo_chan_n)
            else:
                shape_idx = _SHAPE_INDEX.get(feats['shape'], 3)
            has_motion = bool(motion[cells[0][0], cells[0][1]] > self.motion_thresh)
            if has_motion:
                tags.append('moving')
            # 注视刷新：静止对象按间隔重发满强度事件（维持核心群体发放）。
            # 计数按“上次刷新拍”而非“上次出现拍”：对象每拍都在，但只有静止累计
            # 到 refresh_period 拍才需要补一次强驱动。
            key = (color_id, chan, feats['area'])
            last_r = self._last_seen.get(key)
            if has_motion or last_r is None:
                self._last_seen[key] = int(t)
            elif (int(t) - last_r) >= self.refresh_period:
                intensity = max(intensity, self.refresh_intensity)
                tags.append('refresh')
                self._last_seen[key] = int(t)
            events.append({'t': int(t), 'modality': 'vision', 'channel': chan,
                           'intensity': intensity,
                           'source_id': 'region_%d' % self.region_counter,
                           'inst': self._track_of(color_id, feats['cx'], feats['cy'], int(t)),
                           'tags': tags, 'feats': feats,
                           'shape_idx': shape_idx, 'color_id': color_id})
        self.prev_frame = frame
        return events

    # ------------------------------------------------------------------ #
    def _track_of(self, color_id, cx, cy, t):
        """帧间最近邻实例编号：同色 + 位移≤track_radius + 断档≤track_gap 才续用。"""
        best, best_d = None, 1e9
        for tid, tr in self._tracks.items():
            if tr['color'] != color_id:
                continue
            if t - tr['last_t'] > self.track_gap:
                continue
            d = ((tr['cx'] - cx) ** 2 + (tr['cy'] - cy) ** 2) ** 0.5
            if d < best_d:
                best, best_d = tid, d
        if best is not None and best_d <= self.track_radius:
            tr = self._tracks[best]
            tr['cx'], tr['cy'], tr['last_t'] = cx, cy, t
            return best
        tid = self._next_track
        self._next_track += 1
        self._tracks[tid] = {'color': color_id, 'cx': cx, 'cy': cy, 'last_t': t}
        # 过期回收：超过 3 倍断档容忍的实例不再参与匹配（账本不无限增长）
        stale = [k for k, v in self._tracks.items() if t - v['last_t'] > self.track_gap * 3]
        for k in stale:
            del self._tracks[k]
        return tid


class AudioEncoder:
    """波形 → 包络 / 起始点 / 节律 / 音高 → 声源事件。"""

    def __init__(self, params=None):
        p = {} if params is None else params
        self.sr = int(p.get('audio_sr', 8000))       # 采样率 | Hz | 8000
        self.frame_len = int(p.get('audio_frame', 200))  # 每步波形帧长 | 采样 | 200
        self.env_tau = float(p.get('env_tau', 50.0))     # 包络积分常数 | 采样 | 50
        self.onset_thresh = float(p.get('onset_thresh', 0.08))  # 起始点阈值 | 幅值 | 0.08
        self.silence_thresh = float(p.get('silence_thresh', 0.02))  # 静默阈值 | 0.02
        self.pitch_mid_hz = float(p.get('pitch_mid_hz', 450.0))    # 低/中分界 | Hz | 450
        self.pitch_high_hz = float(p.get('pitch_high_hz', 700.0))  # 中/高分界 | Hz | 700
        # ---- 开放域开关（默认关，旧三档编码不变）----
        # open_pitch=True：音高标签改为半音级对数桶 p<bin>（bin = round(log2(f/220)/step)），
        # 不再压成 low/mid/high 三档。三档是"开放音高"的另一面硬墙：任何频率都被压进
        # 三个桶，概念层再分也只能分出 3 个纯听觉概念。
        # step=1/6 倍频程（≈2 半音/桶，200 音分）——过零率估计的误差量级（实测 ±3%）
        # 小于半桶宽，不会因估计抖动跨桶；同时 55Hz~3520Hz 共 24 桶，覆盖人声主要音域。
        self.open_pitch = bool(p.get('open_pitch', False))
        self.pitch_oct_step = float(p.get('pitch_oct_step', 1.0 / 6.0))  # 每桶倍频程 | 1/6
        self.pitch_ref_hz = float(p.get('pitch_ref_hz', 220.0))          # 桶 0 参考频率 | Hz | 220
        self.pitch_bin_lim = int(p.get('pitch_bin_lim', 24))             # 桶数上限（±限幅）| 24
        self.rhythm_period = int(p.get('audio_rhythm_period', 2))  # 持续音重发节律事件的间隔 | 拍 | 2
        # 多声源分离（和弦/双声源）：谱峰检测取最多 max_voices 个互不成谐波关系的峰。
        # 过零率只能给出一个基频，两个音同帧会被平均成一个不存在的中频，导致两个声源
        # 都识别不出来。谱峰 + 谐波关系排除是前端经典做法，纯信号处理、无统计学习。
        self.max_voices = int(p.get('audio_max_voices', 2))        # 同时声源上限 | 个 | 2 | [1, 4]
        self.peak_min_gap_hz = float(p.get('audio_peak_gap', 60.0))  # 两峰最小间隔 | Hz | 60
        self.harm_tol = float(p.get('audio_harm_tol', 0.06))       # 谐波判别相对容差 | 0.06
        # 谐波排除的能量条件：只有明显弱于基波的峰才当谐波。真实方波三次谐波约为
        # 基波的 1/3，而等幅双声源（300+900）的 900 峰≈300 基波能量——不加这条
        # 会被误当谐波排掉，双声源只剩一个。
        self.harm_amp_ratio = float(p.get('audio_harm_amp', 0.55))  # 谐波/基波能量上限 | 0.55
        # 音色（波形/谐波结构）：谐波总能量 / 基波能量。正弦→低（pure），
        # 方波/锯齿/三角→高（rich）。同档位不同音色是不同声源。
        self.timbre_rich_ratio = float(p.get('audio_timbre_rich', 0.35))  # rich 判定比 | 0.35 | [0.05, 2.0]
        self.spec_min_len = int(p.get('audio_spec_min_len', 32))   # 谱分析最短帧长 | 采样 | 32
        # 候选峰的相对能量下限（相对谱最大峰）：帧截断/窗泄漏会在基波两侧形成对称
        # 旁瓣（实测方波 800Hz 在 360/1240Hz 各有一个 rel≈0.11 的假峰），它们不在
        # k·f0 上、躲过谐波排除，被当成第二个声源。低于该比例的峰不参与声源判定。
        # 取舍：弱于主声源 1/4 的第二声源解不出来（等幅/近等幅双声源不受影响）。
        self.peak_rel_min = float(p.get('audio_peak_rel', 0.25))   # 候选峰相对能量下限 | 0.25 | [0.05, 0.9]
        self.env = 0.0
        self.was_silent = True
        self.last_onset = None
        self.last_rhythm = -10 ** 9
        self.tone_counter = 0
        self.current_pitch = 'low'
        self.current_voices = tuple()   # 当前帧的音高档位集合（用于跳变判定）
        self.carry = np.zeros(0)

    # ------------------------------------------------------------------ #
    def process(self, t, samples):
        """一帧波形 → 包络/起始点/音高事件（流式，跨帧续传）。"""
        events = []
        if samples is None or len(samples) == 0:
            self.env = max(0.0, self.env - 0.01)
            self.was_silent = True
            return events
        x = np.concatenate([self.carry, np.asarray(samples, dtype=np.float64)])
        self.carry = np.zeros(0)
        k_env = 1.0 - math.exp(-1.0 / max(self.env_tau, 1e-6))
        seg_env = []
        for v in x:
            self.env = self.env * (1.0 - k_env) + abs(v) * k_env
            seg_env.append(self.env)
        env_arr = np.asarray(seg_env)
        peak = float(np.max(env_arr)) if len(env_arr) else 0.0
        # 起始点检测：静默→超阈，或发声中音高跳变（无需静默间隔）。
        # 人耳可识别连续音高变化（300Hz→800Hz），不应要求先静默才重估 onset；
        # 否则连续教学/连续音高下，后一个音高既不触发 onset、rhythm 又超 12 拍窗口，
        # 导致其无音频事件、共现证据累积不到、queried_audio_tags 残留旧档位，
        # 判别被旧档位主导（共享形状的对象按当前音高+颜色区分时就会误判）。
        if peak >= self.onset_thresh:
            voices = self._analyze_voices(x)
            cur = tuple(sorted(set(v[0] for v in voices)))
            if self.was_silent or cur != self.current_voices:
                self.tone_counter += 1
                self.current_voices = cur
                self.current_pitch = cur[0] if cur else 'low'
                for pitch, timbre, freq in voices:
                    chan = self._chan_of(pitch)
                    ev = {'t': int(t), 'modality': 'audio', 'channel': chan,
                          'intensity': min(1.0, peak * 8.0),
                          'source_id': 'tone_%d_%s_%s' % (self.tone_counter, pitch, timbre),
                          'tags': ['timbre_' + timbre, pitch, 'onset'], 'freq': freq,
                          'timbre': timbre, 'voice_n': len(voices)}
                    if self.open_pitch:
                        ev['pbin'] = self._bin_of(freq)
                    events.append(ev)
                self.last_onset = int(t)
                self.was_silent = False
        elif peak < self.silence_thresh:
            self.was_silent = True
        # 持续发声步：音高随当前波形逐拍刷新。修复早期口径——音高只在 onset
        # 跳变拍重估，连续发声段内切频会让 current_pitch 残留上一段档位，
        # rhythm 事件全程带残留 pitch，导致中/后段频率被误标、对应共现证据落不到
        # 正确档位。此处仅做前端波形→标签编码，不改 LIF/可塑性/信用/权重规则。
        # 持续发声段：按节律间隔持续重发事件（原实现只在 onset 后 12 拍内发，
        # 之后长音对核心完全静默——实测纯听觉概念在段末“当前周期音频证据”=0，
        # 归并/绑定的新证据闸恒不通过，同一音高每段反复新建锚点）。
        # 节律事件带当前音高档位，持续音在整段内稳定供给证据。
        if peak >= self.onset_thresh * 0.6 and self.last_onset is not None \
                and int(t) - self.last_rhythm >= max(1, self.rhythm_period):
            voices = self._analyze_voices(x)
            self.current_voices = tuple(sorted(set(v[0] for v in voices)))
            self.current_pitch = self.current_voices[0] if self.current_voices else 'low'
            self.last_rhythm = int(t)
            # 节律事件按自身音高档位入通道，不再固定压到 AUD_N//2（中档）。
            # 原实现每拍往中档注入，等于持续给 mid 带加力：low 档实际驱动量为 0、
            # 立不住概念；mid 档被所有音高共同驱动、成了“公共档”，weak(650Hz→mid)
            # 也随之错挂 mid。按档位入通道后，各档位只在自身带内累积证据。
            # 多声源：逐个声源各发一个 rhythm 事件，各自档位独立累积证据。
            for pitch, timbre, freq in voices:
                rchan = self._chan_of(pitch)
                rev = {'t': int(t), 'modality': 'audio', 'channel': rchan,
                       'intensity': min(1.0, peak * 6.0),
                       'source_id': 'rhythm_%d_%s_%s' % (self.tone_counter, pitch, timbre),
                       'tags': ['rhythm', 'timbre_' + timbre, pitch],
                       'freq': freq, 'timbre': timbre}
                if self.open_pitch:
                    rev['pbin'] = self._bin_of(freq)
                events.append(rev)
        return events

    def _chan_of(self, pitch):
        """音高标签 → AUD 通道（0..AUD_N-1）。

        旧口径：low→0 / mid→10 / high→19（三档三点，间隔大，L0 带内群体编码互不重叠）。
        开放口径：桶号 -lim..+lim 线性铺满 AUD_N 个通道，邻档相邻但不撞。
        这是"表层通道分配"而已，核心只看到 L0 输入槽；概念身份仍由标签裁决。
        """
        if self.open_pitch and isinstance(pitch, str) and pitch.startswith('p'):
            try:
                b = int(pitch[1:])
            except ValueError:
                return AUD_N // 2
            span = max(1, 2 * self.pitch_bin_lim)
            rel = (b + self.pitch_bin_lim) / float(span)
            return max(0, min(AUD_N - 1, int(round(rel * (AUD_N - 1)))))
        if pitch == 'low':
            return 0
        if pitch == 'mid':
            return AUD_N // 2
        if pitch == 'high':
            return AUD_N - 1
        return AUD_N // 2

    # ------------------------------------------------------------------ #
    def _bin_of(self, freq):
        """频率 → 对数桶号（与 `_pitch_of` 同口径，供核心侧稀疏码用）。

        核心侧拿不到标签字符串，只拿得到通道号；而通道号只有 20 个，49 个桶
        压进去必然撞通道（实测 p3/p4、p6/p7、p9/p11、p12/p14 撞同一通道），
        所以把桶号单独放进事件字段 `pbin`，由核心侧做稀疏分布式编码。
        """
        if freq is None or freq <= 1e-6:
            return 0
        b = int(round(math.log2(freq / self.pitch_ref_hz) / self.pitch_oct_step))
        return max(-self.pitch_bin_lim, min(self.pitch_bin_lim, b))

    def _pitch_of(self, freq):
        """频率 → 音高档位。

        旧口径（open_pitch=False）：低/中/高三档（450Hz / 700Hz 分界）。
        开放口径（open_pitch=True）：半音级对数桶 `p<bin>`，
        `bin = clip(round(log2(f/220)/step), -lim, +lim)`，step=1/6 倍频程。
        这是"不压缩"的频率编码：任意两个相差超过约 2 个半音的声源必落不同桶，
        因此纯听觉概念可以按真实音高分开，而不是被三档强行并到一起。
        """
        if self.open_pitch:
            if freq <= 1e-6:
                return 'p0'
            b = int(round(math.log2(freq / self.pitch_ref_hz) / self.pitch_oct_step))
            b = max(-self.pitch_bin_lim, min(self.pitch_bin_lim, b))
            return 'p%d' % b
        if freq < self.pitch_mid_hz:
            return 'low'
        if freq < self.pitch_high_hz:
            return 'mid'
        return 'high'

    def _spectrum(self, x):
        """幅度谱 + 频率轴（汉宁窗，纯 FFT）。"""
        w = np.hanning(len(x))
        spec = np.abs(np.fft.rfft(x * w))
        freqs = np.fft.rfftfreq(len(x), 1.0 / self.sr)
        return spec, freqs

    def _amp_at(self, spec, freqs, f):
        """频率 f 处的幅度（取最近 bin）。"""
        if f <= 0 or len(freqs) == 0:
            return 0.0
        i = int(np.argmin(np.abs(freqs - f)))
        return float(spec[i])

    def _timbre_of(self, spec, freqs, f0):
        """音色档位：谐波能量/基波能量。

        正弦波只有基波 → ratio≈0（pure）；方波/锯齿/三角有丰富谐波 → ratio 高（rich）。
        纯前端信号编码，不训练、不统计拟合；阈值 `audio_timbre_rich` 可配。
        """
        base = self._amp_at(spec, freqs, f0)
        if base <= 1e-12:
            return 'pure'
        harm = sum(self._amp_at(spec, freqs, k * f0) for k in (2, 3, 4, 5))
        return 'rich' if (harm / base) >= self.timbre_rich_ratio else 'pure'

    def _analyze_voices(self, x):
        """一帧波形 → [(pitch, timbre, freq), ...]（最多 max_voices 个独立声源）。

        步骤：FFT 幅度谱 → 谱峰（局部极大、限定 80~2000Hz）→ 按能量降序，
        排除与已选声源成谐波关系（k·f0，容差 harm_tol）或过近（peak_min_gap_hz）的峰。
        谐波排除是关键：真实乐音的 2f0/3f0 峰常比第二个声源的基频还强，
        不做这一步会把一个音拆成两个假声源。
        帧太短或谱退化时退回过零率单声源估计。
        """
        if len(x) < self.spec_min_len:
            f, p = self._estimate_pitch(x)
            return [(p, 'pure', f)]
        spec, freqs = self._spectrum(x)
        if spec.size == 0 or float(np.max(spec)) <= 0.0:
            return []
        lo, hi = 80.0, 2000.0
        idx = [i for i in range(1, len(spec) - 1)
               if lo <= freqs[i] <= hi
               and spec[i] >= spec[i - 1] and spec[i] >= spec[i + 1]]
        idx.sort(key=lambda i: -spec[i])
        peak_max = float(spec[idx[0]])
        picked = []
        for i in idx:
            if len(picked) >= max(1, self.max_voices):
                break
            f = float(freqs[i])
            a = float(spec[i])
            if a < self.peak_rel_min * peak_max:
                continue   # 窗泄漏/截断旁瓣：能量太低，不构成独立声源
            if any(abs(f - g) <= self.peak_min_gap_hz for g, _ in picked):
                continue
            # 谐波排除：频率落在 k·g 且能量明显弱于该基波 → 判定为谐波而非独立声源
            is_harm = False
            for g, ag in picked:
                if ag <= 0:
                    continue
                if any(abs(f - k * g) <= max(1.0, self.harm_tol * k * g)
                       for k in (2, 3, 4, 5)) and a <= self.harm_amp_ratio * ag:
                    is_harm = True
                    break
            if is_harm:
                continue
            picked.append((f, a))
        if not picked:
            f, p = self._estimate_pitch(x)
            return [(p, 'pure', f)]
        out = []
        for f, _a in picked:
            out.append((self._pitch_of(f), self._timbre_of(spec, freqs, f), f))
        return out

    # ------------------------------------------------------------------ #
    def _estimate_pitch(self, x):
        """过零率 → 频率估计（显式计数），返回 (freq, pitch 档位)。"""
        zc = 0
        for i in range(1, len(x)):
            if (x[i - 1] < 0 <= x[i]) or (x[i - 1] >= 0 > x[i]):
                zc += 1
        freq = zc * self.sr / (2.0 * max(1, len(x)))
        if freq < self.pitch_mid_hz:
            pitch = 'low'
        elif freq < self.pitch_high_hz:
            pitch = 'mid'
        else:
            pitch = 'high'
        return freq, pitch


class TextEncoder:
    """文本语义单元 → 共现锚点通道 → 文本事件（前端共现统计，非标注）。"""

    def __init__(self, params=None):
        p = {} if params is None else params
        # 宽文本模式下码字模数必须等于槽数（32），否则码字落到不存在的槽上
        self.anchor_dim = (WIDE_TXT_N if p.get('wide_txt')
                           else int(p.get('txt_anchor_dim', TXT_N)))
        self.anchor_inc = float(p.get('anchor_inc', 0.1))       # 共现累积步长 | 0.1
        self.token_vecs = {}        # token → 锚点向量（前端账本）
        self.context = deque(maxlen=8)
        # 宽文本：token 用两槽无序组合码（码字数 C(anchor_dim,2)），而不是一值一槽。
        # 默认关（single），旧编号逐位不变。
        self.code_mode = 'pair' if p.get('wide_txt') else 'single'
        self.pair_of = {}           # token → (a,b)
        self.pair_seq = {}          # (a,b) → token
        self.text_overflow = 0      # 码字用尽后的显式丢弃计数（不静默）

    # ------------------------------------------------------------------ #
    def _anchor_of(self, token):
        """token 的锚点通道：共现向量 argmax（无向量则先占新锚点）。"""
        if token not in self.token_vecs:
            vec = np.zeros(self.anchor_dim)
            used = set()
            for v in self.token_vecs.values():
                used.add(int(np.argmax(v)))
            free = [i for i in range(self.anchor_dim) if i not in used]
            if free:
                vec[free[0]] = 1.0
            else:
                vec[len(self.token_vecs) % self.anchor_dim] = 1.0
            self.token_vecs[token] = vec
        return int(np.argmax(self.token_vecs[token]))

    def _pair_of(self, token):
        """宽文本码：按首次出现顺序分配两槽组合对，码字用尽返回 None（显式降级）。"""
        if token in self.pair_of:
            return self.pair_of[token]
        pr = pair_code(len(self.pair_of), self.anchor_dim)
        if pr is None:
            self.text_overflow += 1
            return None
        self.pair_of[token] = pr
        self.pair_seq[pr] = token
        return pr

    # ------------------------------------------------------------------ #
    def process(self, t, text):
        """一句文本 → 语义单元事件（共现向量实时更新，显式循环）。"""
        events = []
        if not text:
            return events
        tokens = [tok.lower() for tok in str(text).replace('?', ' ').split()]
        for i, tok in enumerate(tokens):
            if not tok:
                continue
            if self.code_mode == 'pair':
                pr = self._pair_of(tok)
                if pr is None:
                    continue
                events.append({'t': int(t), 'modality': 'text', 'channel': pr[0],
                               'channels': [pr[0], pr[1]], 'intensity': 1.0,
                               'source_id': tok, 'tags': [tok]})
                self.context.append(tok)
                continue
            anchor = self._anchor_of(tok)
            events.append({'t': int(t), 'modality': 'text', 'channel': anchor,
                           'intensity': 1.0, 'source_id': tok, 'tags': [tok]})
            # 共现累积：与近窗内其他 token 的锚点互增（前端统计账本）
            for ctx in list(self.context)[-6:]:
                self.token_vecs[tok][self._anchor_of(ctx)] += self.anchor_inc
            self.context.append(tok)
        return events


class PerceptionLayer:
    """三模态感知事件层：统一事件记录 + L0 脉冲注入映射。"""

    def __init__(self, params=None):
        p = {} if params is None else params
        self.vision = VisionEncoder(p)
        self.audio = AudioEncoder(p)
        self.text = TextEncoder(p)
        self.intensity_half = float(p.get('intensity_half', 0.5))  # 脉冲数映射半值 | 0.5
        self.window = deque(maxlen=240)      # 近窗事件记录（概念绑定证据源）
        self.step_events = []

    # ------------------------------------------------------------------ #
    def process(self, t, inputs):
        """一拍感知：inputs = {'vision': 帧|None, 'audio': 采样|None, 'text': 文本|None}。"""
        events = []
        events += self.vision.process(t, inputs.get('vision'))
        events += self.audio.process(t, inputs.get('audio'))
        events += self.text.process(t, inputs.get('text'))
        self.step_events = events
        for e in events:
            self.window.append(e)
        return events

    # ------------------------------------------------------------------ #
    def events_to_l0(self, events):
        """事件 → 基座 L0 通道脉冲映射（强度 → 脉冲数，前端显式映射）。"""
        l0_map = {}
        for e in events:
            if e['modality'] == 'vision':
                cid = VIS_BASE + int(e['channel'])
            elif e['modality'] == 'audio':
                cid = AUD_BASE + int(e['channel'])
            else:
                cid = TXT_BASE + int(e['channel'])
            count = 1 + (1 if e['intensity'] >= self.intensity_half else 0)
            l0_map[cid] = l0_map.get(cid, 0) + count
        return l0_map

    def recent_events(self, k=40):
        """近窗事件（概念绑定证据）。"""
        return list(self.window)[-k:]

    def total_intensity(self, events):
        return float(sum(e['intensity'] for e in events))
