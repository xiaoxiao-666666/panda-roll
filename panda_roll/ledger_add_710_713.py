# -*- coding: utf-8 -*-
"""LEDGER 追加条目 71~74（#710~#713）。"""
import io

P = r'..\panda_roll\LEDGER.md'

TXT = """

## 条目 71 · #710 并发绑定（同拍多对象）

### 根因
`concept.py` 的 `_vision_identity_pairs_near` 用 `if tag in self._SHAPE_TAGS` 判形状标签，该表只有旧 5 类
（circle/square/triangle/quad/blob）。`open_geo=True` 后标签是几何桶 `g8v3k5`，判据恒假 → `sh` 永远 None
→ 同拍多对象拆分从不触发，一帧两个对象被糊进同一概念。另：探针 `geo_of` 在画布中心大尺寸单渲染取桶，
与场景实际位置/半径的桶不一致，制造"误绑"假读数。

### 改动
- `_vision_identity_pairs_near` 判据改 `self._is_shape_tag(tag)`（兼容旧 5 类与几何桶）。
- 新建 `probe_710_concurrent.py`：k 对象同帧 → 训练 40 拍 → 联合复现 12 拍 → 单对象复现 15 拍，
  判据取身份层 `last_active` 被推进的集合；`geo_of` 按场景同位置同尺寸取桶；layout 扩到 k=12。

### 实测
16×16：96/512/2048 × k=2,3 全绑定=Y、误绑 0、伪身份 0。32×32：96/512 × k=2/4/6/8 满分。
48×48：512 × k=12 → 12/12 全绑定、单选 11/12、1 伪身份。时延 18~72.5ms（随画布与宽度）。

### 残留
k=12 出现 1 次跨拍二次分裂（簇漂移侧），k≤8 不受影响。

### 合规
只改概念层身份拆分判据与探针口径；LIF/可塑性/权重零改动，`main_chain_change=none`。

## 条目 72 · #711 宽色域（前端身份分辨率）

### 根因
身份空间被 8 形状 × 16 色 = 128 卡死（#709 结论）。几何扩身份不通：32×32 正多边形角点/RDP 顶点数
噪声极大（n=5..12 原始角点 12/12/14/24/18/20/20/16），16×16 下 n≥6 全落 `g12v3k4`。

### 改动
- `perception.py`：`COLOR2_BASE=88 / WIDE_COLOR_N=16 / WIDE_L0_SIZE=104`。
- `model.py`：新增 `wide_color/wide_l0`；颜色 17..32 落尾部第二组 16 槽（`bank,off=divmod(b,COLOR_N)`），
  旧 0..87 通道编号不动。`signal_flow` 从拓扑读 `L0_SIZE`，故 `layer_sizes[0]=104` 即生效。
- `probe_709_concept_capacity.py`：`wide=1` 时 L0=104 并置 `wide_color=True`。

### 实测
冒烟：L0=104、364 神经元，color_1/color_20/color_32 三个身份各自立住。
容量（需求 192，L1=96，wide=1）：唯一概念 144、重复 0、复现不新增 73%、串 4%、词召回 72%，
单拍 122.4ms、训练 179s —— 144 > 旧上限 128，身份天花板确认被抬开。

### 残留
L1=512 的宽色域点跑不完（两次后台分别空转 1129s / 694s 后被杀）：宽色域下概念数暴涨，
`_assign_concept` 的 O(概念数×成员数) 归属竞争急剧变重；73% 复现率是 192 概念超出 96 宽饱和点
（#709：L1≈4×概念数），属容量而非编码问题。

### 合规
只扩表层颜色槽；`wide_color=False` 时旧课程逐位不变。

## 条目 73 · #712 时序关系图（分叉/汇聚/回溯/长链）

### 根因
① 后继账本不随概念合并迁移：`_update_successor_trace` 对不在 `self.concepts` 的 id 直接 `del` 边，
概念一合并旧 id 的时序边被删光 → 8 对象课从 A 沿 succ 只走 1 步。
② succ 图退化成近似完全图：配对用"本拍活跃 × 所有仍有前件迹的前件"，迹按 0.90 只衰减、`active_concepts`
返回窗口内全部残留活跃 → 8 概念两两 20+ 条边强度 0.9+，argmax 走链等于随机。
③ 探针两处口径错：`cid_of` 拿形状名比几何桶（恒 None）；概念建立段只给 12 拍。

### 改动
- `concept.py` 新增 `_succ_migrate(src,dst)`：合并时把 src 的 succ 行、指向 src 的列、前件迹并入 dst
  （强度取 max）；`_merge_siblings` 合并处调用。
- `concept.py` 后继配对加"转换门"：只有上一拍活跃、本拍已退场的概念才当前件。
- `probe_712_chain.py`：`cid_of` 改用 `geo_of` 取桶；建立段 12→24 拍。

### 实测（seed=1/2/3 全过）
A 串行 8 对象：主链 8/8 步、对位 8/8、有效边 8 条（7 主链 + 1 环回）。
D 回溯：8/8 步、对位 8/8。B 分叉：succ[A] 含 B、C（0.95~0.99）PASS。C 汇聚：pred[D] 含 B、C（0.93~0.99）PASS。
26~30s/seed。

### 残留
同拍双后继并行引爆未测；干扰段 E 留接口未实装判据；每步仍 8 拍节律，实时性归工程化。

### 合规
只改概念层时序账本迁移与配对判据，`main_chain_change=none`。

## 条目 74 · #713 听觉三项（三音同时 / 音色 / 多实例）

### 根因
① `core_overrides` 白名单漏 `audio_*` 一组：`audio_max_voices=3` 被静默丢弃，编码器仍按 2 声源工作
（实测传 3 读到 2），和弦只解出 2 个音高。
② 音高属性存在 `attrs['audio']`，早期探针按 `attrs['pitch']` 读 → 恒空，误读成"没分出声部"。
③ 多实例探针两个 r=3 圆放 (8,8)/(12,12)，圆心距 5.66 < 6 粘连成单连通域。

### 改动
- `model.py` 参数白名单补 `audio_sr/audio_frame/audio_max_voices/audio_peak_gap/audio_harm_tol/
  audio_harm_amp/audio_timbre_rich/audio_peak_rel/rhythm_period`。
- 新建 `probe_713_audio.py`：A 三音同时（300/600/900，voices 2 vs 3 对照）、B 同 400Hz 纯音 vs 加谐波、
  C 同形同色两实例（r=2.5、圆心距 6）。

### 实测
A：voices=2 → 2 概念 ['p3','p9']；voices=3 → 3 概念 ['p12','p3','p9']（三声部全分）。
B：纯音 1 → rich 2（音色分身份 Y）→ 回纯音仍 2（旧身份保持 Y），读数 [(0,'p5','pure'),(1,'p5','rich')]。
C：1 个概念、2 个实例槽（身份唯一、实例可分）。6.2s。

### 残留
音色渐变（非突变）未测；四音和弦未测（默认上限仍 2，需要时显式抬）。

### 合规
只补前端参数透传，默认值下行为逐位不变；核心规则未动。
"""

with io.open(P, 'a', encoding='utf-8') as f:
    f.write(TXT)
print('ledger appended, lines now', sum(1 for _ in io.open(P, encoding='utf-8')))
