# -*- coding: utf-8 -*-
"""向 LEDGER.md 追加条目 68（#707）。"""
P = r'..\panda_roll\LEDGER.md'
TXT = """
## 条目 68 · #707 规模地基：SoA 三态 LIF 逐拍等价验收 + f 的真实上限

## 根因

- 规模路线的第一道门是执行后端。`tenn_core_v2/soa_backend.py` 已写出但从未验证等价，
  而"等价"是整套规模账的前提：不等价的加速只是换了个模型。
- `probe_707_soa_equiv` 起不来（ModuleNotFoundError: soa_backend）：文件在 `tenn_core_v2/`，
  探针只加了仓库根与 `panda_roll`（与 `diag_706_spikes` 同类老坑）。
- 起来后发现 t=16 起 `state` 最大 |Δ|=2：标量 `step_fast` 是 `if/elif` 链，一拍只走一个状态
  分支；张量版最初用更新后的 `st` 做分支掩码，QUIET→EXCITED 的神经元在同一拍又被当
  EXCITED 处理一次。
- f 提不上去：第一版 `probe_707_density` 只放大 `max_total_conn`（N×f），五档 66/132/264/
  528/1056 全部得到 18,008 突触、f=60。根因是初始接线由层对 `conn_prob` 矩阵 × 层规模决定，
  `max_total_conn` 只是事后截断，不是生成器。
- `probe_707_scale_curve` 的 RSS 恒 0：`ctypes.windll.psapi.GetProcessMemoryInfo` 未声明
  argtypes/restype，结构体没被正确填充（与 #680 修 psapi 是同一类错）。

## 改动

- `soa_backend.py`：三态转换按进入本步的原始状态 `st0` 分派三个分支（等价于标量 if/elif 链），
  其余九步（不应期只泄漏 / 泄漏+兴奋 / 抑制电导积分衰减分流 / 静默基底自持 / 三条互斥边界 /
  发放复位 / 越界截断）保持 numpy 无分支向量化。
- `probe_707_soa_equiv.py`：动态把 `tenn_core_v2` 插入 sys.path；判据为"逐拍发放集相等 +
  六状态 float64 位级相等"，首个分歧打印拍号/字段/神经元/两侧值。
- 新增 `probe_707_soa_bench.py`（SoA vs 标量，300/1k/3k/10k/50k）。
- 新增 `probe_707_density.py`（固定层规模、放大 `conn_prob` 封顶 1.0，实测 f 的真实上限）。
- `probe_707_scale_curve.py`：psapi 声明 argtypes/restype，RSS 读回真值。
- `SCALING_707.md`：新增第 9 节；修正第 1 节"先提 f"的推论。
- `archive_add_707.py`：归档键 `#707_SCALE_SOA_BASELINE`。

## 实测

- **等价**：80 拍、small（300 神经元）、六状态 `max|Δ|=0.000e+00`、不一致拍数 0 → PASS。
  是位级相等，不是"近似"。
- **SoA 规模**（ms/拍，SoA / 标量 / 加速）：300 0.234/0.816/3.5×；1k 0.285/3.022/10.6×；
  3k 0.489/9.514/19.5×；10k **1.176**/27.586/23.5×；50k 9.374/144.336/15.4×。
- **f 撞墙**（300 神经元，放大 conn_prob）：f 60.0(26.5ms) / 80.6(43.7) / 89.5(52.8) /
  97.6(47.1) / **108.2**(54.4)；每拍发放只 5.5→6.9。结构上限
  `f_max = Σ_iΣ_j(L_iL_j)/N = 38560/300 ≈ 129`。
- **规模曲线 + 内存**（RSS 已修）：600 39.6k 56.6ms +62MB；1200 79.2k 119.3ms +107MB；
  2400 158.4k 241.2ms +210MB；4800 316.8k 283.6ms +426MB → ≈89KB/神经元。

## 残留

- SoA 只覆盖"神经元一拍"，未覆盖投递/资格迹/STDP/生长修剪的整拍链路，也未接入
  `TENNRuntime`。10k 神经元 1.18ms 是 LIF 层数，不是整拍数。
- 等价只在 80 拍、单 seed、small 规模验过；跨 10^4 规模与 10^4 拍长跑未验。
- f=108 是"当前层结构 + 40 拍内"的值；生长层对 `grow_mask` 长期能否突破 129 未测。
- 内存仍是 Python 对象 89KB/神经元（10^5 = 8.9GB）；SoA 的 20B/突触只是纸面布局，未实测。

## 合规

`soa_backend.py` 只换执行后端、不换规则：LIF 三态更新、阈值、不应期、静默基底自持、
三条互斥边界与标量实现逐条同构，由 80 拍位级零差证明；无反向传播、无统计聚类、
无旁路头、无从标签回灌中心。`probe_707_density` 只改探针的 conn_prob 注入，不写源码默认值。
归档键 `#707_SCALE_SOA_BASELINE`。
"""
with open(P, 'a', encoding='utf-8', newline='\n') as f:
    f.write(TXT)
print('台账已追加，行数 =', len(open(P, encoding='utf-8').read().split('\n')))
