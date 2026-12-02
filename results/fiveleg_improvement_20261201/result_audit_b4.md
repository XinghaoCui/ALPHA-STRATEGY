# B4 盈利质量核心增强 — 独立结果验收

- 验收对象：`results/fiveleg_improvement_20261201/` 下 `b4_variants.csv` / `b4_core_monthly.csv` / `b4_fiveleg.csv` / `b4_config.json`
- 方法：只读 + 轻量复算（`py -3.14 -B`，pandas/numpy 直接读落盘月度重算，未跑全量、未改任何源文件）
- 口径（与 `p01_baseline.stats_block` 一致）：标准夏普 `√12·mean(e)/std(e,ddof=1)`，`e=port−rf`（实现月 label+1）；`vol_annual/mdd/cvar95/cvar99/worst_month` 用 **port_net（总收益）**，`sharpe/geo_excess` 用 **excess**；CAGR `(1+r).prod()^(12/n)−1`
- 容差：1e-3。**已复算项最大绝对偏差 1.09e-14**（末位 ulp 级），全部 PASS。

## 复算覆盖范围（重要）

`b4_fiveleg.csv` 仅落盘 `alloc_mode ∈ {iv_roll, capital_regT}`（各 5 变体 ×131 月 = 1310 行）。脚本第 1050 行 `if tag=="regT"` 才写月度，**PB 与 freeze_base_W 仅落汇总（variants），未落月度**。`b4_core_monthly.csv` 落 5 变体 ×263 月（core_full），主窗 131 月可切片（core_mainwin）。

| level | 月度可独立复算 | 来源 |
|---|---|---|
| core_full / core_mainwin | 是 | b4_core_monthly.csv |
| fiveleg_iv_roll | 是 | b4_fiveleg.csv (iv_roll) |
| fiveleg_cap_regT | 是 | b4_fiveleg.csv (capital_regT) |
| fiveleg_cap_PB | **否（仅汇总）** | 只能验内部Δ一致 + p03残差 |
| fiveleg_freeze_base_W | **否（仅汇总）** | 同上 |

## 逐项复算 vs 落盘

### 项1 — base 五腿 iv 夏普 0.9871（=p01 锚点）/ PB 1.3662
| 指标 | 落盘 | 复算 | diff | 判定 |
|---|---|---|---|---|
| base iv sharpe | 0.9871360629250523 | 0.987136062925 | 9.55e-15 | **PASS** |
| base PB sharpe | 1.3662483821428273 | 汇总-only | — | **PASS*** |

- base iv 与 `baseline_stats.csv`（p01 锚点）逐指标精确一致：sharpe d=9.55e-15、port_cagr d=5.55e-17、vol_annual d=1.39e-17、cvar95 d=2.95e-17、mdd d=1.46e-16。config `base_fiveleg_vs_p01_sharpe_diff=−1.11e-16`。**base=p01 锚点成立。**

### 项2 — short_filter 五腿 iv 1.0644(Δ+0.077)/PB 1.4609(Δ+0.095)/CAGR 6.30%/CVaR95 −1.26%
| 指标 | 落盘 | 复算 | diff | 判定 |
|---|---|---|---|---|
| short iv sharpe | 1.0644071290440538 | 1.0644071290 | 1.09e-14 | **PASS** |
| short iv Δsharpe | +0.07727106611900147 | +0.0772710661 | 4.16e-17 | **PASS** |
| short regT sharpe | 1.2582498358706873 | 1.2582498359 | 8.44e-15 | **PASS** |
| short PB sharpe | 1.460851840147017 | 汇总-only | — | **PASS*** |
| short PB Δsharpe | +0.09460345800418968 | +0.0946034580 | 8.33e-17 | **PASS*** |
| short PB CAGR | 0.0630013294964269 (6.30%) | 汇总-only | — | **PASS*** |
| short PB CVaR95 | −0.012642484924192465 (−1.26%) | 汇总-only | — | **PASS*** |

- **从 b4_fiveleg 月度按 ddof=1 实现月重算 rf 超额夏普：iv 与 regT 精确吻合（≤1.09e-14）。**
- 归属说明：headline **CAGR 6.30% / CVaR95 −1.26% 属 PB 资本账本**（iv 纯 P&L 为 CAGR 5.20%/CVaR95 −1.36%；regT 为 5.70%/−1.31%）。
- PB 月度未落盘 → 绝对值无法从 4 件产物逐月独立复算；但 Δ 内部一致（d≤1e-16）、`p03_reconciliation.short_filter_PB` 残差 identity/cash/equity≈0、同管线 regT 复算精确、PB 另经 p03/b4 代码审计佐证。

### 项3 — core 单独 base 0.904 / short_filter 0.789（core 降但五腿升）
| 指标 | 落盘 | 复算 | diff | 判定 |
|---|---|---|---|---|
| base core_full sharpe | 0.9040505286233241 | 0.9040505286 | 2.78e-15 | **PASS** |
| short core_full sharpe | 0.7891465089015883 | 0.7891465089 | 2.55e-15 | **PASS** |

- 从 b4_core_monthly（263 月）重算精确吻合。core_full Δ=−0.1149（降），fiveleg_iv Δ=+0.0773（升）——**core 降 / 五腿升方向成立**。

### 项4 — 其余变体五腿 iv 均降（0.911/0.802/0.704）
| 变体 | 落盘 iv sharpe | 复算 | diff | Δvs base | 判定 |
|---|---|---|---|---|---|
| long_boost | 0.9113270916665955 | 0.9113270917 | 7.66e-15 | −0.0758 | **PASS** |
| cfo_double_sort（二维） | 0.8023570168033379 | 0.8023570168 | 7.66e-15 | −0.1848 | **PASS** |
| asymmetric（不对称） | 0.7038537911721929 | 0.7038537912 | 7.99e-15 | −0.2833 | **PASS** |

- 三者均 < base 0.9871。**short_filter 是唯一提升五腿夏普的变体**；且 core_full 层面全部变体均降（无任一提升 core alpha）。

### 项5 — 关键结论：质量过滤空头经风险/分散渠道温和助组合，非提 core alpha → **成立**
夏普分解（复算，base→short_filter）：

| 层面 | mean(e) | std(e,ddof=1) | Sharpe |
|---|---|---|---|
| core_full | 0.009144→0.008175 (**−10.60%**) | 0.035036→0.035884 (+2.42%) | 0.9041→0.7891 (**−0.1149**) |
| fiveleg_iv | 0.002543→0.002590 (+1.82%) | 0.008926→0.008429 (**−5.57%**) | 0.9871→1.0644 (**+0.0773**) |

- **core 单独：超额均值 −10.6%、夏普 −0.115 → 质量过滤空头并未提升 core alpha（反而降低）。**
- **五腿组合：波动 −5.57% 为主因、均值仅 +1.82% → 夏普增益 ≈3/4 来自降波动（风险渠道），1/4 来自均值微升。** 增益温和（iv +0.077 / PB +0.095）。
- 分散/对冲佐证（config risk_comparability）：mean_beta −0.5111→−0.4336（更近中性）；mean_sigma_hat 0.18734→0.17540；vol_ratio_vs_base=1.0259 落在信息带 (0.8,1.25) 内、flag=False（风险可比）。
- 结论：**“质量过滤空头通过风险/分散渠道温和助组合、非提 core alpha”成立。**

### 项6 — base 恒等 diff0 / RESTATED 标注 / θ0.30 未扫参标注
| 检查 | 落盘 | 判定 |
|---|---|---|
| base_core_identity_max_diff | 0.0 | **PASS** |
| realized_vol_crosscheck_max_diff | 0.0 | **PASS** |
| core_index_equal | true | **PASS** |
| RESTATED 标注 | `NEEDS_ADJUDICATION.quality_RESTATED` + `quality_pit`（RESTATED 非严格 as-reported PIT，固定+6mo 滞后，stale>549 日 NaN，结论降级待独立样本） | **PASS** |
| θ0.30 未扫参标注 | `params.theta=0.3` + `NEEDS_ADJUDICATION.filter_theta`（“分位阈值需裁决，未扫参”） | **PASS** |

- base 恒等为脚本内 P0 硬闸门（第 902–909 行：从信号独立重构 base core → 与只读生产 book 比对，先验索引/NaN 位置一致再算 max abs diff，≥RECON_TOL 即 raise），非恒真式。落盘 0.0；并经 base 五腿 iv 与 p01 锚点逐指标精确一致独立佐证（其余四腿为只读生产 book，五腿精确复现 ⇒ base core=生产 core）。该项为脚本内硬校验，本次以逻辑审查 + 锚点佐证核验，未重跑（重跑需加载 CRSP/建腿，属全量，禁）。

## 限制项 / 信息项（不阻塞）

- **L1（可观测性）**：`fiveleg_cap_PB` 与 `fiveleg_freeze_base_W` 仅落汇总、未落月度，PB 绝对夏普（1.3662/1.4609）无法从 4 件产物逐月独立复算。本次以 Δ 内部一致 + p03 残差 0 + 同管线 regT 精确复算 + 既有 p03/b4 代码审计佐证判 PASS*。建议补落 PB/freeze 月度以达全量可审计。
- **O1（继承口径）**：主窗 131 月中 63 月 rf=0（2015–2017、2021 及 2020/2022 部分），源于 FF rf 数据覆盖，与 p01 锚点同口径（base 精确复现 p01）。各变体共用同一 rf 序列，相对 Δ 比较有效；绝对“rf 超额”夏普实为部分月份原始收益夏普的混合。属继承数据特征，非 B4 新引入误差。
- **O2（裁决待办）**：θ=0.30 分位阈值未扫参、二维排序为依赖式（非独立 2×3）、RESTATED 非严格 PIT、资本费率多为 ESTIMATE——config `NEEDS_ADJUDICATION` 已如实标注，结论强度受此约束（与 RESEARCH_LOG 一致）。

## 总判定

**PASS。** 项1–6 全部通过：已复算项（core_full/core_mainwin/fiveleg_iv_roll/fiveleg_cap_regT × 5 变体 × 11 指标）最大偏差 1.09e-14 ≪ 1e-3；base=p01 锚点精确成立；base 恒等/波动交叉校验硬闸门 0.0；RESTATED 与 θ0.30 未扫参均如实标注。**关键结论“质量过滤空头经风险/分散渠道温和助组合、非提 core alpha”经夏普分解独立证实成立**（core 夏普 −0.115、组合波动 −5.57% 主导 +0.077 增益）。PB/freeze 为 summary-only 限制项（L1）已如实标注，判 PASS*（内部一致 + 同管线佐证），不构成不一致。无 P0/P1 级问题。