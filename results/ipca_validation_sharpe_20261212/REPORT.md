# 验证期超额夏普选择：完整 L18 IPCA 替换五腿实验

- 选择结果：K5 + neissQ；2010-02 至 2015-01 验证期 PB 总资本 RF 超额 Sharpe = 1.309491。
- 五腿主回测：2015-02 至 2025-11，共 130 个实现月；固定 H8 IBES6 预算，替换 IPCA 腿，其余腿权重逐月保持原值。
- 口径：P03 PB 资本总收益减实现月 rf；C1 按 top3000 实测空头市值档；单边成本 10bp。
- 基线逐月复现 H8 与 IBES6 adoption 月表，net/rf/借券费/多空名义对账闸门见 baseline_reconciliation.csv。
- 独立月表复算 `saved_output_audit.json` = PASS：重算 12 组验证 Sharpe 和胜出参数，H8/adoption 基线逐月误差为 0，正式摘要及 2,000 次配对 bootstrap 均复算一致。
- 2010–2014 与 2015–2025 都是反复使用过的开发历史；下列结果不构成独立样本外确认。
- IBES 快照时间满足 statpers < 形成日；IBES-PERMNO 历史链接 PIT 尚未终验。

## 验证网格

| K | μ 来源 | 验证期超额 Sharpe | 年化算术超额 | 净 CAGR | 平均换手 |
|---:|---|---:|---:|---:|---:|
| 5 | ols_fm | 0.456249 | 0.95% | 0.93% | 0.1616 |
| 5 | four_equal | 0.939783 | 1.68% | 1.68% | 0.2982 |
| 5 | core | 0.037437 | 0.13% | 0.07% | 0.3357 |
| 5 | ibes6 | 0.227340 | 0.31% | 0.31% | 0.2235 |
| 5 | wq40Q | -0.899895 | -0.84% | -0.84% | 0.2961 |
| 5 | neissQ | 1.309491 | 3.02% | 3.04% | 0.1642 |
| 6 | ols_fm | 1.165004 | 2.48% | 2.48% | 0.1558 |
| 6 | four_equal | 0.813705 | 1.44% | 1.43% | 0.2929 |
| 6 | core | 0.007088 | 0.03% | -0.04% | 0.3247 |
| 6 | ibes6 | 0.146422 | 0.19% | 0.18% | 0.2216 |
| 6 | wq40Q | -1.222456 | -1.04% | -1.04% | 0.2958 |
| 6 | neissQ | 1.254118 | 2.89% | 2.90% | 0.1618 |

## 正式五腿回测

| 组合 | RF 超额 Sharpe | 净 CAGR | CAGR−rf | MDD | 年化波动 | 平均换手 | 借券费合计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ibes6_current_ipca_baseline | 1.5751 | 6.38% | 4.38% | -2.35% | 2.71% | 0.2787 | 0.1041 |
| selected_ipca_replacement | 1.2912 | 7.56% | 5.55% | -7.23% | 4.25% | 0.2949 | 0.1212 |
| early_2015-02_to_2020-01 / ibes6_current_ipca_baseline | 1.3262 | 3.47% | 2.41% | -0.99% | 1.84% | 0.2752 | 0.0486 |
| late_2020-02_to_2025-11 / ibes6_current_ipca_baseline | 1.8159 | 8.95% | 6.12% | -2.35% | 3.12% | 0.2817 | 0.0555 |
| early_2015-02_to_2020-01 / selected_ipca_replacement | 1.2121 | 4.36% | 3.31% | -2.41% | 2.74% | 0.2809 | 0.0560 |
| late_2020-02_to_2025-11 / selected_ipca_replacement | 1.4216 | 10.38% | 7.54% | -7.23% | 5.10% | 0.3069 | 0.0652 |

配对 12 月圆块 bootstrap：ΔSharpe = -0.2838，95% CI [-0.7255, +0.1548]；ΔCAGR = +1.17%，95% CI [-0.92%, +3.17%]。

## 可复算工件

validation_grid.csv、validation_monthly.csv、selected_targets.csv、
five_leg_monthly.csv、five_leg_summary.csv、five_leg_yearly.csv、
five_leg_segments.csv、paired_bootstrap.csv、baseline_reconciliation.csv、run_manifest.json。
