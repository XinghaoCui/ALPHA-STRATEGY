# 真 IPCA 第五腿重建 / 四腿风险分散层实验

正式口径：PB 资本账本 total_net − 实现月 Ken French RF；2015-02..2025-12，131 月。
基线同一性：A0 Sharpe 1.3662483821，与冻结 p03_pb 逐月差 ≤1e-12。
阶段1忠实度闸门：{'5': {'min_corr': 0.9986353982131353, 'status': 'PASS'}, '6': {'min_corr': 0.9981478198989663, 'status': 'PASS'}}。

## 正式结果（adaptive_outer，按夏普排行）

| 变体 | Sharpe | CAGR | 年化波动 | MDD | CVaR95 | 最差月 | 组合换手 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0_prod5 | 1.3662 | 6.24% | 3.05% | -3.57% | -1.36% | -1.95% | 0.302 |
| C2_diag_cov | 1.0351 | 7.50% | 5.23% | -14.21% | -2.75% | -4.09% | 0.399 |
| A2_4leg_newK5 | 0.9536 | 6.37% | 4.57% | -12.95% | -2.42% | -3.66% | 0.381 |
| C1_frozen_covf | 0.9508 | 6.37% | 4.58% | -13.03% | -2.43% | -3.67% | 0.382 |
| A3_4leg_newK6 | 0.9302 | 6.19% | 4.49% | -12.80% | -2.41% | -3.70% | 0.381 |
| A1_fm_newK5 | 0.9060 | 5.63% | 3.96% | -6.83% | -2.00% | -3.46% | 0.318 |
| F4_ew | 0.8794 | 7.45% | 6.15% | -17.51% | -3.38% | -5.02% | 0.496 |
| B4_diag_minvar | 0.8633 | 7.56% | 6.40% | -17.43% | -3.55% | -4.49% | 0.499 |
| B2_signalmv_K5 | 0.8172 | 11.77% | 12.16% | -31.52% | -6.04% | -8.04% | 0.530 |
| B3_rp_K5 | 0.7027 | 8.34% | 9.27% | -33.01% | -4.73% | -6.38% | 0.504 |
| B1_minvar_K5 | 0.5416 | 7.28% | 10.33% | -34.51% | -4.78% | -5.82% | 0.580 |
| B5_minvar_K6 | 0.5246 | 7.62% | 11.49% | -37.63% | -5.43% | -6.65% | 0.619 |

## 配对推断（vs A0 与 vs F4，12月区块 bootstrap 2000，BH 家族内校正）

- F4_ew vs A0_prod5: ΔSharpe -0.4868 [-0.7782, -0.2899] p=0.0000 BH=0.0000 早/晚 -0.332/-0.623 → not_improved_in_this_run
- A1_fm_newK5 vs A0_prod5: ΔSharpe -0.4603 [-0.8290, -0.1120] p=0.0120 BH=0.0147 早/晚 -0.033/-0.777 → not_improved_in_this_run
- A2_4leg_newK5 vs A0_prod5: ΔSharpe -0.4127 [-0.8021, -0.1748] p=0.0000 BH=0.0000 早/晚 -0.250/-0.546 → not_improved_in_this_run
- A3_4leg_newK6 vs A0_prod5: ΔSharpe -0.4361 [-0.8148, -0.2079] p=0.0000 BH=0.0000 早/晚 -0.279/-0.568 → not_improved_in_this_run
- B1_minvar_K5 vs A0_prod5: ΔSharpe -0.8247 [-1.5649, -0.3117] p=0.0050 BH=0.0069 早/晚 -1.128/-0.711 → not_improved_in_this_run
- B2_signalmv_K5 vs A0_prod5: ΔSharpe -0.5490 [-1.1580, -0.0686] p=0.0290 BH=0.0290 早/晚 -0.602/-0.553 → not_improved_in_this_run
- B3_rp_K5 vs A0_prod5: ΔSharpe -0.6635 [-1.2910, -0.1377] p=0.0200 BH=0.0220 早/晚 -0.902/-0.559 → not_improved_in_this_run
- B4_diag_minvar vs A0_prod5: ΔSharpe -0.5029 [-0.8798, -0.2731] p=0.0000 BH=0.0000 早/晚 -0.369/-0.625 → not_improved_in_this_run
- B5_minvar_K6 vs A0_prod5: ΔSharpe -0.8416 [-1.5113, -0.3721] p=0.0020 BH=0.0037 早/晚 -1.060/-0.788 → not_improved_in_this_run
- C1_frozen_covf vs A0_prod5: ΔSharpe -0.4155 [-0.8058, -0.1779] p=0.0000 BH=0.0000 早/晚 -0.258/-0.546 → not_improved_in_this_run
- C2_diag_cov vs A0_prod5: ΔSharpe -0.3311 [-0.6705, -0.1263] p=0.0040 BH=0.0063 早/晚 -0.192/-0.448 → not_improved_in_this_run
- A0_prod5 vs F4_ew: ΔSharpe +0.4868 [+0.2899, +0.7782] p=0.0000 BH=0.0000 早/晚 +0.332/+0.623 → strong_positive
- A1_fm_newK5 vs F4_ew: ΔSharpe +0.0266 [-0.2661, +0.4194] p=0.7750 BH=0.7750 早/晚 +0.299/-0.153 → promising_point_only
- A2_4leg_newK5 vs F4_ew: ΔSharpe +0.0742 [-0.0683, +0.1570] p=0.4250 BH=0.7103 早/晚 +0.083/+0.077 → promising_consistent
- A3_4leg_newK6 vs F4_ew: ΔSharpe +0.0508 [-0.0866, +0.1320] p=0.6920 BH=0.7612 早/晚 +0.054/+0.055 → promising_consistent
- B1_minvar_K5 vs F4_ew: ΔSharpe -0.3378 [-0.9517, +0.0852] p=0.1160 BH=0.3190 早/晚 -0.796/-0.088 → not_improved_in_this_run
- B2_signalmv_K5 vs F4_ew: ΔSharpe -0.0622 [-0.5346, +0.3575] p=0.6120 BH=0.7612 早/晚 -0.270/+0.070 → not_improved_in_this_run
- B3_rp_K5 vs F4_ew: ΔSharpe -0.1767 [-0.6300, +0.2595] p=0.3260 BH=0.7103 早/晚 -0.570/+0.064 → not_improved_in_this_run
- B4_diag_minvar vs F4_ew: ΔSharpe -0.0161 [-0.1966, +0.1135] p=0.6600 BH=0.7612 早/晚 -0.036/-0.002 → not_improved_in_this_run
- B5_minvar_K6 vs F4_ew: ΔSharpe -0.3548 [-0.8906, +0.0623] p=0.0790 BH=0.2897 早/晚 -0.727/-0.164 → not_improved_in_this_run
- C1_frozen_covf vs F4_ew: ΔSharpe +0.0713 [-0.0686, +0.1528] p=0.4520 BH=0.7103 早/晚 +0.075/+0.078 → promising_consistent
- C2_diag_cov vs F4_ew: ΔSharpe +0.1557 [+0.0540, +0.2040] p=0.0050 BH=0.0275 早/晚 +0.141/+0.175 → strong_positive

## FF6 / FF6+AP10_B / IPCA 定价 alpha

见 ipca_true_ff6.csv 与 ipca_true_ipca_alpha.csv（HAC 手动与 statsmodels 交叉校验通过）。

## 边界

- 2015–2025 为反复使用的开发历史（伪 OOS）；绝对可投资性受限。
- RESTATED 财报、估计借券 mix、合成期货对冲；本地数据 vintage 与同事不同（忠实度闸门量化）。
- 同事实现因子为事后风险基准；本实验可交易 Σ 用滞后实现因子协方差，二者不得混名。
- B 族 minvar/signalmv 为截负长仓代理；区间跨零的候选不采纳，保留研究记录。
