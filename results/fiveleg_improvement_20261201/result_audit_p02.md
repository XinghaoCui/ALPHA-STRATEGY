# P0-2 结果独立验收报告（result_audit_p02.md）

- 验收人：独立结果验收子智能体（未参与 P0-2 编写/审查）
- 日期：2026-12-01；仓库 HEAD `756324697ee952147c528784730c44dd74be1318`（与 p02_config.json commit 一致）
- 方法：**只读 + 轻量独立复算**。不 import p01/p02 任何函数；全部指标用 numpy/pandas 从零公式重算；
  rf 从原始 `Data/ff_factors_daily.parquet` 日度 rf 按实现月复利独立重构（6561 天，1999-12→2025-12）。
  未跑全量回测、未改任何既有文件。
- 复算脚本：`C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\verify_result_p02.py`
  （输出日志 `verify_p02_out.txt`，300 行，exit 0）
- 容差：一般项 1e-3；精确复现项（同种子 bootstrap、跨面板）1e-6/1e-12。
- 数据指纹核对：ff parquet sha256_16=`88f99bb0be283670`、发布 holdings sha256_16=`57b8507ae8e36621`，均与 config 一致。

## 总判定：**PASS**（6 项全部数值核实通过；第 3 项附 1 条措辞旗标，非数值错误）

---

## 1. 五腿组合 130 月 + 腿级 190 月：rf 超额标准夏普独立复算 — PASS

口径：Sharpe = √12·mean(port_net−rf)/std(port_net−rf, ddof=1)，rf=实现月(label+1)日度复利。
窗口核实：组合 130 月（实现 2015-02-28→2025-11-30；形成 2015-01-30→2025-10-31），
腿级 190 月（实现 2010-02-28→2025-11-30）；realized=formation+1 逐月核对 0 偏差；
独立重构 rf 与落盘 rf 列 max|diff|=9.9e-17；excess=port_net−rf 恒等式 max|diff|≈1e-16。

组合级（p02_variant_returns.csv 130×9 → vs p02_variant_summary.csv，全部 10 项指标核对）：

| 变体 | 复算 Sharpe | 落盘 Sharpe | \|diff\| | 复算 CAGR | 复算 MDD |
|---|---|---|---|---|---|
| a_hist_ipca5 | 0.9780298099 | 0.9780298099 | 3.7e-15 | 5.0964% | −3.867% |
| b_fixed_rf_ipca5 | 1.0157287025 | 1.0157287025 | 4.2e-15 | 5.3193% | −4.036% |
| c_strict4 | 0.7655609774 | 0.7655609774 | 1.1e-16 | 6.7091% | −16.788% |
| d_ols_kpub5 | 0.6476921232 | 0.6476921232 | 4.6e-15 | 3.9790% | −6.350% |
| e_shrunk_mu5 | 0.9583885753 | 0.9583885753 | 1.7e-15 | 5.2310% | −4.218% |
| f_minvar5 | 0.9694095039 | 0.9694095039 | 1.7e-15 | 7.2644% | −11.686% |
| f_invvol5 | 0.9590989155 | 0.9590989155 | 2.1e-15 | 7.2263% | −11.846% |
| aux_ipca_mu5 | 0.4286005529 | 0.4286005529 | 1.6e-15 | 3.9230% | −8.632% |
| aux_diag_cov5 | 0.5363502869 | 0.5363502869 | 1.3e-15 | 4.4238% | −8.472% |

CAGR/rf_cagr/cagr_diff/geo_excess/DEPRECATED 列/vol/cvar95/worst_month 同样全部通过（max|diff|≤5e-15）。
DEPRECATED 列口径核实=√12·mean(port)/std(port,ddof=1)（不扣 rf），与标准列明确区分，未冒充。
comp_common 与 p01_realized_win 两行逐位相同（完整结算过滤后两窗重合，如实双标）。

腿级（p02_leg_returns.csv 190×8 → vs p02_leg_summary.csv）：8 腿 Sharpe/CAGR/MDD/vol/worst 全部通过
（max|diff|≤7e-15）。腿级 Sharpe：a_hist 0.5866、b_fixed_rf 0.9769、d_ols_kpub 0.1917、
e_shrunk_mu 0.8867、aux_ipca_mu **−0.5619**、aux_diag_cov **−0.1816**、f_minvar 0.6586、f_invvol 0.6339。
p02_attribution.csv 的 leg_rf_excess_sharpe/leg_cagr/leg_mdd 与腿级汇总及本次复算三方一致。
费用口径核实：ipca_fixed_returns.cost = 2×0.001×turnover（双边各 10bp，turnover 单边），max dev 1.1e-15。

## 2. 关键结论核实 — PASS（全部成立）

| 结论 | 复算值 | 声称值 | 判定 |
|---|---|---|---|
| b 新固定 K6 夏普 | 1.01573 | ~1.016 | 成立 |
| a 历史 K9 夏普 | 0.97803 | ~0.978 | 成立 |
| b−a ΔSharpe | +0.03770 | +0.038 | 成立（温和改善） |
| c 严格四腿 CAGR | 6.7091% | ~6.71% | 成立 |
| c 夏普 / MDD | 0.76556 / −16.788% | ~0.766 / ~−16.8% | 成立 |
| aux_ipca_mu 夏普 | 0.42860 | ~0.429 | 成立 |
| aux_diag_cov 夏普 | 0.53635 | ~0.536 | 成立 |

"IPCA 边际价值=完整协方差+低波分散，非收益预测"：**成立且证据更强**——
纯 IPCA 收益预测腿（aux_ipca_mu）190 月腿级夏普为**负**（−0.562，CAGR −1.05%），
纯对角 D 腿亦为负（−0.182）；仅 mu 或仅对角 D 的组合夏普（0.429/0.536）显著低于完整 IPCA（1.016，
vs_a CI 全负）；剔 IPCA（c）CAGR 升至 6.71% 但波动 3.01%→6.12%、MDD −3.87%→−16.79%、夏普 0.978→0.766。
注意事项（如实标注）：c vs_a ΔSharpe CI [−0.567,+0.152] **跨零**，夏普下降本身在 95% 水平不显著；
"崩坏"结论主要由 MDD/波动的量级变化支撑，而非夏普差的显著性。aux_ipca_mu vs_a CI 全负（显著差）。

## 3. K 选择 — 数值 PASS；"旧口径选4"措辞旗标（P2，建议修正日志表述）

- p02_kgrid.csv 独立核对：rf 超额目标 argmax = **K=6，score=0.1171500782**（≈0.1172），
  候选 {2:−0.4612, 4:−1.4278, 6:+0.1172, 8:−0.2671, 10:−0.9291}；weak_id/ridged 全 False，val_months=36。
  与 config chosen=6、k_mapping new_fixed_K=6 一致。**PASS**
- **旗标**：RESEARCH_LOG "旧 mean/std 口径选4" 在**真实 kgrid 上不成立**——
  旧目标列 val_net_sharpe_old_DEPRECATED 的 argmax 同为 **K=6（0.9181）**（K=4 仅 −0.4575）。
  "新选6/旧选4" 仅出自**合成桩单元测试** `test_p02.py:132-161`（构造的 val_ret 下旧口径选4，
  已核实该测试逻辑），用于证明目标函数确实改变；code_audit_p02.md §6 对此标注正确，
  但 RESEARCH_LOG 第 23 行把合成桩结论与真实网格数字并排陈述、未加"合成示例"限定，易误读。
  建议日志改为"（合成桩示例中旧口径选4；真实网格旧口径亦选6，发布版 K*=9 系原发布切分 val_months=35 下旧口径所选）"。
  此为措辞/可追溯性问题，**不影响任何落盘数值与 K=6 选择正确性**。
- PIT 闸门核对（p02_refit_audit.csv）：decision=2010-01-29；train 2001-07-31→2006-11-30；
  validation 2006-12-29→2009-11-30（36 月，与网格 val_months 一致）；
  **refit_end=2009-11-30 < decision**；**latest_realized_at=2010-01-04 ≤ decision**；
  一次选择后冻结，部署 2010-01-29→2025-11-28，n_targets=191。发布 K*=9 经
  `results/ipca_full_meta_20100101.csv` Kstar_valsharpe=9 独立核对一致。**PASS**

## 4. 配对区块 CI — PASS（同种子精确复现 + 异种子稳健）

独立重写配对循环 12 月区块 bootstrap（4000 draws，percentile 2.5/97.5，ΔSharpe 用 ddof=1）：

| CI | 复现（原种子） | 落盘 | \|diff\| |
|---|---|---|---|
| b vs_a ΔSharpe（seed 20261302） | [−0.1730565875, +0.2821520625] | [−0.1730565875, +0.2821520625] | ≤2.1e-15 |
| b vs_a ΔAnn | [−0.0046672594, +0.0082745564] | 同 | ≤5.2e-17 |
| c vs_a ΔSharpe（seed 20261303） | [−0.5674577520, +0.1523451110] | 同 | ≤4.1e-15 |
| aux_ipca_mu vs_a（seed 20261308） | [−0.8779354835, −0.2727969112] | 同 | ≤5.0e-15 |
| b vs_c（seed 20261402） | [−0.1096771349, +0.6147356070] | 同 | ≤3.9e-15 |

b vs_a CI [−0.173,+0.282] **跨零**，点估计 +0.0377 落在 CI 内 → "温和改善、非显著"结论成立。
异种子稳健性：seed=987654321 复算 b vs_a CI [−0.1800,+0.2765]，宽度 0.4565 vs 0.4552，仍跨零 →
CI 非种子巧合，区块方案合理（12 月区块覆盖年度季节性，n=130 循环区块）。

## 5. ipca_fixed_targets.csv 逐股目标 PIT — PASS（结构级）

- 504,429 行 × 3 列，列名恰为 date/permno/target_weight；无 NaN、无 (date,permno) 重复；
  行数=config stock_months。
- 191 个唯一形成日 2010-01-29→2025-11-28，全部为交易月末日（与 FF 交易日历逐月核对 0 偏差）；
  首日=选 K 决策日；每日标的数 ≤2801（top_univ=3000 内）。
- 逐日 gross=Σ|w|=1（max|gross−1|=1.1e-13，美元中性归一）；逐日 net 均值 −0.0490906723，
  与 p02_attribution b_fixed_rf net_exposure_mean 一致（2.1e-14）→ 目标文件与归因同源可追溯。
- 无未来信息（结构级证据）：模型 2010 时点一次拟合冻结，refit_end<decision、
  latest_realized_at≤decision（第 3 项已核）；目标只存在于形成日、不含任何收益列。
  特征级 PIT（滞后特征/次日成交/未来扰动不变）由 code_audit_p02 审查包与 test_p02 扰动测试覆盖
  （审查 PASS），本验收未重跑全量拟合，如实注明验证边界。
- **RESTATED 标注**：config `ipca_panel.RESTATED="Compustat RESTATED基本面，非严格as-reported PIT"`
  显式存在；结论不得宣称严格 as-reported PIT（与预注册 §7/§11 一致）。**PASS**

## 6. 跨面板一致性与右删失 — PASS

- 跨面板一致性（落盘可核代理，全部 **0.00e+00**）：
  ① p02_variant_returns.a_hist_ipca5 vs P0-1 baseline_monthly.port_net（**两次独立全量运行、独立面板**）
  130 月逐位 max|diff|=0.00e+00；
  ② p02_leg_returns.b_fixed_rf vs ipca_fixed_returns.port_net max|diff|=0.00e+00；
  ③ reconciliation.csv（1492 行）diff_vs_legs_column max|diff|=0.00e+00。
  说明：脚本内 d1-vs-d2 发布版 book 硬校验（阈值 1e-10，超限 RuntimeError）的精确 diff 仅打印 stdout
  未落盘；全量正常完成+上述代理逐位为 0，与日志"跨面板一致性 0.00e+00"相符。建议后续把该 diff 落 config（P3 改进）。
- 右删失第 131 月：baseline_monthly 含 131 月（末形成月 2025-11-28，实现 2025-12，延迟退出不可观测）；
  p02 全部收益序列经 settled_only 剔除该月 → 组合 130=131−1、腿级/fixed_returns 190（末形成月 2025-10-31）；
  目标文件保留 191 形成日（含 2025-11-28，供生产接线）与 n_targets=191 一致。
  config windows.p01_realized_win.note 明示"末形成月2025-11延迟退出右删失→剔除"，未把部分期年化。**如实标注，PASS**

---

## 遗留旗标汇总（均不阻断验收）

| 级别 | 事项 | 建议 |
|---|---|---|
| P2 | RESEARCH_LOG "旧mean/std口径选4" 未注明系合成桩示例；真实 kgrid 旧口径亦选 K=6 | 修正日志措辞（第 3 项） |
| P3 | d1-vs-d2 跨面板精确 diff 仅 stdout，未落盘 | 后续运行写入 config |
| 备注 | c vs_a 夏普差 CI 跨零，"剔IPCA崩坏"由 MDD/波动量级支撑 | 对外表述保留该限定 |

## 结论

**P0-2 落盘结果验收 PASS。** 9 个组合变体（130 月）与 8 条腿（190 月）的全部统计量经独立从零复算
与落盘值在机器精度内一致（max|diff|≤7e-15，远优于 1e-3 容差）；rf 独立重构一致；
K=6（rf 超额 0.1172）选择、PIT 闸门、配对 CI（同种子精确复现+异种子稳健）、逐股目标结构、
RESTATED 标注、跨面板 0.00e+00、右删失剔除均核实成立。核心结论
（b 1.016 vs a 0.978 温和改善非显著；IPCA 价值在协方差/低波分散而非收益预测；五腿含 IPCA 为更优风险调整产品）
**全部成立**。唯一旗标为研究日志一处措辞（合成桩"旧选4"与真实网格混排），建议修正，不影响数值与结论。