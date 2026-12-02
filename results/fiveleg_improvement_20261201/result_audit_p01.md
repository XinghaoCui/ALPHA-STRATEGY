# P0-1 落盘结果独立验收报告（result_audit）

- 验收角色：独立结果验收子智能体（未参与 P0-1 编写/审查）
- 验收时间：2026-12-01（本地）
- 验收对象：`results/fiveleg_improvement_20261201/` 下 baseline_monthly.csv / baseline_stats.csv / baseline_config.json / reconciliation.csv / caliber_mapping.csv
- 方法：**不信任落盘值**。月度指标全部从 baseline_monthly.csv 原始 port_net/rf 用纯 Python 标准库独立重算（两遍法均值/样本方差、math.fsum 求和、直接连乘与 log1p 双路几何年化互验、手工实现 np.quantile 线性插值分位），不复用 p01_baseline.py 任何代码路径；pandas 仅用于只读 rf 源 parquet 做交叉验证。reconciliation 从 CSV 原始列重算硬校验差。
- 约束遵守：只读仓库 + 轻量复算；未运行 build_legs；未修改任何既有文件；本报告为唯一新增文件。
- 复算脚本：`C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\verify_result_p01.py`（`py -3.14 -B` 运行，35 项自动断言全过）
- 容差：复算 vs 落盘 1e-4（任务规定）；reconciliation 硬校验 1e-10。

## 总结论：**验收通过（PASS）**

35/35 项复算核对通过，最大偏差 2.2e-16（机器精度级）。**P0 不一致：0；P1 不一致：0。** 2 条信息性观察（O1 数据源溯源、O2 对账表列完整性建议），均不构成本次落盘结果的计算错误，见文末。

## 逐项复算 vs 落盘（任务清单 1–9）

### 1. 月数与主窗 — PASS
| 项 | 复算 | 落盘 | 判定 |
|---|---|---|---|
| n_months | 131 | 131.0 | PASS（差 0） |
| 实现月序列 | 2015-02..2025-12 逐月连续、无重复、无缺月 | 同 | PASS |
| 形成月标签 | 2015-01..2025-11（131 个，唯一） | config.window.formation_labels 同 | PASS |

### 2. port_cagr — PASS
- 复算 `(1+port_net).prod()^(12/131)-1` = **0.05140799727449186**；落盘 0.05140799727449186；差 **0**。
- 直接连乘与 log1p/exp 双路结果一致（<1e-12），排除连乘精度问题。≈0.051408 ✓

### 3. rf_cagr / cagr_diff — PASS
- rf_cagr 复算 = **0.020327318896289137**；落盘同；差 0。≈0.020327 ✓
- cagr_diff 复算 = **0.03108067837820272**；落盘同；差 0。≈0.031081 ✓

### 4. 标准 rf 超额夏普 — PASS
- 复算 `sqrt(12)*mean(port_net-rf)/std(port_net-rf, ddof=1)` = **0.9871360629250525**
- 落盘 sharpe_rf_excess_STANDARD = 0.9871360629250523；差 **2.2e-16**（末位 ulp）。≈0.987136 ✓
- 确认为 rf 超额口径（非旧 mean/std），rf 按实现月匹配（见第 9 项源数据验证）。

### 5. 风险指标 — PASS（全部差 0）
| 指标 | 复算 | 落盘 | 备注 |
|---|---|---|---|
| mdd（含起始净值1） | -0.03867413728429148 | 同 | 峰 2025-03 → 谷 2025-07；首月亏损即计入（peak clip≥1）✓ |
| cvar95 | -0.014390546286371568 | 同 | 线性插值分位阈值 -0.00832337，尾部 7 个月均值 |
| cvar99 | -0.02125904542557085 | 同 | 阈值 -0.0183731，尾部 2 个月均值 |
| worst_month | -0.0230311465139298 | 同 | 2025-04 |
| longest_recovery_months | 16 | 16.0 | 最长水下连续段 2019-11..2021-02（含起始1约定） |
| recovery_right_censored | 0 | 0.0 | 期末净值高于历史峰值，未右删失 |

附加指标同过：geo_excess_cagr 0.030461478196843306（差0）、arith_excess_annual 0.030521978551070153（差6.9e-18）、sharpe_mean_std_DEPRECATED 1.6865889158155825（差0）、vol_annual 0.030049682439818575（差0）、skew -0.07026099062055267（差2.8e-17，调整Fisher-Pearson两种等价公式互验一致）。

### 6. reconciliation.csv 硬校验 — PASS
结构：1492 数据行 = 1361 逐腿行（core 263 / small 298 / wq40Q 309 / neissQ 300 / ipca 191，各腿日期递增唯一）+ 131 组合行。

| 校验 | 从CSV复算 | config 落盘 | 阈值 | 判定 |
|---|---|---|---|---|
| 逐腿 max\|recon_natural_net − natural_net\| | 1.3877787807814457e-17 | max_leg_recon_diff 1.388e-17 | <1e-10 | PASS |
| 逐腿 diff_vs_legs_column（vs 生产腿列） | 0.0（每腿常数） | 含于上行 | <1e-10 | PASS |
| 组合 max\|recon_net − combined_net\| | 3.469446951953614e-18 | 3.469446951953614e-18（精确一致） | <1e-10 | PASS |
| 组合 max\|recon_cost − combined_cost\| | 6.071532165918825e-18 | 6.071532165918825e-18（精确一致） | <1e-10 | PASS |
| book_series 桥接差 | CSV 未落 recon_book_series_net 列，无法直接重算；桥接恒等式自洽残差 1.2e-17 | 2.255e-17 | <1e-10 | PASS（间接，见O2） |
| turnover 差 | 由 charge=2·cost·turnover 恒等式间接推得 ≈3.04e-15（残差6.07e-18/0.002） | 2.998e-15 | <1e-10 | PASS（间接，见O2） |

组合行与月度表连接校验：131 个组合日期 == baseline_monthly 形成月日期（逐行相等）；**combined_net == port_net 逐行 bit 级一致（差 0）**。
内部恒等式：combined_cost = internal_cost + boundary_charge（残差 6.1e-18）；netting_carry_gap = combined_net − naive_weighted_sum（残差 0）；boundary_charge = 2·cost·turnover（残差 6.1e-18）；隐含换手/费用无负值；单腿 carry 递推 rc_prev=carry_{t-1}/(1+natural_{t-1}) 下隐含换手全部非负。

**naive 加权和差如实标信息项：PASS。** max|gap| 复算 = **0.0009902562291259492**，与 config `max_naive_weighted_gap_INFORMATIONAL` 精确一致；均值 +7.9e-5，范围 [-7.1e-4, +9.9e-4]。config 键名带 INFORMATIONAL 后缀，代码硬闸门列表（p01_baseline.py:365-368）明确不含该项，运行日志亦标注"信息项,订单净额化+carry归一"。未冒充硬校验、未隐瞒。✓

### 7. caliber_mapping.csv 口径映射 — PASS
| 行 | sharpe | status | 核验 |
|---|---|---|---|
| 旧mean/std(11-26官方版) | 1.707 | DEPRECATED-待刷新 | 历史锚点（0.0508/-0.0406）如实保留 ✓ |
| 旧mean/std(11-30时点安全版) | 1.687 | DEPRECATED-仅旧实验内部同口径比较 | 本次独立重算旧口径 = 1.6865889158 → 三位小数 1.687 ✓；标注"收益路径相同,仅标签月" ✓ |
| 新标准rf超额(实现月label+1) | 0.9871360629250523 | **CURRENT-唯一主口径** | sharpe/cagr/mdd 与 baseline_stats 精确一致（差0）✓；rf_matching=实现月严格匹配(预注册§1主口径) ✓ |
| rf超额(标签月匹配) | 1.0068538015399215 | REFERENCE-ONLY | 从日度 rf 源独立按标签月重算 = 1.0068538015399215（差0）✓；标注"错配,仅映射参考,不作主口径" ✓ |

旧 1.687 → 新 0.987 的降级映射正确：两条旧口径均 DEPRECATED，唯一 CURRENT 为标准 rf 超额口径；标签月~1.007 vs 实现月~0.987 差 0.0197≈0.02，与 PRE_REGISTRATION.md §1 第19行预注册一致。✓

### 8. baseline_config.json 完整性 — PASS
- 必备字段齐全：version=p01-baseline-v1、mode=full、commit、created_utc、python/pandas/numpy、semantics（纯多空P&L+实现月rf超额过渡口径，总资本现金账本属P0-3）、data（ff路径/sha256_16/n_rows/start/end、crsp、ipca_targets）、params（5腿、variant equal/1000/0.6、small_band、alloc=iv、warmup=60、reest=6、vol_win=36、cost=0.001、leg_start=2010-01-01）、window（caliber=实现月(label+1)、2015-02-01..2025-12-31、n_months=131、formation_labels）、legs_shape/legs_range、reproduction_vs_1130、reproduction_pass、sharpe_label_month_REFERENCE、reconciliation_checks（含 tolerance=1e-10）。缺失字段：无。
- **commit 验证**：756324697ee952147c528784730c44dd74be1318 存在于仓库且 == 当前 HEAD（2026-11-30 23:28:17 +0800）；created_utc 2026-12-01T06:22:17Z 晚于 commit，与文件 mtime 一致。✓
- **运行时版本**：实测 python 3.14.4 / pandas 3.0.3 / numpy 2.4.6，与 config 逐项一致。✓
- **数据指纹**：ff_factors_daily.parquet 实测 sha256 前16位 = 88f99bb0be283670（一致）、6561 行（一致）、1999-12-01..2025-12-31（一致）。✓
- **窗口 vs 数据**：start/end/n_months/formation_labels 与 monthly CSV 实际序列逐项吻合。✓
- **复现锚点**：cagr_diff_vs_1130 = 7.9972744918555e-06、sharpe_diff = -0.0004110841844175983、mdd_diff = 2.5862715708521722e-05，三项均由本次独立重算值减 11-30 文档常数（0.0514/1.687/-0.0387）精确复现；reproduction_pass=true 与阈值（0.002/0.02/0.002）判定一致。✓
- **内部一致性**：legs_shape [311,6] = 2000-01..2025-11 共311月 × 6列（5审计腿 + wq40M 基线参考列，exp_combo_methods.py:393 注释证实）；ipca 账本 191 月（2010-01..2025-11）− warmup 60 = 131 组合有效月，与主窗构造吻合。✓

### 9. baseline_monthly.csv 逐行抽查（全量131行，非抽样） — PASS
- **excess = port_net − rf**：131/131 行成立，最大差 **0.0**（bit 级）。
- **实现月 = 形成月 + 1**：131/131 行成立；realized_month 均为自然月末日（含 23:59:59.999999 月末约定），序列连续无重复。
- **rf 非负合理**：131 行 rf ≥ 0，无负值；范围 [0, 0.004610134]（最高月≈5.67%年化，2025年末水平）；63 个零值月分布于 2015(11)/2016(12)/2017(12)/2020(9)/2021(12)/2022(7)，量级处于美元短端利率合理区间。
- **rf 源数据交叉验证（加强项）**：从指纹一致的 ff_factors_daily.parquet 日度 rf 按自然月复利 `(1+rf).prod()-1` 独立重算，再按实现月匹配，与 CSV rf 列 **131/131 行 bit 级一致（差 0.0）**。实现月匹配规则（label+1）在源数据层面得到证实，非仅标签自洽。

## 信息性观察（不构成 P0/P1，不影响验收结论）

- **O1（数据源溯源，建议转数据审计 track）**：rf 源文件 2016/2017/2021 全年 rf 精确为 0，且 2018/2019/2022 年化水平（2.54%/2.55%/1.29%）与公开 Ken French RF 存在差异（如 2017 年公开值约 0.9%，非 0）。若该 parquet 声称为 Ken French 官方数据，需核实其来源与构造方式（可能为重构/截断序列）。**就 P0-1 而言内部一致性无瑕疵**：月度 rf 与指纹化源文件逐 bit 吻合，config 已如实记录指纹；本观察针对输入数据的外部效度，不针对本次计算。
- **O2（P2 改进建议，对账表可审计性）**：reconciliation.csv 未落 `recon_book_series_net` 与 `recon_turnover` 两列，致 5 项硬校验中桥接差（2.26e-17）与 turnover 差（3.00e-15）无法仅凭 CSV 直接重算（本次以恒等式间接验证，均 ≪1e-10）。建议后续运行补落这两列，实现全部硬校验离线可复算。

## 验收判定

**P0-1 落盘结果验收通过。** 任务清单 9 项全部 PASS；35 项自动核对 0 失败；复算与落盘最大偏差 2.2e-16 ≪ 1e-4；硬校验全部 <1e-10；naive 加权和差如实标信息项；旧口径 1.687/1.707 均正确标 DEPRECATED，唯一主口径为实现月 rf 超额夏普 0.987136；config 版本/commit/窗口/口径/数据指纹完整且经外部验证（git HEAD、文件哈希、运行时版本）。无 P0/P1 不一致。O1/O2 为信息性观察与改进建议，不阻塞验收。