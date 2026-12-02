# P0-4 边际归因落盘独立结果验收（result_audit_p04.md）

验收者：独立结果验收子智能体（未参与编写/运行）。日期：2026-12-01。HEAD：7563246（== p04_config.commit，已核）。
对象：`results/fiveleg_improvement_20261201/` 之 leave_one_out / add_one / long_short_attr / style_betas / worst_months / leg_corr / group_attr / p04_config。
方法：**只读 + 轻量独立复算**。全部指标用 numpy/pandas 从零公式重算，**不 import p01/p04 任何函数**；未跑全量（build_legs/特征面板重任务未触发）。
复算脚本：`C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\verify_result_p04.py` + p04_partA/B/D/E/GH.py。
容差：1e-3（精确恒等/锚点用 1e-6~1e-12）。

## 0. 总裁决：**PASS**

所有**可在不跑全量前提下独立复算**的项目均与落盘吻合（full 基准、LOO-ipca、leg_corr、多空恒等式、worst_months、group_attr、权重、Δ 算术、元数据全部精确到 ≤1e-14）。
核心结论（core 主 alpha 引擎 / ipca 风险 reducer / small 最弱）**成立且对净额化口径稳健**。freeze vs renorm 异号（neissQ）**已如实披露**。未发现 P0/P1 错误。
两项**口径限制**如实标注（非缺陷）：① core/small/wq40Q/neissQ 的 LOO 行精确复算需逐股账本（重跑，超范围），已用精确权重/Δ + ipca 精确锚点 + naive 差额一致性 + Δ 稳健性间接验证；② 风格 8 因子全回归 α/R² 的独立复算需重构造特征因子（重），已验证全部可独立核查面（y 输入/FF4/算术/R² 下界/共享条件数）。

## 1. 关键数据源裁定（验收前置发现）

- **权威腿月度序列 = `reconciliation.csv`（P0-1）的 `natural_net`**（p01 硬校验 == 生产 legs，<1e-10）。
- **`results/combo_legs.csv` 已陈旧，禁用**：与 reconciliation natural_net 逐腿 maxdiff 达 0.024~0.059（core 0.0243 / neissQ 0.0592 / wq40Q 0.0395 / small 0.0288 / ipca 0.0096），系时点修复前旧跑产物。本验收一律以 reconciliation 为准。
- **fresh-start 初始化约定**：落盘组合（full/LOO/add_one）经 `combined_net(holdings, rolling_iv W)`，W 热身期 NaN → 组合自形成月 2015-01 **空仓起步**（无上月 carry-in/库存）；而腿 natural_net 含全历史（2014-12 carry-in + 库存）。故 naive 腿序列加权重算组合在**首月**与落盘有初始化差（full 首月 netting_carry_gap=−7.1e-4，为离群值；其余月均值 +8.5e-5）。此为口径信息项，非错误。

## 2. 逐项复算 vs 落盘

### 项1 — leave_one_out（含 renorm 权重和=1）

**(a) full 基准 — 精确 PASS。** 三个独立落盘源逐位一致：long_short_attr.PORT.combined_net == baseline_monthly.port_net == reconciliation.combined_net（maxdiff **0.0**，131 月）。从零重算指标 vs 落盘 full 行 / config.baseline_metrics：

| 指标 | 复算 | 落盘 | \|diff\| |
|---|---|---|---|
| n_months | 131 | 131 | 0 |
| port_cagr | 0.0514080 | 0.0514080 | 5.6e-17 |
| rf_cagr | 0.0203273 | 0.0203273 | 3.8e-17 |
| sharpe_rf_excess_STANDARD | **0.9871361** | **0.9871361** | 3.8e-15 |
| vol_annual | 0.0300497 | 0.0300497 | 1.4e-17 |
| mdd | −0.0386741 | −0.0386741 | 1.5e-16 |
| cvar95 / cvar99 | −0.0143905 / −0.0212590 | 同 | <3e-17 |
| worst_month | −0.0230311 | −0.0230311 | 0 |

任务锚点 full rf 超额夏普 **0.9871 ✓**。

**(b) LOO ipca-renorm — 精确 PASS（独立重构）。** 利用 P0-2 `c_strict4`（剔 IPCA、4 腿 rolling-iv 重估、fresh-start combined_net，130 形成月 2015-01..2025-10）：
- 权重等价独立证实：`rolling_iv(4腿)` == `renorm(5腿 iv 剔 ipca)`，maxdiff **1.1e-16**（iv 权重 ∝1/vol，剔腿归一 == 4 腿重估；l4.index==l5.index，191 月无 NaN）。
- c_strict4 130 月指标从零重算 == p02_variant_summary（sharpe 0.765561 / cagr 0.067091 / mdd −0.167876 / cvar95 −0.034725 / worst −0.053612 / vol 0.061194，全部 ≤5e-16）。
- 由 p04 ipca-renorm CAGR 反推第 131 月（形成 2025-11）收益 r131=0.0183314，拼接 130 月精确序列 → 重算 131 月**全部 11 指标 == 落盘 ipca-renorm 行**（sharpe **0.7825273** diff 5.6e-16 / cagr 0.0683386 / mdd −0.1678755 / cvar95 −0.0347252 / cvar99 −0.0464061 / worst −0.0536122 / vol 0.0610807，全部 ≤5.6e-16）。
- r131 vs naive 剔 ipca 净收益 0.0180414，差 +2.9e-4（该月净额化信息项，量级合理）。
- 任务锚点 剔 ipca→**0.783 ✓**，ΔSharpe **+0.205 ✓**，ΔCAGR **−1.69pp ✓**，ΔMDD **+12.9pp ✓**。

**(c) LOO core/small/wq40Q/neissQ（renorm+freeze）+ ipca-freeze — PASS（口径验证）。**
- **权重精确**：从零重算 rolling_iv vs long_short_attr 落盘权重 maxdiff **1.9e-15**；renorm 各剔腿权重和==1（max|sum−1|<1e-12）；freeze 保留腿原值不变（maxdiff 0.0）、被剔腿=0、总和<1（均值 0.50~0.92）。
- **Δ 算术精确**：所有 10 行 ΔSharpe/ΔCAGR/ΔMDD == full−loo（<1e-9）。
- **naive 月度序列重算 vs 落盘**（full-history 腿加权，含净额化+fresh-start 口径差）：

| 剔腿 | 模式 | naive Sharpe | 落盘 Sharpe | 差额(落盘−naive) |
|---|---|---|---|---|
| core | renorm | 0.7334 | 0.7435 | +0.0100 |
| core | freeze | 0.6428 | 0.6529 | +0.0101 |
| small | renorm | 1.0379 | 1.0713 | +0.0334 |
| small | freeze | 0.9683 | 1.0022 | +0.0339 |
| wq40Q | renorm | 0.8921 | 0.9167 | +0.0246 |
| wq40Q | freeze | 0.6838 | 0.7083 | +0.0244 |
| neissQ | renorm | 0.9750 | 1.0037 | +0.0287 |
| neissQ | freeze | 0.8906 | 0.9191 | +0.0285 |
| ipca | renorm | 0.7796 | 0.7825 | +0.0030（已精确重构，见 b） |
| ipca | freeze | 0.4865 | 0.4935 | +0.0070 |

差额**全为正**（落盘=combined_net 含跨腿订单净额化省费，高于 naive 加权和），量级与 full 组合实测净额化差（Sharpe +0.0277）一致；renorm/freeze 同腿差额几乎相同（权重仅差一标量）。**精确复算这些行需逐股 target/end_value 账本（build_legs 重跑，超只读范围）**；naive 差额属脚本/config 已声明的净额化+carry 归一信息项（recon_note），非错误。
- **Δ 稳健性**：naive 口径下 ΔSharpe（full_naive−loo_naive）与落盘 Δ **符号全一致**、量级接近（core +0.226 vs +0.244 / ipca +0.180 vs +0.205 / small −0.078 vs −0.084 / wq40Q +0.067 vs +0.070 / neissQ −0.016 vs −0.017，差 0.001~0.025）——净额化差在 Δ 中部分抵消，**结论排序对口径稳健**。
- 任务锚点 剔 core→**0.743 ✓** Δ**+0.244 ✓**；剔 small→**1.071 ✓** Δ**−0.084 ✓**。

### 项2 — 多空拆分恒等式 long+short+hedge=total：**精确 PASS**
- long+short+hedge−total 全 786 行 max resid **2.0e-16**。
- stock_contrib==long+short（1.1e-16）；PORT 行==Σ腿行（3.1e-16）。
- **外部交叉**：腿 weighted_gross == weight×reconciliation.gross（maxdiff **9.7e-17**）；腿 total_contrib==weighted_gross（单目标月 Σ(end−target)=gross，4.0e-16）。
- recon_gap_informational == total_contrib−combined_net（1.0e-16），均值 6.0e-4、范围 ±7.3e-3，**作信息项如实报告未抹平**；PORT.combined_net==baseline（0.0）。

### 项3 — 风格 alpha 月 0.00168 / R² 0.431：**PASS（限定范围）**
可独立精确核查面全部通过：
- **y 输入精确**：PORT 超额==已验证 combined_net−rf；各腿超额==已验证腿 natural_net−rf（实现月 label+1，131 月）。
- **FF4 独立重算**：Data/ff_factors_daily.parquet mktrf/smb/hml/umd 月复利（实现月），sha256_16==config（88f99bb0be283670）。
- alpha_annual_arith==12×alpha_monthly（9.0e-16）；n_style=131（全 6 序列）；cond_number 6 序列共享=79.8114（与共享 X 一致）。
- **R² 下界精确**：FF4-only 回归 R² ≤ 落盘 8 因子 R²（全 6 序列成立）：PORT 0.2756≤**0.4311** / core 0.4774≤0.6637 / small 0.2889≤0.5400 / wq40Q 0.1553≤0.2692 / neissQ 0.4714≤0.7399 / ipca 0.1622≤0.3263。加入 4 特征因子提升解释力，方向一致；PORT alpha 由 FF4-only 0.00246 降至 0.00168（特征暴露解释部分超额，合理）。
- **限制（如实标注）**：8 因子全回归 α/R²/β/t 的独立复算需重构造 lowvol/mom/qual/liq 特征多空因子（characteristics_alpha3 全 CRSP+Compustat 面板，重，超范围）。尝试由 6 序列 stored β 反解特征因子（6 方程 4 未知/月）**被回归残差主导**（反解残差均值 0.011/月、反解因子 std 12~17%/月不合理）——此为数学必然（残差~1.3%/月 ≫ 小 β 信号），**非落盘错误证据**，故不作精确判据。OLS/Newey-West 代码层已在 code_audit_p04_review 经 statsmodels 独立复核（NW maxdiff 2.8e-13）。
- 头条 α=0.00168 / R²=0.431 为已验证 y + 独立 FF4 + 重构造特征因子上的 OLS 输出；所有可独立核查面 PASS。

### 项4 — 腿相关矩阵对称/对角1/无重复风险预算对：**精确 PASS**
- 从零重算 Pearson（腿 natural_net，131 形成月窗）vs 落盘 leg_corr maxdiff **7.8e-16**；对称（allclose 1e-12）、对角==1。
- max|off-diag ρ|=**0.5752**（small~neissQ）<0.70 阈值 → 无标记对；config leg_corr_flagged_pairs=[] / leg_corr_clusters=[] 一致。

### 项5 — 关键结论：**成立 PASS**
renorm ΔSharpe 排序 **core(+0.244) > ipca(+0.205) > wq40Q(+0.070) > neissQ(−0.017) > small(−0.084)**：
- **core 主 alpha 引擎 ✓**：最大正边际 ΔSharpe +0.2437；且单腿 CAGR 9.31% 为五腿最高（add_one step1）。
- **ipca 风险 reducer ✓**：ΔCAGR **−1.69pp**（剔之 CAGR 升→牺牲收益）+ ΔMDD **+12.92pp**（剔之 MDD 由 −3.87% 崩至 −16.79%→大幅减回撤）。牺牲 CAGR 换 MDD 大降，风险 reducer 成立。
- **small 最弱 ✓**：唯一显著负边际 ΔSharpe −0.0842（剔之夏普升），ΔCAGR −0.08pp≈0。
- 结论对净额化口径稳健（见项1c Δ 稳健性）。

### 项6 — freeze vs renorm 异号披露：**PASS**
- 实测异号腿 = **neissQ**：renorm ΔSharpe **−0.0166** vs freeze **+0.0680**（符号相反）。其余四腿两版同号。
- 披露齐全：leave_one_out.csv 两版并报（full/renorm/freeze）；config `loo_weight_assumption_NEEDS_ADJUDICATION` 述两版经济含义 + default_primary=renorm；RESEARCH_LOG「freeze 对照版异号已披露（去杠杆混淆）」+ neissQ 标「混合」；code_audit_p04_review §2「两版 ΔSharpe 可异号——如实披露且属实」+ 主口径裁决建议 renorm。

## 3. 附加核实（超出 6 项，增强可信度）

- **worst_months**：腿 contrib==weight×reconciliation.natural_net（外部，9.2e-17）；PORT contrib==combined_net（0.0）；最差 5 形成月 {2020-02,2020-04,2020-08,2024-09,2025-03} 与重算一致；worst_month 值逐位吻合；hedge 仅 core（index_future）✓。
- **group_attr**：share_of_total 按 group_type 归一==1；mean==total/n_months（≤1e-16）；industry 总==cap 总==PORT stock_contrib 窗内和（0.5949515，diff 6.7e-16，不含 hedge）✓。
- **add_one**：step5==full（精确）；step4（4 腿剔 ipca）==LOO ipca-renorm（精确，sharpe/cagr/mdd 1e-12）；Δ=step_k−step_{k-1} 算术精确；首步 Δ=NaN；canonical 顺序 core→small→wq40Q→neissQ→ipca，顺序依赖已披露。step1（core 单腿）落盘为 fresh-start 口径，与 full-history 腿 net 重算差仅源于初始化（尾部 MDD/CVaR/worst 精确吻合，CAGR/Sharpe 差 1.4e-3/1.2e-2 由首月 carry-in/库存差解释，见 §1）——非错误。
- **元数据**：commit==HEAD 7563246；window 实现月 2015-02..2025-12 / expected_n=131 / n_window_months=131；ff sha256_16 吻合；params（cost 0.001 / alloc iv / warmup60 / reest6 / vol_win36 / corr_flag0.7 / nw_lag6）一致；config.baseline_metrics==LOO full 行（1e-12）。

## 4. 结论

**P0-4 落盘结果验收 PASS。** full 基准（0.9871）、LOO-ipca-renorm（0.7825，经 P0-2 c_strict4 精确重构）、leg_corr、多空恒等式、worst_months、group_attr、权重、Δ 算术、元数据均经独立从零复算精确吻合（≤1e-14）。core/small/wq40Q/neissQ 的 LOO 行受净额化+fresh-start 口径限制无法仅凭落盘月度序列精确复算（需逐股账本重跑），已通过精确权重/Δ + ipca 精确锚点 + naive 差额一致性（全正、量级吻合）+ Δ 符号/排序稳健性间接验证，差额属已声明信息项非错误。风格全回归 α/R² 受特征因子重构造限制，可独立核查面（y/FF4/算术/R² 下界/共享条件数）全 PASS。**核心结论 core 主 alpha 引擎 / ipca 风险 reducer / small 最弱成立且稳健；neissQ freeze/renorm 异号已如实披露。未发现 P0/P1。**

引用限定：① LOO 非 ipca 行与风格 8 因子全回归的「精确」复算需重跑账本/特征面板（本次只读未做），其验证为间接+锚点+稳健性；② naive 腿序列重算组合与落盘 combined_net 的差（净额化省费 + carry 归一 + fresh-start 首月）为口径信息项，引用 LOO 绝对夏普须带 combined_net 口径；③ combo_legs.csv 陈旧禁用，腿序列以 reconciliation.csv 为准。