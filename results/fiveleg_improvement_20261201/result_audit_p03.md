# P0-3 总资本账本 独立结果验收报告

- 验收对象：`results/fiveleg_improvement_20261201/p03_pb/`（PB 主口径）、`p03_regt/`（Reg T 保守），各含 p03_ledger_monthly.csv / p03_stats.csv / p03_reconciliation.csv / p03_config.json。
- 方法：独立复算。不信任落盘值，不导入生产代码（p03_capital_ledger / p01），仅从 ledger 原始分项（L/S/F/rf/ls_net）+ config 重新推导全部 8 个分项、资本结构与全部指标；rf 另从 `Data/ff_factors_daily.parquet` 独立日度复利核对；ls_net 与 p01 `baseline_monthly.csv` 逐行比对。
- 窗口：131 个实现月 2015-02..2025-12（形成月 2015-01..2025-11，+1 偏移逐行核对通过）。commit 7563246（与两版 config 一致）。环境 py 3.14.4 / pandas 3.0.3 / numpy 2.4.6。
- 复算脚本：`C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\verify_result_p03.py`，完整输出 `verify_p03_out.txt`（同目录）。

## 总体判定：PASS

41/41 项复算校验通过（复算 vs 落盘最大偏差 ≤9.5e-15，远优于 1e-4 容差；硬恒等式残差 ≤2.4e-16 < 1e-10）。1 项 minor 文档发现（借券阶梯未标 ESTIMATE，见第 7 项），不影响数值验收。

## 逐项复算结果

| # | 验收项 | 复算 vs 落盘 | 判定 |
|---|--------|--------------|------|
| 1 | total_net 恒等式（逐行分项和=total） | 8 分项+资本结构全部从 L/S/F/rf/config 独立重推，与落盘最大差 2.22e-16；逐行 total−分项和残差 PB 2.36e-16 / RegT 2.10e-16（<1e-10） | PASS |
| 2 | rf 入账一次（净基数=E−N） | PB 净 rf 基数=E−N 最大偏差 8.84e-14；RegT（short_margin_earns_rf=False）=E−N−0.5·S，偏差 5.87e-14（68 个 rf>0 月）。ls_net 与 p01 baseline port_net 逐行差 0.0（绝对收益、同窗）；total−ls 仅含资本分项，无对股票 P&L 重复计 rf；rf 与独立日度复利实现月值差 9.89e-17 | PASS |
| 3 | rf 超额标准夏普 √12·mean(e)/std(e,ddof=1) | PB 1.366248 / RegT 1.175417 / 纯多空 0.987136；与落盘差 ≤8e-15，与任务锚点（1.366/1.175/0.987）一致 | PASS |
| 4 | CAGR / MDD / CVaR | PB CAGR 6.2444%、RegT 5.6545%、纯多空 5.1408%；MDD/CVaR99/CVaR95/vol/worst 全表重算与落盘差 ≤8e-15（数值见下表） | PASS |
| 5 | 资本结构 | 现金 C=E−margin_actual（残差 ≤2.2e-16）；资产负债表 E=L+m_S·S+m_F·F+C−B（≤2.2e-16）；B=max(0, L+m_S·S+m_F·F−E)（≤5.9e-17）。PB m_L=m_S=0.15、RegT 0.5/0.5、m_F=0.1 配置读取正确。PB 借款恒 0；RegT 仅 2 个月借款（max B=0.0243），均未超贷款价值上限 (1−m_L)·L，n_margin_violations=0，标志列一致 | PASS |
| 6 | 两版差异来源 | 输入 ls_net/rf/L/S/F 完全一致。夏普差 0.190831，精确分解：short_margin_earns_rf 开关贡献 0.190785（99.98%）+ RegT 2 个借款月融资利差 0.000045。闭式 PB−RegT = rf·0.5·S + spread_m·B_RT 残差 1.2e-16。反事实：RegT+开关开 → 夏普 1.366203 ≈ PB；PB+开关关 → 1.309305。即开关开启时保证金率本身近中性（B≈0），开关关闭时通过不计息保证金池 m_S·S 的规模起作用 | PASS |
| 7 | ESTIMATE 逐项标注 | short_mix / unborrowable_frac / unborrowable_penalty_bp / futures_basis_roll_bp / financing_spread_bp / margin_futures 两版 config 均已 ESTIMATE 标注。**发现：borrow_tiers_bp（借券阶梯 50/150/350bp）为估计值但未列入 estimate_flags**（另 PB m_L/m_S=0.15 为券商假设亦未标）。建议补标；不影响数值 | PASS（附 minor 发现） |
| 8 | 对账硬校验 | 落盘 recon：identity=0.0、cash/equity=1.11e-16 < 1e-10；独立重算 identity 2.36e-16/2.10e-16、cash 1.67e-16/2.22e-16、equity 2.22e-16，逐行 resid 列与重算一致；config 内 reconciliation_checks 与 recon CSV 一致（1 ULP 内）；n_months=131、tolerance=1e-10 | PASS |

## 关键指标（独立重算 = 落盘，差 ≤9.5e-15）

| 指标 | PB 总资本 | RegT 总资本 | 纯多空 (p01) |
|------|-----------|-------------|--------------|
| sharpe_rf_excess_STANDARD | 1.366248 | 1.175417 | 0.987136 |
| port_cagr | 6.2444% | 5.6545% | 5.1408% |
| rf_cagr | 2.0327% | 2.0327% | 2.0327% |
| arith_excess_annual | 4.1024% | 3.5423% | 3.0522% |
| vol_annual | 3.0461% | 3.0222% | 3.0050% |
| mdd | −3.5673% | −3.6014% | −3.8674% |
| cvar95 | −1.3619% | −1.4041% | −1.4391% |
| cvar99 | −1.8089% | −1.8712% | −2.1259% |
| worst_month | −1.9513% | −2.0600% | −2.3031% |

成本分项（两版相同，年均）：借券费 0.9597% + 不可借 0.0230% + 基差展期 0.0060% ≈ 0.99%；融资费 PB≈0、RegT≈0.0001%（仅 2 个借款月）。

## 核心结论判定：成立（附口径说明）

总资本账本将 rf 超额标准夏普从 0.987（纯多空）提升至 1.175（RegT 保守）/ 1.366（PB），独立复算确认。

经济学解释（务必随结果引用）：
- 提升是**资金/口径效应，非新增选股 alpha**。dollar-neutral（N≈0）下净 rf 基数≈E，权益恰赚一次 rf；扣除借券/基差成本后，PB 年均超额增厚 1.0502%、RegT 0.4901%，波动几乎不变（3.005%→3.046%/3.022%），夏普提升≈增厚/波动，量级自洽。
- PB 版依赖 short_margin_earns_rf=True（config 标 ASSUMPTION、需审查者裁决）及多项 ESTIMATE 参数；**RegT 1.175 是保守下限**，两版差 0.19 夏普几乎全部来自该开关（第 6 项）。
- 借券费 ~96bp/年 是主导成本，完全由估计参数（阶梯×short_mix×不可借比例）驱动，且阶梯未标 ESTIMATE（第 7 项发现）——实测前这是最大不确定性来源。
- 131 个月中 63 个月 rf=0（2015–2020 ZIRP，源数据核实为真），增厚集中在 2020 后高利率段；全窗夏普提升对利率环境有依赖，外推到低利率环境会收窄。

## 备注（验收过程严谨性）

初版检查脚本 9 处 FAIL 经诊断均为**检查表达式自身问题**，非产物缺陷：PeriodIndex 相减返回 MonthEnd 偏移（改用 fp+1==rp）、任务锚点为 3/4 位小数舍入（按锚点精度比较）、recon CSV 与 JSON 1 ULP 浮点解析差（改容差比较）、闭式归因漏 RegT 2 个借款月的融资利差项（补 spread_m·B_RT 后残差 1.2e-16）。修正后 41/41 全绿。产物数值未发现问题。