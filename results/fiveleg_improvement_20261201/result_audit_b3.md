# B3 崩溃控制实验落盘结果独立验收报告（result_audit_b3.md）

- 验收者：独立结果验收（未参与 B3 编写/运行；本轮子智能体下派工具不可用，改为主对话自审 + 独立复算脚本，未假装下派）
- 日期：2026-12-02　对象 HEAD：`756324697ee952147c528784730c44dd74be1318`（与 b3_config.json commit 一致，git rev-parse 实测）
- 对象：`results/fiveleg_improvement_20261201/` 之 b3_variants.csv / b3_fiveleg.csv / b3_core_monthly.csv / b3_crash_windows.csv / b3_config.json；代码只读核实 b3_crash_control.py、p03_capital_ledger.py、p01_baseline.py、holdings_ledger.py、portfolio_multifactor.hedge_series、exp_combo_methods._target_sleeve/_delayed_market、fiveleg_variant_utils.daily_returns_from_targets
- 方法：**只读**独立复算。指标公式独立实现（不调用 p01.stats_block），从逐月 CSV 重算后对照主表；rf 从 Data/ff_factors_daily.parquet 日度独立复利到实现月；mktrf 信号用 FF 日历独立 trailing(≤t) 重算；whole-core 恒等用独立随机合成探针；显著性用配对 t + 区块 bootstrap（块长12月、2000次、种子20261202）。复算脚本与输出仅写临时目录 `C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\`（b3_result_verify.py / b3_followup.py / b3_result_verify_out.txt / b3_followup_out.txt），**未改任何项目代码/结果文件**。另独立复跑 test_b3.py（75 tests OK，exit 0）与 dry-run（--outdir 指向临时目录，ALL PASS，exit 0，未触碰正式产物）。

## 总裁决：**通过（PASS）**

全部关键指标独立复算与主表一致（最大差异 ~8e-15，浮点求和顺序级）；base 复现闸门逐月 diff=0.0；口径分离零违规；未来函数专项未发现前视；显著性评判与主结论成立；诚实性核对通过。附 4 项 P2 级整改建议（诊断平均窗混用、试验登记缺卡、regT 逐月未落盘、日志措辞 nuance），均不影响任何收益指标与结论，不阻断验收。

**vol_whole 采纳裁决：不采纳入五腿旗舰（非强采纳候选）**——五腿资本化 PB ΔSharpe +0.0018 远小于抽样误差（配对 t=1.249，p=0.214，bootstrap 95%CI [−0.0142, +0.0257] 含 0），且五腿 MDD 与 2020 窗尾部微恶化；core standalone 崩溃缓解真实但仅在 core 独立产品线有意义。与 RESEARCH_LOG 裁决一致，本验收予以确认。

## 一、独立复算 vs 主表对照表（关键指标）

| 指标 | 主表/锚点值 | 独立复算值 | 差异 |
|---|---|---|---|
| base 五腿资本化PB标准夏普（主表=P04 full=p03_pb锚点） | 1.3662483821428273 | 1.3662483821428353 | 8.0e-15 |
| base 五腿纯P&L诊断夏普（=p01 deprecated） | 1.6865889158155825 | 1.686588915815581 | ~1.5e-15 |
| base 过渡口径(纯P&L−rf)夏普 vs p01 STANDARD | 0.9871360629250523 | 0.987136062925062 | 9.5e-15（config自报闸门 −1.11e-16） |
| base iv_roll 逐月 port_net vs p01 baseline_monthly（131月） | — | — | **0.0（逐位）** |
| base capital_PB 逐月 total_net vs p03_pb ledger（131月） | — | — | **0.0（逐位）** |
| base regT 夏普 vs p03_regt 锚点 | 1.1754174963193103 | 主表同值 | 0.0 |
| vol_whole 五腿PB夏普 | 1.368048320350773 | 1.3680483204 | ≤7.1e-15（全指标max） |
| vol_whole 五腿PB CAGR | 0.06293523829912884 | 0.0629352383 | 同上 |
| vol_whole 五腿PB MDD | −0.03759052231301152 | −0.0375905223 | 同上 |
| vol_whole 五腿PB worst_month | −0.01941358043152068 | −0.0194135804 | 同上 |
| vol_whole ΔSharpe(PB) | +0.0017999382079456616 | +0.0017999382 | −8.3e-16 |
| trend_short / crowd_short / combo ΔSharpe(PB) | −0.0185768 / −0.0209808 / −0.0126139 | 同值 | ≤2.1e-15 |
| base core_full 纯P&L夏普 / MDD / CAGR | 1.0458081157 / −0.2514488326 / 0.1262571773 | 同值 | ≤4.4e-16 |
| vol_whole core_full 纯P&L夏普 / MDD / CAGR | 1.1073110794 / −0.2137019339 / 0.1361734923 | 同值 | ≤2.2e-16 |
| worst09（core，实现月2009-03..12，n=10） base→vol_whole | −0.0830893691 → −0.0499466358 | 同值，worst均@2009-04 | ≤9.2e-17 |
| worst20（core，实现月2020-04..12，n=9） base→vol_whole | −0.0568450412 → −0.0331577713 | 同值，worst均@2020-04 | ≤2.2e-17 |
| 五腿PB 2020窗 worst base→vol_whole | −0.0166653436 → −0.0177572264（微恶化） | 同值 | 0.0 |
| 全变体×全level 指标复算最大差异（D/E节，11指标×30行） | — | — | **≤8e-15** |
| 全部 delta 列内部一致性 | — | — | ≤4.5e-16 |
| variants core_full 崩溃列 vs b3_crash_windows.csv | — | — | 0.0 |
| rf（fiveleg+core 全部行）vs FF日度独立复利实现月rf | — | — | 9.9e-17 |
| 缩放因子 s（从落盘信号列重算 clip(1−0.25·dev,0.5,1.5)，NaN→1） | — | — | ≤5.6e-16 |
| mktrf 信号 vol63/trend21/vol_spike trailing(≤t) 独立重算 | — | — | ≤2.2e-16，263/263月命中 |
| core 年化波动比 vs base（risk_comparability） | 1.0114409670(vol_whole) 等 | 同值 | ≤2.2e-16 |
| FF parquet sha256_16 | 88f99bb0be283670 | 88f99bb0be283670 | 一致 |

## 二、逐项结论

### 1. 口径分离核验 — PASS
- 主表 30 行（5变体×6level）零违规：core_full/core_mainwin/fiveleg_iv_roll/fiveleg_freeze_base_W 均 caliber=pure_pnl_DIAGNOSTIC，只有 sharpe_pure_pnl_DIAGNOSTIC（√12·mean/std，ddof=1，**不减rf**，代码 b3:443 取 stats_block 的 sharpe_mean_std_DEPRECATED 改名），sharpe_rf_excess_STANDARD/rf_cagr/cagr_diff/geo_excess_cagr 全空。
- 正式 rf 超额仅 fiveleg_cap_PB/regT 行（caliber=total_capital）：p03 total_net−实现月rf，sharpe_rf_excess_STANDARD=√12·mean(e)/std(e,ddof=1)（p01:121-126/180）。
- b3_fiveleg.csv：iv_roll 655行 excess 全空；capital_PB 655行 excess 全非空且 excess==port_net−rf（maxdiff 1.0e-16）。b3_core_monthly.csv 全部 pure_pnl_DIAGNOSTIC。
- base 过渡口径对账显式标 TRANSITIONAL（b3:1371），是纯P&L−rf 同口径诊断对账，非正式指标，不违 P1-1。
- 从 b3_fiveleg.csv 逐月独立重算 base 五腿资本化PB标准夏普 = **1.3662483821428353**，核对主表 1.3662483821428273（diff 8e-15）；实现月窗 2015-02..2025-12 恰 131 月，realized==formation+1 全部成立。

### 2. base 复现闸门 — PASS
- base iv_roll 逐月 port_net/rf vs p01 baseline_monthly.csv：**diff 0.0**（131月逐位）；base capital_PB 逐月 total_net vs p03_pb/p03_ledger_monthly.csv：**diff 0.0**。等价于间接复核了 base core 重构恒等闸门（config 声称 base_core_identity_max_diff=0.0、realized_vol_crosscheck=0.0）。
- base 资本化PB = P04 full 锚点 1.3662483821428273（leave_one_out.csv NONE(full) 行、p03_pb/p03_stats.csv 同值）：复算 diff 8e-15 ≪ 1e-6 闸门。base PB 其余 9 指标 vs p03_pb 全部 ≤4.1e-16；base regT vs p03_regt 锚点 diff 0.0。
- 过渡口径诊断对账：本验收独立复算 diff 9.5e-15，config 自报 −1.11e-16，均 ~1e-16..1e-14 级 ≪ 1e-8 软校验阈。
- p03_reconciliation 10 组（5变体×PB/regT）残差全部 <1e-10（identity=0，cash/equity ≤2.2e-16）；base_PB 与 p03_pb 落盘 reconciliation 一致（末位 2e-32 差，浮点级）；cap 行 n_margin_violations 全 0。资本配置与 p03_config_pb.json/p03_config_regt.json 逐键一致（PB 15/15 raise、regT 50/50 warn）。

### 3. vol_whole 结论复算 — PASS（宣称属实）
- 五腿资本化PB：Sharpe 1.3680483204（主表 1.3680）、CAGR 0.0629352383（0.0629）、MDD −0.0375905223（−0.0376）、worst_month −0.0194135804，全部复算吻合。**ΔSharpe=+0.0017999382，“五腿边际+0.0018可忽略”属实**（见第6项显著性）。
- core standalone 改善真实（从 b3_core_monthly.csv 263月独立重算）：纯P&L夏普 1.0458081157→1.1073110794（+0.0615）、CAGR 0.1262571773→0.1361734923（反升+0.99pp）、MDD −0.2514488326→−0.2137019339（改善3.8pp，峰2008-06/谷2010-01同路径）、worst09 −0.0831→−0.0499、worst20 −0.0568→−0.0332。
- 机制核实：评估窗内 s_whole 在 2009 反弹窗 0.598→0.970、2020 反弹窗 0.5/0.5/0.5/0.745→0.915（急跌后 trailing 市场波升高→降暴露→缓解空腿反弹损失），与 Daniel-Moskowitz 机制一致；2008-10/11 实现月 s=0.71/0.50。
- **重要 nuance（主表如实反映）**：core 全窗最差月是 **2019-09**（实现月，formation 2019-08-30，低波动动量旋转崩溃，s_whole≈0.9991），vol_whole 几乎无改善（−0.106817→−0.106649，Δ+0.00017）——市场波缩放保护的是高波反弹窗，不保护低波旋转崩溃。五腿层面 MDD 微恶化（−0.0357→−0.0376）、2020窗 worst 微恶化（−0.0167→−0.0178）、全窗 worst_month 微改善（Δ+9.9e-5），方向混合、幅度皆可忽略。

### 4. 崩溃窗核验 — PASS
- worst09/worst20 均落在反弹窗实现月内：base/vol_whole worst09 @2009-04（窗2009-03..12，n=10）、worst20 @2020-04（窗2020-04..12，n=9）；in_rebound 标记与实现月窗逐月一致；trend_short/combo 的 worst20 @2020-08 亦在窗内。
- vol_whole 崩溃改善如宣称：worst09 +3.31pp、worst20 +2.37pp（CVaR95/99 在 10/9 月窗尾部≈1月，与 worst 同值，config 已如实标注统计噪声大并报 n）。
- 五腿资本化行 2009 窗 n=0/NaN（主窗2015起不覆盖），如实标注未冒充；2020窗 n=9 复算 diff 0.0。
- variants core_full 崩溃列与 b3_crash_windows.csv 完全一致（diff 0）。

### 5. 未来函数专项 — PASS（未发现前视）
- **市场状态信号 PIT**：market_signals 每形成日 `mk.loc[:t].tail(21/63)`（b3:200-205）；本验收用 FF mktrf 独立 trailing 重算 vol63/trend21/vol_spike，与落盘信号列 263/263 月逐位吻合（≤2.2e-16）——落盘信号确为仅≤t 信息。short_leg_beta 空腿名取形成日 base_targets 负权（composite≤t 已定）、`ret.loc[:t]`+`mk.loc[:t]`（b3:229-230），代码 PIT 成立；其数值无法仅从落盘数据独立重算（需 CRSP 日收益），依赖代码逐行核实 + 既有独立审查探针 E（未来扰动不变过去，code_audit_b3_review.md）。breadth 仅信息项不驱动变体。
- **缩放作用于形成日目标/账本，非未来收益**：scale_short_targets 只缩形成日 t 负权（b3:321-336）→ rebuild 经 _target_sleeve(next_close) 次一交易日收盘成交、首收益 t+2（holdings_ledger:104/120-141，dry-run 实测）；scale_book_whole 对形成月 t 的 Month 线性缩放（b3:339-354），s(t) 仅用≤t 信号。
- **scale_book_whole ≡ scaled_core(lev·s)**：代数上各字段线性（|l·s|=|l||s|，s∈[0.5,1.5]>0）；本验收独立随机探针（8月×随机lev/β/market/carry/时变s）：Month 逐字段 maxdiff 2.2e-16、下游 combined_net maxdiff 3.5e-18、s=1 no-op diff 0.0。恒等成立，无额外前视。
- **生产风险链 past-only**：hedge_series β=(cov/var).shift(1)（pm:103-110，β[t] 用≤t 已实现信息）；realized_vol_past `daily.loc[:t].tail(126)`（b3:361-371）；daily_returns_from_targets execution_lag=1 首收益 t+2；_delayed_market 的 market/carry 是持有期**实现**P&L（合法），carry 归下月。rf 按实现月(label+1)严格匹配（独立复算 9.9e-17），p03 净 rf 基数=E−N 入账一次（ledger_month 代数核实：rf·(C+S+m_S·S+m_F·F−B)=rf·(E−N)）。
- 落盘缩放因子从信号列重算（clip(1−0.25·dev,0.5,1.5)、NaN→1）逐月吻合 ≤5.6e-16；combo 的 s_short/s_whole 与 trend_short/vol_whole 逐位一致。

### 6. 统计显著性评判 — PASS（“不显著/非强采纳”判断正确）
- n=131；月夏普粗 SE=1/√131≈0.0874；年化夏普水平 SE≈0.314。vol_whole ΔSharpe +0.0018 ≪ 两者。
- 配对月超额检验（同路径变体，corr(e_v,e_b)=0.9992）：vol_whole t=+1.249，p=0.214；区块 bootstrap ΔSharpe 95%CI **[−0.0142, +0.0257] 含 0** → **不显著，应判非强采纳**，与日志裁决一致。
- 负向变体：trend_short Δ−0.0186（t=+0.448，CI[−0.059,+0.040]）、crowd_short Δ−0.0210（t=−1.736，p=0.085，CI[−0.044,+0.006]）、combo Δ−0.0126（t=+0.655，CI[−0.056,+0.049]）。**全窗点估计皆负、PB/regT 方向一致**（regT Δ：+0.0039/−0.0138/−0.0219/−0.0078），但均未达 5% 显著（crowd_short 边缘负）。严谨表述应为“全窗点估计一致为负、不显著”，而非“统计证实有害”。
- 子期：vol_whole 2015-2019 Δ+0.0201 / 2020-2025 Δ+0.0050（同号但微小）；trend_short/combo 在 2015-2019 子期与 core_mainwin 纯P&L口径 Δ为正（+0.043/+0.055、core_mainwin +0.054/+0.056，主表已如实披露），“全伤”仅指五腿资本化全窗点估计。

### 7. 诚实性 — PASS（附措辞 nuance）
- RESEARCH_LOG B3 节 18 项数字声称全部与独立复算吻合（core 夏普/MDD/CAGR、worst09/20、五腿PB 1.3662→1.3680、五腿MDD微升、三负变体Δ、trend_short worst09 −0.146、base对账−1.11e-16）。
- 无隐藏负向变体：30 行齐全，trend_short/crowd_short/combo 负Δ全部落盘并写入日志；core standalone 改善**未**冒充五腿采纳依据（日志明示“五腿资本边际不显著…非强采纳候选”）；caliber 标签零混名；五腿 MDD 微升已披露。
- Nuance（数据已落盘、非隐藏，建议日志补一句）：①五腿PB 2020窗 worst 微恶化（−0.0167→−0.0178）日志未提；②core 全窗最差月 2019-09 几乎不改善（Δ+0.00017），“崩溃控制”不应被读作全尾部改善；③“全伤”是五腿资本化全窗口径，core_mainwin 的 trend_short/combo 正Δ主表可见。

## 三、发现的问题（均 P2 级，不阻断结论）

- **P2-1 诊断平均窗混用（config/主表 risk 列）**：risk_diagnostics.mean_scale_short/whole 与 signal_summary 按**全信号日历 312 月（2000-01..2025-11，本地 FF/CRSP 起点2000-01）**平均，而 mean_sigma_hat/mean_leverage_*/mean_beta 与 vol_ratio 按 **263 月 core 评估窗（2004-01..2025-11）**平均。实证：vol_whole 评估窗 mean s_whole=0.9974828772（90月<1、173月>1、min 0.5、max 1.157），config 报 0.9846537006（=2000-01起312月均值，本验收从 FF 独立重算逐位吻合）；trend_short 落盘 0.9593 vs config 0.9518；signal_summary vol63 n_nan=2/short_beta max=2.4327 亦属 2000-2003 窗外月份。**不影响任何收益指标/闸门**（逐月 scale 与全部指标复算精确一致），但解读易误导：评估窗内 vol_whole 平均≈中性而非降暴露1.5%，且有效杠杆均值略升（0.8496 vs 0.8345）、实现波动比 1.0114——它是波动择时（低波温和加杠杆/高波减仓），非纯降风险。建议统一到评估窗或显式标注平均窗。
- **P2-2 试验登记缺卡**：trial_registry.csv（14条）无 B3 卡片（无崩溃/反弹/多空分开条目）；预注册§4已列该实验家族、§7“所有失败/中性/反向登记”、§10要求 trial_registry.csv。负结果已入 RESEARCH_LOG 但登记缺卡，建议补登（家族=风险控制，决策=非强采纳/负结果登记）。
- **P2-3 regT/freeze_base_W 逐月未落盘（可验证性边界）**：b3_fiveleg.csv 仅 capital_PB 逐月（代码 b3:1319 “PB主口径逐月落盘”）。regT 变体指标无法从 B3 落盘独立复算——本验收以 base regT=p03_regt 锚点（diff 0）+ 变体 regT Δ内部一致（≤4.5e-16）背书；非 base 变体资本分项残差仅 config 声称（p03.build_ledger 内部硬闸门 raise + 全量 exit0 间接背书）。建议后续落盘 regT 逐月或注明边界。
- **P2-4 日志措辞 nuance**：见二.7①②③，建议补充五腿2020窗微恶化与2019-09最差月不改善两句，防过度概括。

## 四、限制与声明
- 2015-2025 为开发历史/伪OOS（预注册§7）；资本费率 ESTIMATE（借券/融资/基差/不可借）、PB 15/15 保证金与 short_margin_earns_rf=True 为假设；缩放函数/固定先验（VOL_REF 0.16等）未扫参，NEEDS_ADJUDICATION 如实标注。
- short_beta 数值与逐月资本分项（L/S/F/利息/借券）未从落盘独立重算（需 CRSP/重跑）；PIT 结论基于代码逐行核实+既有独立审查探针+本验收 mktrf 三信号 trailing 精确重算。
- CVaR99 在 10 月窗尾部≈1月，噪声大（config 已报 n）；本验收未重跑全量 CRSP（只读约束），base 路径恒等以 p01/p03_pb 落盘逐月对照（diff 0）替代验证。
- 本验收只读：未修改任何项目代码/结果；唯一写入的项目文件为本报告；复算脚本/输出/独立 dry-run 均在临时目录。

## 五、vol_whole 是否值得采纳（裁决）
**不采纳入五腿旗舰。** 五腿资本化PB ΔSharpe +0.0018（p=0.214，CI含0）、ΔCAGR +0.05pp，MDD/2020窗尾部微恶化——产品级无可证实边际价值，IPCA 等腿已分散 core 崩溃风险（与既有波动择时 CI 含 0 结论一致）。core standalone 崩溃缓解真实且机制清晰（高波反弹月降暴露），若未来存在 core 独立产品线可作为风险模块候选，但须先裁决固定先验/函数形式（未扫参），并明示其不保护低波旋转崩溃（2019-09 全窗最差月几乎不改善）。trend_short/crowd_short/combo 全窗点估计负、不采纳；crowd_short 边缘负（p=0.085）可登记为负结果留档。

## 附：复跑退出码（本验收实测）
| 命令 | 结果 |
|---|---|
| py -3.14 -B b3_result_verify.py（临时目录，独立复算） | exit 0，全部对照通过 |
| py -3.14 -B b3_followup.py（平均窗定位/指数一致修正） | exit 0 |
| py -3.14 -B test_b3.py | Ran 75 tests, OK（exit 0） |
| py -3.14 -B b3_crash_control.py --dry-run --outdir <临时> | ALL PASS（exit 0，未覆盖正式产物） |