# A1 独立代码审查报告（路1：时点 / PIT / 成交 / 账本）

审查者：独立子智能体（路1，未参与编写）
日期：2026-12-01　HEAD：7563246　对象：`a1_target_vol.py` + `test_a1.py` + `code_audit_a1.md`
方法：逐行只读核 + 独立合成探针（35 项）+ 复跑 test_a1 / dry-run + git 核验。**未跑全量，未改任何生产文件。**
参照：`holdings_ledger.py`(combined_net:206 / scaled_core:177)、`p03_capital_ledger.py`(ledger_month:151 / exposure_from_books:242 / build_ledger:287 / CapitalConfig:101)、`fiveleg_variant_utils.py`(daily_returns_from_targets:102)、`momentum_targetvol.py`(realized_vol:110)、`exp_combo_methods.py`(rolling_alloc:303 / build_leg_variants:126)、`p01_baseline.py`(stats_block:165 / rf_monthly:79)。

## 总体裁决：**通过（PASS）— 无 P0 / 无 P1**

8 项审查重点全部核实正确；35 项独立对抗探针全 PASS（exit 0）；test_a1 **48/48 OK**（exit 0）；dry-run **ALL PASS**（exit 0，产物落临时目录复核，形状 grid 3×52 / monthly 9×37 / stress 15×14 / surface 10×5 与审查包一致）；`git diff --stat` 空、`git diff --check` exit 0、results 目录外无未跟踪文件 → **生产文件零改动**属实。
记录 **8 项 P2**（不阻止回测）。全量运行须在审查者裁决 §11 假设（保证金制度 / 嵌套杠杆 / 无地板 / 代理近似）后按预注册 §6 放行。

---

## 逐项判定（file:line + 等级 + 证据）

### 1. 波动估计 PIT — **正确（无 P0/P1）**
- `realized_vol_daily` 严格 `hist = s.loc[:t]`（a1_target_vol.py:214），与生产 `momentum_targetvol.realized_vol` 的 `daily.loc[:t]`（momentum_targetvol.py:114）同约定。window/ewma/max_short_long 均基于 hist；stress_max=`out.expanding().max()`（:228）、shrink=`expanding().mean()`（:230）只在决策序列上 expanding，每个 base[s] 用 ≤s 日收益 → 整体 ≤t，PIT。
- **代理序列自身 PIT**：`daily_returns_from_targets`（fiveleg_variant_utils.py:133-147）当日收益用**前一执行日收盘**建立的持仓 × 当日收益，先 append 再更新持仓；执行日 e=formation+1（:121），首个 earning=f+2。探针：扰动未来面板收益（>2015-03-31 ×−4）→ 过去代理收益逐位不变、未来改变；首代理日=2015-02-03（f+2 交易日）。
- **未来函数变异必抓**：探针植入未来窗 `[t+1,t+126]` → 与 PIT maxdiff=6.6e-3>1e-6（test_a1.py:116 同结论）。5 估计器未来扰动（×−3.5，独立决策集）过去 sigma+杠杆逐位不变。
- **sigma 无反馈正确**：sigma 基于 overlay k=1 基准代理；`signature()`（:176-179）排除 target/cap/band → 探针 P9 证实不同 target/cap/band 同 sigma。**注意**：基准代理**已含 core 内部 target-vol 杠杆（≤1.5）**（books 来自 scaled_core），"无杠杆基准(k=1)" 仅指 overlay k=1（见 P2-8 措辞）。no-feedback 是标准 target-vol 做法：levered vol≈k×sigma_hat=target，正确。
- 独立 numpy 切片核对 window 60/126/252、stress_max=cumulative max、shrink=0.5base+0.5expanding mean 全 atol 1e-12 一致。

### 2. 杠杆施加 — **正确（无 P0/P1）**
- `Wk = W.loc[formations].mul(k, axis=0)`（:448）→ `det_k = combined_net(books, Wk, cost=COST, details=True)`（:449）。**过生产账本**，杠杆变动订单收 10bp：combined_net `orders=start.subtract(previous)`（holdings_ledger.py:238）、`charge=cost*volume`（:241）。探针 P6：后续月 `cost_k ≠ k×cost_base`（cost_gap=2.8e-5），`ls_net' ≠ k×ls_net`（gap=8.4e-5）→ **解析 k×ls_net 会漏订单费，本实现正确**；首月无 prior 库存 → 精确 k 倍（atol 1e-12）。carry/(1+net) 归一分母随缩放（holdings_ledger.py:248）→ 后续月非精确 k 倍，作信息项 `ls_gap_vs_k_base_mean_abs`（:513）如实报告。
- **期初名义硬校验**：run_cell:452-455 对 L/S/F `assert_allclose(exp_k, k×exp_base, rtol=atol=1e-12)`。exposure_from_books 按 (clock,name) 净额化（p03:265-267）后分列多/空/期货（:270-277），对 k>0 严格线性。探针 P7：只缩多头变异 → 该 gate 必 raise（判别力证实）。k 恒>0（warmup 1.0；desired=min(target/sigma,cap)>0；validate 保证 target/cap>0）。

### 3. 成交时点 — **正确（无 P0/P1）**
- 时间线：形成日 t 收盘估波动（≤t）→ t 收盘决策 k_t → W'_t=k_t×W_t → books 次日收盘（close 腿）/次日开盘（small）成交 → t+2 earning → 实现月 t+1 结算。与审查包 §5 表一致，与生产 target_book 延迟成交（holdings_ledger.py:104 `iloc[i+1]`）一致。**无同日成交**。
- rolling_alloc 权重 PIT：`hist=legs.iloc[:k]`（exp_combo_methods.py:315，严格 <k）；core 内部 leverage 用 realized_vol≤t（:241-242）。代理 targets 用 W（PIT）+ books formation targets（PIT）。
- **small next_open→next_close 代理近似如实标注**：_estimate_flags `daily_proxy_clock`（:708）、审查包 §4/§10/§11.1a；`proxy_monthly_check`（:306-317）报 corr/vol_ratio 信息项，run_full:930-931 corr<0.90 打 WARN（非硬闸门）。**仅影响 sigma，收益权威=combined_net**。另见 P2-3（跨 clock 净额化近似）。

### 4. 资本账本接入 — **正确（无 P0/P1）**
- `monthly, recon = p03.build_ledger(exp_k, rf_m, cap_cfg)`（:457）。rf 实现月匹配：build_ledger `real=idx.to_period("M")+1`、`rf=rf_m.reindex(real)`（p03:298-299），缺 rf 直接 raise。探针 P5：formation 2015-01/02/03 → realized 2015-02/03/04、rf=.002/.003/.004 逐位一致。
- **rf 入账一次**：pb_capital_config 三利息开关全开（:186-188）；净 rf 基数=C+S+m_S·S+m_F·F−B=E−N（p03 dry-run 验证 dollar-neutral=1）。本层不对 ls_net 重复扣 rf/股息/10bp。
- **融资随杠杆↑**：B=max(0,L+m_S·S+m_F·F−1)（p03:176-177）=max(0,k×margin_actual_base−1)。探针 P5：B(k=1/1.5/1.8/2/2.5)=[0,0,0.1115,0.235,0.54375] 单调非减；financing_cost=(rf+spread_m)×B（p03:196-197）。
- **借券费随空头↑**：borrow_fee=Σ monthly_bp(tier)×S(1−u)×mix（p03:198-200）严格线性 k（探针 P5）。**保证金占用**：margin_required=m_L·L+m_S·S+m_F·F、margin_actual=(L−B)+m_S·S+m_F·F（p03:186-187）随 k 缩放；逐月硬对账 resid_identity/cash/equity<1e-10（p03:333-335，探针 P5 recon PASS）。
- 独立手算 k=1.8（测试未覆盖值）全 9 分项 vs build_ledger atol 1e-12 一致。盈亏平衡封闭形式独立复核（探针 P10：be=7377.5785bp==手算；该利差下重建账本 mean excess=0 atol 1e-12；geo<arith）。

### 5. 嵌套杠杆 — **裁决点（P2-4，非正确性缺陷）**
- core 腿已含自身 target-vol（cap=1.5，exp_combo_methods.py:139/242）+ 期货对冲（scaled_core:194-198）。overlay k 缩放 core 权重 → **core 有效杠杆=k×core_lev，k2.5×1.5=3.75**。本实现帽作用于**组合权重**，继承生产 core 内部杠杆，**未约束 core 有效杠杆**（审查包 §11.5 如实披露）。
- **账本无误**：探针 P6 含 index_future 对冲的 book，k 缩放后 F_base 0.1→F_k 0.25（严格线性）、净敞口按 k 缩放、beta 对冲保持比例；p03 账本对缩放后真实 L/S/F 计保证金/融资/借券。PIT 保持（core lev 与 overlay k 均用 ≤t 波动）。
- **裁决建议见下节**。

### 6. 缓冲区 — **正确（无 P0/P1）**
- `|desired−k_prev| ≤ band×k_prev` 相对语义（:251，含等号 hold）；k_prev 初值=warmup 1.0（:243），warmup 期 k_prev 保持 1.0，首个有效月参与缓冲。探针 P4：k_prev=2.0、band .10、d=1.8（|diff|=0.20 恰等阈值）→ hold 2.0；d=1.79999（diff 0.20001>0.2）→ adjust。手算序列 [1.5,1.5,0.9375,0.9375]、相对语义 [2.0,2.0,1.7] 独立复核一致。
- k<1 去杠杆允许、无下限（ASSUMPTION，:718 / §11.2，见 P2-5）。band 0 恒调 / band .2 持有 13.8% 变化（test_a1.py:151/159）核实。

### 7. 2008 压力不在样本 — **正确（无 P0/P1）**
- books 自 2010、组合自 2015-01 → 2008-09_2009-06 窗 n_months=0、status=`OUT_OF_SAMPLE_books_start_2010`（:387-388），全指标 NaN。探针 P8 + test_a1.py:395 证实**不伪造**。补充窗 2015-08/2018-10 标 supplementary（:130-131）。2020 窗逐月选择+杠杆均值+融资和（test_a1.py:407）核实。

### 8. 测试质量 — **合格（无 P0/P1）**
- 48 例全 PASS（exit 0），无空真：每例含实断言；变异测试（未来窗 :116、只缩多头 :211）断言差异>阈值，具判别力（探针 P2/P7 独立证实）。手算 sigma/杠杆/缓冲/融资/盈亏平衡/夏普 ddof=1/CAGR/MDD 均独立复核（探针 P3/P4/P5/P10 + test_a1.py:339/357）。rf 实现月、BASE==p03 账本、错误 expected_n raise、稀疏网格 34 cell 定义核实。

---

## 嵌套杠杆裁决建议（审查包 §11.5 / 任务书 §11.3 裁决点）

**判定：非正确性缺陷，属已披露的研究设计选择。建议 ACCEPT（探索网格），附报告要求。**

理由：
1. 帽作用于组合 overlay 权重、继承生产 core 内部 lev≤1.5，账本对缩放后真实 L/S/F（含按比例缩放的对冲）计保证金/融资/借券，PIT 与对账均正确（探针 P6/P5）。core 有效杠杆达 3.75 是**经济暴露问题**而非记账错误。
2. 主口径 PB 15/15 下净额账本 L≈S，帽 2.5 可行；RegT 50/50 仅诊断、逐月 need>cap 计数如实报告（regT_violation_months:368-373，探针/测试 k2.5→3 月超限）。融资盈亏平衡已报 → 成本可行性透明。

放行条件（建议主 Agent 要求全量产物补充，不阻止运行）：
- 全量 a1_monthly/a1_grid 增报 **core 有效杠杆分布（k×core_lev）与组合总 gross 暴露**，使嵌套暴露可见；
- 若审查者要求硬总杠杆约束，**另预注册敏感性 cell**（如 cap core 有效杠杆 k×core_lev≤2.5），不改主规格；
- 保证金制度（PB 主 / RegT 诊断）须审查者明确裁决（§11.3a）。

---

## P2 清单（记录后可跑，不阻止）

| # | 位置 | 问题 | 建议 |
|---|---|---|---|
| P2-1 | a1_target_vol.py:135-136 | PB_ANCHOR `source:"p03_pb/p03_stats.csv (commit 7563246)"` 归属不准：`git ls-files results/fiveleg_improvement_20261201`=0，该目录**整体未跟踪**，锚点文件不在 7563246 提交内（值本身正确，与 p03_pb/p03_stats.csv 逐位一致：sharpe 1.3662483821428273 / cagr 0.06244440393676953）。 | 改注"working tree @ HEAD 7563246"或先提交锚点产物；软复现校验已含（run_full:950-956）。 |
| P2-2 | trial_registry.csv | A1-1 **重复两行**（描述略异）。 | 去重，保留单条登记。 |
| P2-3 | combined_start_targets:284-285 vs exposure_from_books:265-267 | 代理**跨 clock 净额化**（同名 close 多/open 空相消）vs 生产**按 (clock,name) 分 session gross**。探针：proxy x=0.1 而生产 L=0.3/S=0.2。仅影响 sigma 代表性，已披露+corr 信息项守卫。 | 全量核 proxy_monthly_check corr/vol_ratio；corr<0.90 WARN 时人工核查（已编码）。"≤1日" 措辞覆盖时点错位，净额化-vs-gross 是另一近似，亦已披露。 |
| P2-4 | §11.5 / scaled_core:194 | 嵌套杠杆 core 有效 lev 达 k×1.5=3.75 未约束（见上节裁决）。 | ACCEPT+增报暴露分布；硬约束另预注册敏感性。 |
| P2-5 | :718 / §11.2 | 杠杆无下限（k<1 可很低）。ASSUMPTION 已披露。 | 审查者裁决是否加地板（如 0.5）；可作敏感性。 |
| P2-6 | pb_capital_config:182 / §11.3a | 保证金 PB 15/15 主口径 vs RegT 50/50 诊断。 | 审查者裁决制度；RegT 超限月已如实报。 |
| P2-7 | run_full:935 / p03 ESTIMATE | 融资利差 50bp、借券档/mix/不可借/基差/期货保证金继承 p03 ESTIMATE，需实测。 | 盈亏平衡已报；实测前结果定位=账本机制验证（审查包已声明）。 |
| P2-8 | _estimate_flags `sigma_source`:709 | "无杠杆基准(k=1)" 措辞：core 内部 lev≤1.5 **已嵌入**代理 sigma，k=1 仅指 overlay。 | 措辞精确化为"overlay k=1 基准（含 core 内部 target-vol）"，避免误读为完全无杠杆。 |

---

## 最低闸门核对（预注册 §6）

编译/导入/dry-run PASS；手算玩具持仓 PASS；索引对齐（formations/realized month/rf）PASS；未来扰动不变过去目标 PASS（5 估计器+代理）；故意植入未来窗/只缩多头变异必抓 PASS；label_realized≤decision（形成 t→实现 t+1）PASS；收盘后信号下一可交易时点成交 PASS；rf 实现月匹配 PASS；现金/融资/借券/保证金逐项对账 resid<1e-10 PASS；`git diff --check` exit 0 + 生产文件零改动 PASS；末完整期不年化成整月（expected_n=131 硬闸门 :462-463）PASS。

## 结论

**路1（时点/PIT/成交/账本）审查通过：无 P0、无 P1。** 波动估计严格 ≤t PIT、代理序列自身 PIT、未来函数变异具判别力；杠杆过生产 combined_net 正确收杠杆变动订单费（非解析 k×ls）、期初名义线性硬校验具判别力；成交时点次日、无同日成交；资本账本 rf 入账一次、融资/借券/保证金随杠杆正确缩放、rf 实现月严格匹配、逐月硬对账；缓冲相对语义/warmup/去杠杆正确；2008 OUT_OF_SAMPLE 不伪造；48 测试合格无空真。嵌套杠杆为已披露设计选择（非记账错误），建议 ACCEPT 并增报暴露分布。8 项 P2 记录在案，不阻止回测。全量运行须审查者裁决 §11 假设后按预注册 §6 放行。

探针脚本（只读复核，临时目录，未入仓库）：`C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\probe_a1_timing.py`、`probe_proxy_pit.py`；dry-run 复核产物：`...\alphalab_audit_verify\a1_timing\`。