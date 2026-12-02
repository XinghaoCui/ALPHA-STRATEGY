# 审计修复独立审查（2026-12-02）

审查对象：`results/fiveleg_improvement_20261201/audit_fix_20261202.md` 所述修复
对照报告：`results/五腿策略提升研究_代码审计报告_2026-12-02.md`（P1×3 / P2×7）
审查者：独立代码审查子智能体（未参与修复编写）
方法：逐行读代码 + 独立合成探针（手算封闭形式）+ 在内存变异测试（证伪）+ 轻量测试复核。
边界遵守：**只读仓库代码；未改任何仓库文件（本报告除外）；未跑任何全量回测**。
探针脚本写在 `C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\review_fix_probe{1,2,3,4}.py`（临时目录，非仓库）。
Python：`py -3.14 -B`。

---

## 一、总裁决

**修复正确，可重跑全量。未发现新引入的 P0/P1。**

| 审计项 | 修复判定 | 关键证据 |
|---|---|---|
| P1-1 收益口径统一（P02 选K/变体、P04 LOO/add-one/风格、B4/RP2 标签） | **正确修复** | 资本化接 P03 total_net−rf，rf 恰入账一次；K=4(资本化) vs K=6(机械rf) 实证；诊断行去 STANDARD |
| P1-2 RP2 全量入口 NaN 闸门 | **正确修复** | `crosscheck_replica` 索引+NaN位置+非空共同有限+有限max差；热身NaN通过、旧 max(skipna=False) 必阻断已证伪 |
| P1-3 P03 warn 缺口资金闭合 | **正确修复** | 缺口收完整 rf+spread（`violation_spread_cost` 分项）；手算 total_net=0.00074；invalidate 拒绝；旧只收rf高估恰 spread·gap |
| P2-1 跨面板一致性 | **正确修复** | `assert_cross_panel_consistent` 硬闸门，7 反例 |
| P2-2 P03 逐项 finite | **正确修复** | ledger_month/build_ledger isfinite + 残差有限 + total_net 非有限 RuntimeError |
| P2-3 tie-break | **正确修复** | base_names 复用生产两端 + best_first=asc[::-1]；60股并列反例逐位一致 |
| P2-4 univ 闸门 | **正确修复** | `validate_univ(==3000)` run_full 入口调用 |
| P2-5 settled_only（P02 风格） | **正确修复** | 风格归因改 `settled_only(leg_nat net, realized_at)` |
| P2-6 行业映射 secinfoenddt | **未修（边界内，已披露）** | 生产文件 factor_fundamentals_ext.py，本轮禁改；留待生产侧裁决 |
| P2-7 入口级测试 | **正确修复** | 闸门函数化 + test_audit_fixes 14 项端到端，不加载 CRSP |

轻量测试：**353 项全过（实测 Ran 353 tests, OK, ~34s）**；test_audit_fixes **14 项全过**。
6 个在内存变异（重新植入被审计的 bug）**全部被对应反例测试抓获** → 新增反例非空真。

---

## 二、逐项审查（file:line + 判定）

### 1. P1-1 口径修复正确性 —— 正确（P1 已闭合）

**P02 K 选择真接 P03 资本化：**
- `p02_ipca_reconnect.py:229 capital_excess_sharpe()`：逐月目标提取 L/S（F=0）→ `p03.build_ledger(exp, rf_m, cfg)` → `sharpe_excess(led["total_net"], led["rf"])`（:248-249）。
  `sharpe_excess`（p01:121）按位置逐元素相减，**不再二次对齐 rf**；led["rf"] 已是实现月 rf（build_ledger:330 `real=idx.to_period("M")+1`）。→ rf 只减一次。
- `choose_k_rf_excess():275`，评分 `score = capital_excess_sharpe(net, vtargets, rf_m, cap_cfg)`（:319）；`cap_cfg` 默认 `load_capital_config()`（:121，读 `p03_config_pb.json`）。
- 资本化敞口来源 `validation_replica():186` 与生产 `validation_ols_ipca` 逐位硬核对（:311-318，索引/收益/换手 <1e-12，不一致即该 K 失败）。
- `fixed_nested_rf():347` 透传 cap_cfg；audit objective 改标 `total_capital_rf_excess_sharpe_realized_month(P03)`（:390）；k_mapping objective 同步（:1226）。

**K 选择目标改变合理（独立验证）：**
- 探针 D（PB 配置，dollar-neutral L=S=0.5）：净 rf 基数 = C+S+m_S·S−B = 0.425+0.5+0.075 = **1.0 = E−N**，rf 在 total_net 与 excess 中恰好抵消 → 资本化 excess = net − 借券费 − 不可借费；机械口径 = net − rf（时变）。两者必异。
- test_p02 选K桩（:143-188）：资本化最优 **K=4**，旧 mean/std 也 4，但**机械减rf目标选 K=6**（:187），`assertNotEqual(chosen, mech_chosen)`（:188）。
- 变异 M4：把 `capital_excess_sharpe` 换回 `rf_excess_sharpe`（机械rf）→ 选K桩测试 FAIL（chosen 变 6）。**反例非空真。**
- 经济语义三口径（探针4，p02 玩具，与修复说明数字逐位吻合）：纯P&L诊断 **1.9208** / 资本化标准 **1.6454** / 机械减rf错误 **−0.5858**，三者互异（>1e-9）。资本化==手算。
- 结论：目标从「纯P&L−rf」改为「资本化 total_net−rf」符合 AGENT.md:20-23，且确实改变选择目标（K=4≠6），合理。

**P04 LOO/add-one/风格 y 资本化：**
- `p04_attribution.py:182 evaluate_portfolio()` → `capital_ledger_frame():168`（exposure_from_books + build_ledger，PB）→ `stats_block(sub["total_net"], sub["rf"])`（:196），caliber="total_capital"（:199）。
- `leave_one_out():226` ΔSharpe = base−m 的 `sharpe_rf_excess_STANDARD`（:248，均来自资本化）；`add_one():271` 同（:294）。renorm/freeze 两版均接 P03。
- freeze 释放现金计息：`loo_weights(freeze)` 保留原 iv 值、被剔腿=0 → exposure_from_books 净额化后自由现金 C 增大 → `cash_interest=rf·C`。test_p04:479 / test_audit_fixes:318 断言 `led_f.cash_interest > led_r.cash_interest` 全月成立。探针/测试均过。
- 风格回归 y：PORT = `monthly.set_index("realized_month")["excess_total"]`（:1055-1057，资本化）；逐腿 = 单腿独立 $1 权益接同一 PB 配置资本化 excess_total（:1060-1071），caliber="total_capital_standalone"，config `caliber_policy.leg_style` 标 ASSUMPTION（:1098）。
- `worst_months():573` PORT 行按资本化 total_net 排序（:589）、caliber="total_capital"（:600）；腿/股贡献行 caliber="pure_pnl_contrib"（:613/637），docstring 明示不得与 PORT 加总。

**纯P&L行改诊断标签、不再标 STANDARD：**
- b4 `series_metrics():368` 只取 PURE_METRIC_KEYS（:151），`sharpe_pure_pnl_DIAGNOSTIC = sharpe_mean_std_DEPRECATED`（:383，√12·mean(net)/std，不减rf）；**不输出** sharpe_rf_excess_STANDARD / rf_cagr / cagr_diff / geo_excess_cagr。rp2 `series_metrics():374` 同。
- b4/rp2 `capital_metrics()`（:387/:393）正式指标仅 `fiveleg_cap_regT/PB` 行（METRIC_KEYS 含 STANDARD）。
- run_full：core_full/core_mainwin/fiveleg_iv_roll/fiveleg_freeze_base_W 行全部 caliber="pure_pnl_DIAGNOSTIC"（b4:1028-1031/1095-1096；rp2:1093-1095/1160）；逐月 CSV 诊断行**无机械 excess 列**（b4:1034-1041/1104-1109；rp2 同），capital 行 excess=excess_total（b4:1122-1128）。
- Δvs_base 按 level 同口径：`shkey = STANDARD if level.startswith("fiveleg_cap_") else DIAGNOSTIC`（b4:1145；rp2:1209）。
- p02 `summary_row():632`：total_capital 支（:645-664）含 STANDARD；pure_pnl 支（:665-679）只含 sharpe_pure_pnl_DIAGNOSTIC，无任何 rf 相对指标。腿级配对 CI 喂纯 net（:1155-1161）→ Δ纯P&L Sharpe；组合级喂 excess_total（:1167-1187）→ Δ标准rf超额。
- 全仓 STANDARD 标签核查：除 p03 `compare_calibers` 的 `pure_ls_p01` 对照列（见残留事项）外，所有 STANDARD 均出自资本化 total_net。b4/rp2 dry-run 内置 `assert "sharpe_rf_excess_STANDARD" not in metrics`（b4:780；rp2:845）+ 资本化手算 + 机械rf反例（b4:801；rp2:866-869）。
- 变异 M2：给诊断 series_metrics 注入 STANDARD 标签 → 标签分离测试 FAIL。**非空真。**

### 2. 经济语义反例（dollar-neutral 多减 rf 必抓）—— 有效（非空真）

- test_audit_fixes `TestEconomicSemantics:101`：
  - p03 dollar-neutral 手算（:104）：L=S=1、全利息开关，excess = ls − spread·B − 借券费，rf 恰入账一次；`assertGreater(|capital−mechanical|, 1e-6)`。
  - p02 资本化 K 评分 vs 机械 rf（:116）：cap==手算(net−fee)，且 |cap−mech|>1e-6。
  - b4/rp2 正式/诊断标签分离 + 资本化手算（:132）：hand_cap≠wrong（>1e-9）。
- test_p03 `TestRfOnce:85`（dollar-neutral 净rf基数=E）、`test_double_rf_mutation_detected:99`。
- test_p04 `test_dollar_neutral_rf_once_counterexample:452`：L=S=1（$2 gross），ls_net=0.01−10bp×2=0.008，PB 下 B=m_S=0.15、净rf基数=E−N=1 → excess=ls−spread·B−fee−unb（手算封闭形式，含 10bp 边界费），`assertGreater(|got−wrong|,1e-6)`。
- 探针 D3 独立核对 PB dollar-neutral 净 rf 基数 = 0.002×(E−N) = 0.002（rf 一次）；D4 regT（short_margin off）净基数 = E−N−m_S·S（保守，已披露）。
- 变异 M1/M2/M4 均被抓获 → 反例确实能抓「机械多减一次 rf」。**非空真，有效。**

### 3. P1-3 warn 路径资金缺口 —— 正确（P1 已闭合）

- `p03_capital_ledger.py:202-208`：violation = B>cap+1e-12；raise→ValueError（:204）；warn/invalidate→B 截断到 cap、持仓不减、C 可为负。
- 缺口完整融资利率（:222-226）：`gap=max(0,−C)`；rf 部分经 `cash_interest=rf·C`（负值，:214）入账一次；利差部分经**新增分项** `violation_spread_cost=spread_m·gap`（:226）。total_net 与硬对账 components 均含 −violation_spread_cost（:237/:242）。
- 反例 L=1.2/S=0.8/F=0.2、rf=0.003、spread=120bp（探针 A，独立手算）：
  need=0.62>cap=0.60 → B=0.60、C=−0.02、gap=0.02；
  缺口完整成本 = −cash_interest + violation_spread_cost = 0.00006+0.00002 = **0.00008 = (0.003+0.001)×0.02** ✓；
  total_net = 0+(−0.00006+0.0024+0.0012+0.00006)−(0.0024+0.00002+0.0004+0.00004) = **0.00074** ✓（与修复说明逐位吻合）。
- 旧「只收rf」高估恰 spread·gap=0.00002（探针 A7）；变异 M1（去掉 violation_spread_cost）→ TestWarnGapFinancing **4 项 FAIL**（手算/缺口分项/恒等式残差/build_ledger 标记）。**非空真。**
- invalidate 政策（:370-374）：build_ledger 发现任何违规月即 RuntimeError，判变体无效（探针 A8 / test_p03:439）。
- 非违规月新分项恒 0（探针 A9 / test_p03:415）；raise 路径语义不变（探针 A10）。
- `n_margin_violations` 上报（:361）；b4/rp2 cap_regT 行报 n_margin_violations（b4:1119）。
- 经济语义符合审计 P1-3 选项二「为全部缺口定义额外融资并收完整利率」。regT 配置 `margin_violation_policy="warn"`（p03_config_regt.json），B4/RP2 读取 → 违规月 total_net 下降，正确。

### 4. P1-2 RP2 NaN 闸门 —— 正确（P1 已闭合）

- `rp2_max_screen.py:403 crosscheck_replica()`（b4:397 同语义）：
  ① `replica.index.equals(prod.index)`（:410）② `(replica.isna()==prod.isna()).all()`（:412）③ `both=replica.notna(); both.any()`（:414-416，非空共同有限）④ `diff=(replica[both]−prod[both]).abs().max()`，`not isfinite(diff) or diff>=tol` → RuntimeError（:417-419）。
- run_full 入口调用：波动交叉校验 `crosscheck_replica(base_sigma, prod_sigma, 1e-12)`（rp2:1030；b4:965）；core 恒等 `crosscheck_replica(base_core_nat, prod_core_nat, RECON_TOL)`（rp2:1038；b4:973）。
- 旧危险模式 `max(skipna=False)` 已清除（全仓 grep 仅剩 quality_percentiles 的 Q 合成 mean(skipna=False)，属正确语义；及 docstring 引用）。
- 探针 C：热身 NaN 两侧同位置 → diff=0 通过（C1）；旧 max(skipna=False) 对含NaN差返回 NaN（C2，bug 真实）；NaN位置错位/全NaN/索引不等/超差/inf 必抓（C4-C7）。
- 变异 M3：把 rp2.crosscheck_replica 换回 max(skipna=False) → 热身NaN入口测试 ERROR。**非空真。**
- p02 `assert_cross_panel_consistent():143` 同型闸门（P2-1），run_full:1112 调用。

### 5. P2-3 tie-break —— 正确

- b4 `quality_variant_target():178`：`asc=score.rank(method="first",ascending=True).sort_values().index`；`best_first=asc[::-1]`（:214-215）；`base_names` 提供时 base 两端**直接复用生产名单**（:216-219）；base 变体 longs/shorts=base_long/base_short（:236）；short_filter longs=base_long（:241）；long_boost shorts=base_short（:246）。
- rp2 `screen_variant_target():224`：同 asc/best_first（:248-249）；筛变体 `longs=base_long` 恒等（:275），空头只在 base_short 内筛（:269）。
- `build_variant_targets`（b4:282 / rp2:286）：`base_names=(list(bt[bt>0].index), list(bt[bt<0].index))`（b4:301 / rp2:309），n_long/n_short 取自生产 bt；base 变体直接 `targets[t]=bt`（恒等）。
- 生产 `fiveleg_variant_utils.decile_target:39` = `qcut(score.rank(method="first"),10)`（ascending）。best_first=asc[::-1] 与 qcut 顶十分位同 tie-break（并列取后出现者）。
- 60股并列反例（探针 B，独立）：s52..s59 并列最高跨顶十分位边界（6名）；生产 qcut 多头 = **s54..s59**；旧 descending rank(method=first) 选 **s52..s57**（B3 证反例真实）；修复后 best_first[:6]==生产（B2），b4/rp2 base 及筛变体多头逐位==生产（B4/B5/B6）。
- test_b4:528 / test_rp2:570 TestTieBreakProductionReuse（含 test_counterexample_is_real、base/变体==生产、base_names 直复用、名数不符报错）；rp2 `test_long_side_never_changes_with_ties:597` 遍历全 VARIANTS×keep/drop 断言多头==生产、空头⊆生产空头。
- 变异 M6：base 换回 descending → base-matches-production 测试 FAIL。**非空真。**

### 6. P2-1/P2-2/P2-4/P2-5 守卫 —— 到位

- **P2-1**（p02:143）：完整索引相等+NaN位置相等+非空共同有限+有限max差。test_p02 TestCrossPanelGate:454（7反例：disjoint/missing/NaN-pos/all-NaN/diff/warmup/identical）；变异 M5（换回交集-only）→ disjoint 测试 FAIL。
- **P2-2**（p03 ledger_month:180-195）：ls_net/rf/L/S/F 逐项 isfinite；mix 逐项 isfinite（:190）+ 和=1（:192）；u isfinite+范围（:194）。build_ledger：残差有限（:365-367）、total_net 非有限 RuntimeError（:368-369）。test_p03 TestNaNGuards:457（mix NaN/和错/非有限输入/unborrowable NaN/植入NaN total 变异）。
- **P2-4**（p02:134 validate_univ）：`int(univ)!=3000`→ValueError；run_full:1042 入口调用；CLI `--univ type=int default=3000`（:1319）。test_p02 TestUnivGate:502（1000/5000/0/2999 必抓）。
- **P2-5**（p02 run_full:1195）：风格归因 `style_betas(settled_only(leg_nat[name]["net"], realized_at), ffm)`，与主绩效同一完整结算口径。test_audit_fixes TestMiniPipelineP02:266 验证 settled 过滤（末月未结算→2月，全结算→3月）。

### 7. 测试质量 —— 达标

- **353 项全过**（实测 `unittest discover -s results/fiveleg_improvement_20261201 -p "test_*.py"` → Ran 353 tests, OK, 33.995s）。修复说明称基线 295→新增 58（含全部反例）；353 已实测确认，+58 未独立重基线（研究目录整体 untracked，无 git 基线可 diff）。
- test_audit_fixes **14 项全过**（TestEntryGates 6 + TestEconomicSemantics 3 + TestWarnGapLedgerLevel 1 + 4 条 mini pipeline）。
- **新增反例非空真**：6 个在内存变异（M1 warn缺口只收rf / M2 诊断行标STANDARD / M3 max(skipna=False) / M4 机械rf选K / M5 交集-only跨面板 / M6 descending tie-break）**全部被对应测试抓获**（failures/errors>0）。
- run_full 入口级覆盖：crosscheck_replica（b4/rp2）、assert_cross_panel_consistent（p02）可注入小面板直测；4 条小型端到端（rp2/b4 信号→生产两端复用→next_close账本→风险缩放→P03资本口径；p02 目标→账本→settled→资本化summary；p04 LOO/add-one资本化+freeze现金计息），全部不加载 CRSP。
- 旧「纯P&L−rf=标准夏普」自证测试已改资本化手算：test_b4:397 / test_rp2:429（assertNotIn STANDARD + 资本化手算 + 机械rf反例）、test_p02 选K桩:143、test_p04 evaluate:430。

### 8. 是否引入新 P0/P1 —— 未发现

- **PIT/next-close 未破坏**：validation_replica（p02:186）用生产原语 `ip.tangency_ls/ip.period_ledger`，`location=days.get_loc(t)+1`、`executable.notna()&gt(0)` 过滤（探针 G1-G3），与生产 validation_ols_ipca（ipca_window_compare:104-156）同守卫同时点；lam 仅用于生产 weak_id 判定、不进 target，故 replica 省略 lam 不影响目标/收益/换手（硬核对 <1e-12 兜底）。test_p02 TestValidationReplica:417 用**真实生产函数**核对逐位一致 + 变异必抓。p02 `--self-test` 实测 EXIT=0（return-free targets / next-close / realized-only / terminal filter 全过）。
- **结算过滤未破坏**：探针 E1/F 证实资本帧月集 == 纯P&L帧月集。`exposure_from_books`（p03:273）与 `combined_net`（holdings_ledger:206）同跳过 NaN 权重行；缺 active sleeve 时 combined_net 先 raise（exposure_from_books:282 亦先调 combined_net），故月集一致。p02 capital_composite_frame:578-579 在 build_ledger 后按 realized_at 非空过滤，与 composite_series 的 settled_only 同窗（探针 F1-F3：末未结算月被剔、ls_net==settled纯port_net）。
- **rf 无重复入账**：探针 E3/E4/D3 —— total_net==ls_net+各分项（现金/proceeds/保证金/融资/借券/基差各一次），excess_total==total_net−rf（再减一次基准 rf）。ls_net 为纯多空绝对 P&L（不含 rf），资本层不重复计股票/期货收益。PB dollar-neutral 净 rf 基数=E−N（rf 一次）。
- **资本配置安全**：p02/p04 用 PB（margins 0.15、全利息开关、raise）；tangency gross=1 → need=0.85(L−1)≤0 → B=0 恒无违规，raise 不会误阻断选K。b4/rp2 cap_regT（margins 0.5、short_margin off、warn）+ cap_PB。regT warn 违规月新分项正确计成本。

---

## 三、残留事项（低影响，不阻断重跑）

1. **P2-6 未修（边界内，已披露）**：行业映射忽略 secinfoenddt 位于生产文件 factor_fundamentals_ext.py:61-87，本轮禁改生产文件，留待生产侧裁决。属陈旧分类（非未来函数）。**仍开放。**
2. **p03 对照列标签（ cosmetic，P2 低）**：`compare_calibers():378` 的 `pure_ls_p01` 列仍用 metric 名 `sharpe_rf_excess_STANDARD`（值=机械 ls−rf，p01 过渡口径）；`build_ledger:352` 月表含 `excess_ls=ls_net−rf` 诊断列。二者均由列名/caliber 区分、**不被 p02/p04/b4/rp2 正式指标消费**（grep 确认），仅 p03 自身对照输出。建议后续把 pure_ls_p01 列的 sharpe 名改标 DIAGNOSTIC/TRANSITIONAL 以杜绝误读，非阻断。
3. **跨模块主窗口径差异（解释性 caution，P2 低，pre-existing）**：p02 用 settled_only 剔右删失末形成月（2025-11），p01/p04 用日历实现月窗（131月，含末月）。审计对 p01/p04 月份对齐判通过，修复**保持**各自口径（探针 E1 证月集未变）。重跑后比较 P02 与 P04 正式指标时注意末月差一月，非代码 bug。
4. **validate_univ 的 int()  coerce（极低）**：`int(3000.9)==3000` 会通过；CLI type=int 已挡，仅直接 API 传浮点可绕过。建议改 `univ!=3000`（不取整）更严，非阻断。
5. **闸门容差边界不一致（极低）**：b4/rp2 crosscheck 用 `diff>=tol`，p02 用 `diff>tol`。均为硬闸门，仅恰好等于 tol 时判定略异，无实质影响。
6. 修复说明称「git status 确认无 tracked 文件改动」——实测 `git status --porcelain` 无任何 tracked 修改（研究目录与审计报告整体 untracked，0 tracked 文件）。生产文件零改动属实；但因研究目录 untracked，**无 git 基线可 diff 修复前后**，本审查以当前文件态逐行核 + 探针/变异验证。

---

## 四、重跑就绪判定

**可以重跑全量。** 修复说明 §四 的重跑表正确：

| 模块 | 重跑 | 理由（审查确认） |
|---|---|---|
| p02_ipca_reconnect | 必须 | K 目标改资本化→选中 K 可能变（实证 K=4≠机械6）→逐股目标/变体/全部 CSV 重算；变体比较/CI 改资本化；腿级/归因列改名 |
| p04_attribution | 必须 | LOO/add-one/基准/风格 y/最差月 PORT 全资本化→边际数值与 alpha 变 |
| p03_capital_ledger | 必须（regT/warn） | warn 违规月新增缺口利差成本→total_net 下降；PB/raise 无违规月时新分项恒0、数值不变 |
| b4_quality_core | 必须 | regT warn 成本变 + tie-break 可能改并列月变体名单 + 诊断标签/列变更 |
| rp2_max_screen | 必须 | 同 b4；P1-2 闸门修复后全量入口不再被热身 NaN 阻断 |
| p01_baseline | 不需要 | 未改动（过渡基准） |
| a1_target_vol / a2_minvar | 不需要 | 未改动；P03 配置均 raise，无违规月新分项恒0 |

**重跑注意（审查补充）：**
- 正式采纳依据 = 资本化行（P02 comp/K、P04 LOO/add-one/style、B4/RP2 fiveleg_cap_*）；纯P&L诊断行不得与总资本标准夏普混报。
- P02 重跑后若 K 变化，同步刷新 k_mapping 与下游引用。
- B4/RP2 regT warn 违规月 now 计完整 rf+spread，total_net 较旧下降；关注 n_margin_violations。
- P2-6（行业 secinfoenddt）仍开放，影响 P04 行业归因（陈旧分类，非未来函数），生产侧另行裁决。
- 残留事项 2/3 为低影响标签/口径解释项，不阻断重跑。

---

## 五、独立探针与变异结果汇总（可复现）

探针（临时目录，只读仓库）：
- `review_fix_probe1.py`：A  warn缺口手算(10项) / B tie-break 60股(8项) / C NaN闸门(13项) / D 资本化rf一次(4项) —— **全 PASS，FAILURES: NONE**。
- `review_fix_probe3.py`：E p04资本帧vs纯帧月集/rf一次(5项) / F p02结算过滤(3项) / G replica next-close保真(3项) —— **全 PASS**。
- `review_fix_probe4.py`：p02 玩具三口径 1.9208/1.6454/−0.5858 互异 + 资本化==手算 —— **PASS**（与修复说明数字逐位吻合）。
- `review_fix_probe2.py`：6 个在内存变异 M1-M6 —— **全部 CAUGHT**（反例非空真）。

命令复核：
- `py -3.14 -B -m unittest discover -s results/fiveleg_improvement_20261201 -p "test_*.py"` → **Ran 353 tests, OK**（33.995s）。
- `py -3.14 -B -m unittest discover ... -p "test_audit_fixes.py" -v` → **Ran 14 tests, OK**。
- `py -3.14 -B results/fiveleg_improvement_20261201/p02_ipca_reconnect.py --self-test` → **EXIT=0**。
- `git status --porcelain`（过滤 untracked）→ **空**（生产文件零改动）。

**最终判定：P1-1/P1-2/P1-3 与 P2-1/2/3/4/5/7 均正确修复，反例非空真，未引入新 P0/P1，PIT/next-close/结算过滤/rf 一次入账均保持。P2-6 边界内未修（已披露）。代码可重跑全量。**