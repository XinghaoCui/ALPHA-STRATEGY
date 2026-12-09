# 独立代码审查 R1：真 IPCA 第五腿重建 / 四腿风险分散层

审查人：独立会话（与实现者无关）　日期：2026-12-09
审查基准：`results/ipca_true_20261209/PREREG.md` + 同事原始快照（phase2_panel.py / portfolio_alpha_phase7_2/run.py / l18_core.py）+ 生产路径。
方法：只读代码/文档/小 CSV；未跑回测、未载入大 parquet、未做 git 写操作。外部锚已对同事归档 `portfolio_alpha_B.csv` 实数核验。

## 总体裁决：**BLOCK**

- **P0 × 2**：两处确定性运行时崩溃，全量回测在阶段2 step[4]/step[5] 必然中断，且 `--dry-run` 无法捕获（玩具 art 只含 formal/2015 键、不触发 4 腿 frozen_outer）。
- **P1 × 1**：PREREG §5.2 要求的每变体指标（算术超额/偏度/最长水下）未落盘，交付物与预注册不符。
- **P2 × 12**：披露/健壮性/文档对齐类，不阻断但建议修复。
- 前视、规格转写忠实度、账本/成本/资本同一性、基线闸门、统计推断主体、数值/工程：**核验通过**（详见逐项）。
- 结论：修复 2×P0 + 1×P1 并补反例测试后，方可进入轻量测试→阶段1拟合→全量。当前不得跑全量。

---

## P0（阻断，必须修复）

### P0-1　B 族在部署窗前形成月 KeyError（risk 工件只覆盖 ≥2010-01）
- **文件:行**：`ipca_true_experiment.py:264-281`（`risk_leg_targets`，判据 `if t not in art["z"]` 在 268 行）→ `side_weights:243` → `risk_inputs:187`（`med = art["dmed"][(regime, K, t)]`）；工件侧 `ipca_true_model.py:575`（`deploy_formations = formations_all[formations_all >= 2010-01-01]`，covf/D/D_long 仅对这些月生成）；`ipca_true_experiment.py:149-152`（`z_by_formation` 载入**全**面板 2001-07..2025-11）；B 族原料 `ipca_true_experiment.py:471-472`（`raw_leg_targets` = 全历史 `core_targets/small_targets/wq_targets_q/neiss_targets_q`，me 自 ~2000 起）。
- **问题**：`z_panel` 含 2001-07..2009-12 形成月（训练需要），故 `art["z"]` 有这些键；但 `art["dmed"]/covf/draw` 只有 ≥2010-01 的部署月。`risk_leg_targets` 对 2001-07..2009-12 的 t 判 `t in art["z"]` 为真 → 进入 `side_weights` → `risk_inputs` 取 `("warmup",K,t)` 键 → **KeyError**。small/wq/neiss 腿在 t=2001-07-31 即触发。
- **为什么错**：passthrough 条件用「是否有 Z 面板行」而非「是否有风险工件/是否在部署窗」。训练窗面板行 ≠ 可部署风险输入。B 族 step[4] 必崩。
- **建议修法**：passthrough 条件改为 `if t not in art["z"] or t < pd.Timestamp(LEG_START): out[t]=target; continue`（部署窗前腿收益保持生产原样，仅供 core 叠加层 beta/vol 热身与外层 warmup 历史，与 A0 一致；`legs.loc[LEG_START:]` 本就丢弃 <2010，故不影响评分）。或等价地按 `(regime,K,t) in art["dmed"]` 判据。**补反例测试**：构造 t=2005-01-31（有 z、无 dmed）断言 passthrough 不抛错。
- **证据**：model 仅对 deploy_formations 写 `d_frames/D_long/covf_rows`（`ipca_true_model.py:579-611`）；experiment `load_model_artifacts` 全量载入 z（149-152）；`risk_inputs:187-188` 直接字典索引无缺键保护。

### P0-2　4 腿变体 frozen_outer 用 5 列权重 → KeyError 'ipca'
- **文件:行**：`ipca_true_experiment.py:103`（`FROZEN_OUTER_VARIANTS = ("F4_ew","A2_4leg_newK5","B1_minvar_K5","B2_signalmv_K5")`）；`513`（`base_weights = W.copy()`，A0 的 W 列 = LEGS5 含 ipca）；`522`（`modes.append(("frozen_outer", base_weights.reindex(legs.index)))`——`reindex` 只对齐 index，**不删 ipca 列**）；`524`（`p04.evaluate_portfolio(books, weights, ...)`）；`holdings_ledger.py:217-220`（`for name,w in row.items(): ... m = books[name].get(t)`）；`p03_capital_ledger.py:292-295`（同）。
- **问题**：F4_ew/B1/B2 的 books 只有 4 腿（无 "ipca" 键），frozen_outer 权重却含非零 ipca 列 → `books["ipca"]` **KeyError**。A2（5 腿）不受影响。
- **为什么错**：A0 外层权重冻结到 4 腿变体时未定义 ipca 权重处置（删列重归一？留现金？）。PREREG §2/§3 列了 F4/B1/B2 做 frozen_outer 但未给 4 腿对齐规则；代码直接 reindex 留下 5 列。step[5] 必崩。
- **建议修法**：先在 PREREG 冻结规则（预注册纪律），再实现。推荐：4 腿 frozen_outer = `base_weights[LEGS4]` 逐行重归一到和 1（删 ipca 预算、其余腿按比例放大），并在 PREREG §2 披露该口径；或把 FROZEN_OUTER_VARIANTS 收敛为 5 腿变体。**补测试**：断言传入 `evaluate_portfolio` 的 weights.columns ⊆ books.keys()（dry-run 加一条 4 腿 frozen_outer 玩具）。
- **证据**：`combined_net`/`exposure_from_books` 对 `w!=0` 的列直接 `books[name]`（非 `.get` 于 books 层），缺键即抛；`base_weights` 列来自 A0 `legs.columns=LEGS5`（508-513）。

---

## P1（重大规格/交付偏差，全量前修复）

### P1-1　PREREG §5.2 要求的算术超额/偏度/最长水下未进 summary
- **文件:行**：`p04_attribution.py:150-152`（`_METRIC_KEYS` 只含 n_months/port_cagr/rf_cagr/cagr_diff/geo_excess_cagr/sharpe_STANDARD/vol_annual/mdd/cvar95/cvar99/worst_month）；`p04_attribution.py:196-197`（`evaluate_portfolio` 用 `_METRIC_KEYS` 过滤 `stats_block`）；`ipca_true_experiment.py:524,533`（summary 仅收 metrics+diagnostics）；对照 `p01_baseline.py:179,189,190-191`（stats_block 实际算了 arith_excess_annual/skew/longest_recovery_months/recovery_right_censored）；PREREG §5.2（`PREREG.md:109`）明列「几何与算术超额/…/偏度/最长水下」。
- **问题**：summary CSV 缺 `arith_excess_annual`、`skew`、`longest_recovery_months`（及右删失旗标），与预注册每变体全指标承诺不符。
- **为什么错**：复用了 p04 的窄 `_METRIC_KEYS`，未取 p01 全块。属交付物完整性偏差（非结果错误，DSR 内部自算 skew/kurt 不受影响）。
- **建议修法**：experiment 对每变体 `main_window(ledger)` 直接调 `p01.stats_block(total_net, rf, "x")` 取全块并入 summary（或扩 `_METRIC_KEYS` 的本地副本），保留现有键不变。verify 可继续只校 6 指标子集（§5.8 允许）。
- **证据**：`_METRIC_KEYS` 列表无上述三键；`write_report` 表头亦未含（780-786）。

---

## P2（披露/健壮性/文档对齐，建议修复）

1. **B1 minvar 截负代理未写入 PREREG 正文**：`ipca_true_experiment.py:257-261` 对 minvar 与 signalmv 同样截负+EW 回退；manifest caveat 已披露（727），但 `PREREG.md:67`（B1 行）只写「w ∝ Σ⁻¹1 归一 sum=1」未提截负。建议 PREREG B1 补「截负长仓代理+全截 EW」。（数学上 Σ PD ⇒ Σ⁻¹1 必有正分量，minvar 的 EW 回退不可达，仅 signalmv 可达——可注明。）
2. **B2 空头侧按字面 μ_side=信号 z 大概率退化 EW**：`ipca_true_experiment.py:251,277`（`mu_side = zsig.loc[t]`，空头名单 z<0 → Σ⁻¹μ 多为负 → 截 0 → EW）。代码忠实 PREREG（`PREREG.md:68`），但研究含义是「信号 MV 只作用多头侧」。建议 PREREG 注明该退化，或事前决定是否空头侧用 −z（若改须重新预注册，不得事后择优）。
3. **跨源宇宙/日历包含关系未断言**：阶段1 z_panel 来自 DAta.updated，阶段2 `prepare` 用 Data/（`ipca_true_experiment.py:369`）。`target_book` 对未知列**抛错**（`holdings_ledger.py:98-100`），`mu4.loc[t]` 对缺形成日 KeyError。PREREG 仅核验 2 个日期宇宙一致（`PREREG.md:14-15`）。建议开跑前廉价断言：部署月 `z_panel.permno ⊆ d.close.columns` 且 `deploy_formations ⊆ me`（失败即响亮中止，已属安全失败模式，但应前置）。
4. **AP10_B 无条件读取 vs PREREG 条件句**：`ipca_true_experiment.py:593`（`pd.read_csv(AP_FACTORS)`）；`PREREG.md:114`「若归档可得则加」。文件现存在（已核验），不崩；建议加 `if AP_FACTORS.exists()` 守卫以符条件语义。
5. **natural_month_labels 缺 her 的 tot_ret<−1 / formula_gap / missing_ret_without_terminal 守卫**：`ipca_true_model.py:143-157` 只查 isfinite；her `run.py:97-100,125-126` 另有 bad_ret(<−1)/formula_gap/missing_ret_without_terminal。clean 数据大概率无 <−1，但建议补 `tot_ret>=-1` 守卫以忠实 her good 判据。
6. **月矩 min-50 过滤偏离 her**：`ipca_true_model.py:506-507`（`len(g)<50 continue`）；her `run.py:264-270` 无最小月样本数（仅 rank 断言）。top3000 月通常 ≫50，预计不触发；建议用 `panel_year_audit.csv` 的 finite_labels 最小值核实并在 manifest 披露该近似。
7. **training_diagnostics.csv 的 SSE 用 yy=0**：`ipca_true_model.py:193`（`sse(...,0.0)`）vs her `run.py:283`（含 yy）。(SSE,seed) 选择等价（yy 为同 regime/K 常数），manifest `our_SSE` 已用真 yy（533）；但落盘 fit_rows.SSE 与 her 诊断 CSV 不可直接逐值比。建议 fit_rows 也存含 yy 的 SSE 或注明口径。
8. **忠实度闸门对 K6 也 FAIL 即停（严于 PREREG 主闸门 K5）**：`ipca_true_model.py:571-572`；`PREREG.md:33-35` 主闸门措辞为 K5。保守方向，可接受；建议 PREREG 注明 K6 同闸门。
9. **verify 容差与 PREREG §5.8 的 1e-10 不一致**：`verify_ipca_true.py:131-133,154-155,183-186` 用 1e-9（FF6/alpha/bootstrap CI），`PREREG.md:118` 写 ≤1e-10；外部锚 docstring 写 ≤1e-6（`verify:9`）而代码 1e-3 bp（`verify:158`）。建议统一到 1e-10（实测手动 NW 与 statsmodels 差 ~1e-12，可达），或 PREREG 披露子集容差。
10. **DSR 传入 excess 而非 docstring 所称「月净收益」**：`ipca_true_experiment.py:650-656`（`e=total_net−rf`）；`dsr_recent.py:28` docstring「rets=该策略月净收益」。rf 近常数，skew/kurt 影响可忽略，且与headline excess Sharpe 同口径；建议注明 DSR 用 excess 口径。
11. **基线闸门取 summary_rows[0] 依赖排序**：`ipca_true_experiment.py:546`。当前 OrderedDict A0 首、adaptive 首模式，正确但脆。建议显式 `summary[(variant=="A0_prod5")&(outer_mode=="adaptive_outer")]`。
12. **省略 her 的 accounting_available_at 前视审计**：`ipca_true_model.py:354-360` 未做 her `phase2_panel.py:40-43,62`（`future==0` 断言）。PIT 由生产 characteristics 内部保证（与 her 快照逐字节一致），但缺该独立审计层。建议补 `accounting_future==0` 抽查或在 manifest 披露省略。

---

## 必查清单逐项结论

### 1. 前视 — **PASS**
- regime 切换：`regime_of`（experiment:122-123）warmup≤2014-12 / formal≥2015-01；Γ_w 训练标签 2001-08..2009-12（model:516,62），Γ_f ..2015-01（517,61）。形成 2015-01-30 用 Γ_f，其训练标签 2015-01=2015 年 1 月收益，实现于 2015-01-30 收盘=形成日收盘，次日收盘成交（`_target_sleeve next_close`）→ 无前视；与 her CUT=2015-01-31、formation_through=2014-12 一致（her run.py:25,271；spec json）。warmup 绝不接触 Γ_f（risk_inputs:184 按 regime 取 G）。
- rolling covf：`factors.index<=M & >M-60`（model:214）= 标签月 M−59..M，f_M 实现于形成月 M 月末收盘 ≤t → 仅用已实现因子；自检含「未来月+100 不改 cf」反例（model:439-441）。
- rolling D：同窗 ≤M（model:252），残差 ε=y−B'f 的 y/B/f 均 ≤t 已知；formal 残差用 Γ_f 但仅取 ≤M 窗，无未来泄漏。
- 季度携带：`carry_quarterly`（experiment:284-294）非季度月用最近**过去**季度形成日 z；季度月用当日 z（形成日收盘已知）；test_carry_quarterly 验证前向性。
- μ4 缺失→0：`mu4=0.25*(composite.fillna(0)+zsmall.fillna(0)+zwq_carry.fillna(0)+zneiss_carry.fillna(0))`（experiment:452-453）；composite 在 zm 缺失时 NaN→整体分量 0，符 PREREG「zm 缺失→该分量0」。
- 自然月标签：下一自然月 tot_ret 复利−同月 rf（model:113-159），仅用于训练矩/实现因子/FM/D，**不进入形成日权重**（权重用 Z_t、Γ、covf/D、μ4，皆 ≤t）。
- FM b：`fm_b` 训练窗=regime 标签窗（experiment 用 model:606 `train_months[regime]`），formal b 截至 2015-01，用于 ≥2015-01 形成 → 无前视。
- 外层 `rolling_alloc` 用 `legs.iloc[:k]`（exp_combo_methods:441）严格 <t。

### 2. 规格转写忠实度 — **PASS（含已披露近似）**
- 分年块 start/end/target：model:320-326 与 her phase2_panel.py:24-27 逐字一致（2001 特例 2000-01-03；end=min(year+1-02-07,2025-12-31)；target=max(year-01-01,FORM_START)..min(year-12-31,FORM_END)）；FORM_END 2025-11-30 扩展一月已披露（PREREG:21-22，model:65）。
- bounded_me / load_comp patch：model:335-340 与 her phase2_panel.py:32-35 一致；characteristics.py:35 `from data_loader import load_comp, crsp_monthend_me` → 模块全局可被 patch；fundamental_chars_ext 定义于 characteristics.py:113（同模块）→ patch 生效。fa 一次性 load_comp（model:315）同 her:20。
- standardize 验收：model:357-360 逐月 |mean|<1e-5、|std(ddof0)−1|<1e-5，同 her phase2_panel.py:60-61；characteristics.standardize:210-225 = 1/99 缩尾+总体 z+月内截面（无前视），constant 后置（model:361）同 her:52。
- natural_month_labels 接受规则 vs her FULL_SESSION_PATH/SAME_MONTH_VERIFIED_TERMINATION：本地=全程有限+delret 仅末日+末日非插补（model:143-154），对应 her good+normal/terminal 的**本地近似**；her 外部事件核验（run.py:111-124）本地缺失→已披露（PREREG:26，model:17,646）。delret_imputed fillna(False) 同 her embedded_imputed.fillna(False)。月中退市拒绝（model:149）✓；自检覆盖末日真实/月中/末日插补三反例（model:406-417）。**近似方向**：本地接受未经外部核验的末日退市（her 会拒），差异由因子闸门量化——已披露，可接受。缺 tot_ret<−1/formula_gap 守卫见 P2-5。
- 矩公式/N_t 权重：`month_moments` q=Z'y/n、w=Z'Z/n（model:165-167）= her run.py:267-268；rank(w)==19 断言（model:511）= her:269；yy=y@y（model:513）= her:270。
- fit 接受判据与 (SSE,seed) 选择：`fit_audited`（model:187-206）converged+factor_ordered+factor_means_positive+max(orth,offdiag,ident)≤1e-7，seeds(0,101,202)/tol1e-8/max_iter2000/intercept=False，min (SSE,seed) —— 与 her run.py:280-292 **逐项一致**；l18_core.fit/diagnostics/sse 核验（snapshot l18_core.py:38-58）。obj 用 yy=0 不影响选择（P2-7）。HER_SSE 常量={5:5162.409206941794,6:5138.023415532898} 与 her ipca_training_diagnostics.csv 实数**逐位一致**（已读 CSV 核验）；HER_TRAIN_N=442272/162 月与 her spec json 一致。
- f_t 公式与 lstsq 校验：`realized_factor=solve(G'WG,G'Q)`（model:170-171）= her run.py:299-300；逐月 lstsq 交叉校验（model:553-554，rtol1e-9）≈ her:302-303（rtol1e-11，略松但同式）。
- HAC：`hac_regression`（experiment:312-354）Bartlett (1−h/(lag+1))、无小样本修正、正态 p、statsmodels use_correction=False/use_t=False 交叉校验、连续月守卫 —— 与 her run.py:150-182 **一致**。
- NAMES 顺序 constant+18（model:57）= her l18_core.py:7 / spec json instruments ✓。

### 3. 账本/成本/资本 — **PASS（frozen_outer 4 腿见 P0-2）**
- 阶段2信号路径与 `build_leg_variants(("equal",1000))` 逐项比对（experiment:369-439 vs exp_combo_methods:193-334）：active 列筛选、zm/zi/zh52/neiss、overnight/on_mom（j<13、count<8、univ 掩码）、w40、quarterly=me[month%3==0]、_delayed_market、component_returns(cost=0)、_core_signal_weights(36,0.60,"iv")、composite=zm·w_m+zi.fillna0·w_i+zh52.fillna0·w_h、core_targets、build_core_overlay（next_close raw→gross(cost0)→hedge_series(36)→daily_returns_from_targets(lag1)→realized_vol(126)→leverage(0.12/σ).clip1.5.where(notna,1)→scaled_core）、band=rank_band(1000,3000,top3000)、small=−on_mom.where(band) next_open、wq_targets_m→q 子集/neiss_q next_close、旧 IPCA 冻结 CSV groupby date→target_weight→next_close（end_weight 忽略）—— **全部逐行一致**。
- B 族 core 叠加层用本变体腿收益：`build_core_overlay(d, new_targets["core"], ...)`（experiment:480）gross/daily 均自重配权 targets ✓。
- 侧名义=1（腿毛2）：`side_weights` 每侧归一 sum=1（experiment:257-261），`risk_leg_targets` long×+1/short×−1（274-279）；生产 decile_target 每侧 1 美元（fiveleg_variant_utils:19-50）✓。A 族 gross=1：tangency_ls 归一 sum|w|=1（ipca_portfolio:63-71）✓。
- 外层 rolling_alloc(iv,60,6,36) 用本变体腿净收益（experiment:511，p04.WARMUP/REEST/VOL_WIN=60/6/36 已核验 p04:106）；4 腿在 4 腿重估 ✓。
- PB 配置：`p04.load_capital_config()` 默认 p03_config_pb.json（p04:155-165）；实读 config={m_L0.15,m_S0.15,m_F0.10,short_margin_earns_rf true,futures_margin_earns_rf true,violation raise}，其余默认 financing+50bp/tiers50-150-350/mix.4-.3-.3/unborrowable2%×200bp/basis20bp/proceeds_earns_rf true —— 与 PREREG §4 一致 ✓。
- rf 实现月：p01.rf_monthly 日度复利自然月（p01:79-82），build_ledger real=formation+1（p03:335-336）✓；rf 源 Data/ff_factors_daily（p01:57）✓。
- 成本 10bp×净订单额、跨腿同钟净额化：combined_net（holdings_ledger:206-252）COST=0.001（p04:105）✓。

### 4. 基线同一性硬闸门 — **PASS**
- experiment:544-552：A0 adaptive Sharpe vs BASELINE_SHARPE=1.3662483821428273（core_window:31）±1e-10；`_verify_frozen_baseline(a0)`（core_window:192-213）对冻结 p03_pb 逐月 total_net atol1e-12/rtol0 + rf 逐位相等；失败 raise → 全实验作废 ✓。margin_violations 任一非零 raise（550-551）；p03 build_ledger 本身 raise 政策（p03:376-380）双保险 ✓。
- 腿 index 与基线一致守卫（experiment:515-516）✓。CSV 默认全精度+verify round_trip → 1e-12 可达。
- 取 summary_rows[0] 脆性见 P2-11。

### 5. 统计 — **PASS（指标交付见 P1-1；余 P2）**
- 配对区块 bootstrap：core_window:81-123 同 idx 重采样 v/b、非循环移动块 starts=0..n−12、nblocks=ceil(131/12)=11、[:n] 截断、percentile CI、双侧 p=min(1,2·min(≤0,≥0))；seed20261209/nboot2000/block12（experiment:77-78,575）✓。verify 独立重实现（verify:163-187）算法/rng 调用序一致 → CI 复算可达 1e-9 ✓。
- BH 家族：experiment:578-580 按 baseline 分家族（vs A0 / vs F4 各 11 检验）bh_fdr（core_window:126-136 标准 step-up+单调）✓。
- 稳定性：stability_stats 早晚半/逐年/滚动36（core_window:139-164）✓；research_status 采纳分级 CI>0+早晚同号（experiment:581-589）符 PREREG §5.7（弱段不恶化由 annual/rolling 列人工判读，已落盘）。
- FF6：regress_ff6（ff6_fiveleg_exposure:128-172）NW3/4/5、expected_n=131、连续月守卫、cov_hac(use_correction=False)+manual_nw_cov 交叉校验≤1e-8；ff6_monthly 源 DAta.updated ff_fivefactors（:33,94-112）✓。
- IPCA 定价 alpha：her 归档 K5/K6（130月）+ local_refit 敏感性（experiment:597-629），HAC4/6/12 手动+statsmodels ✓；her 因子覆盖 2015-02..2025-11=130（实读 CSV 1430 行=130×11 ✓）。
- **外部锚实数核验**：her portfolio_alpha_B.csv `B_net_capital,alpha,4,130,2015-02,2025-11,estimate=0.0029764561258808463` → 29.764561258808463 bp；verify HER_A0_ALPHA_BP=29.764561（verify:30,158）差 2.6e-7 bp ≤1e-3 ✓ 锚真实。
- DSR：dsr（dsr_recent:27-40）月频夏普/12 试验/Pearson 峰度/bias=False ✓（excess 口径见 P2-10）。
- verify 独立性：不 import 实验/ core_window 指标函数，自实现 sharpe/cagr/mdd/cvar + statsmodels FF6/IPCA + 独立 boot（verify:33-53,114-187）✓；rf 独立日度复利（65-66）；账本恒等式逐项（80-84）= p03 total_net 公式 ✓；6 指标定义与 p01 一致（vol/cvar/mdd/worst 用 total_net，sharpe 用 excess）✓。容差/doc 见 P2-9。

### 6. 数值/工程 — **PASS（运行时崩溃见 P0）**
- Woodbury vs 直接逆：test_tangency_woodbury_vs_direct（test:50-62）atol1e-10 ✓；tangency_ls Dinv=1/max(D,1e-8)，D 已托底 0.0025 ✓。
- minvar 截负+EW：side_weights:249,257-261 ✓（PREREG 正文缺截负见 P2-1）；rp 用生产 erc_weights（exp_combo_methods:401-416 Spinu 对数障碍 long-only）✓ test_side_rp ERC 等贡献 atol1e-5 ✓。
- risk_inputs 缺失名 B=0/D=中位数托底：experiment:185-196 ✓；D_floor 施加顺序=先中位数插补后 np.maximum(D,0.0025)（196），中位数与单调托底可交换 → 等价「托底后中位数」✓；test_risk_inputs_missing_names_and_floor ✓。
- covf 病态加岭：covf_stable（model:174-184）cond>1e10→+1e-8·I，与 ipca_full.py:57-71 RIDGE/COND_THRESH 一致 ✓；自检 bad-cond 反例 ✓。
- 工件键对齐 (regime,K,formation)：covf CSV itertuples→(regime,K,Timestamp)（experiment:158-163）= model covf_rows（588-591）；dmed/draw/gammas/b_fm 同键核验 ✓；formation_date parquet/CSV parse_dates 均 datetime64[ns] 相等 ✓。
- pandas 3.0 兼容：itertuples/PeriodIndex/groupby/reset_index().rename({"index":...})（legs/W index name=None → "index" ✓；ledger index name=formation_date → reset_index 直接给列 ✓）；未见 append/iteritems 等弃用 API。
- 内存：model 分年块+一次 fa+gc（310-382）；experiment 一次 prepare+一次 adjopen（369-377）；threadpool_limits(1) 拟合（model:525）；串行 CLI（model/experiment 分进程，bind_data 不污染 experiment 默认 Data/ 路径）✓。monthly 存储 Zm/ym ~128MB 可接受。
- l18_core 导入安全：SNAP/config.py ROOT=parents[2]（本地存在），OUT 仅 Path 运算无 import 期 I/O；ipca 包已装 site-packages（find_spec 核验）；根生产模块无 `import config`（grep 核验）→ 无阴影 ✓。

### 7. 测试覆盖 — **FAIL（缺关键反例，dry-run 漏掉两 P0）**
- 已覆盖：Woodbury/侧内四规则/risk_inputs 缺失托底/regime 边界/gross 归一/季度携带/HAC 恢复 OLS/忠实度同一/bootstrap 同一/侧名义守恒（test_ipca_true.py）+ model 自检（自然月标签三退市反例/实现因子 lstsq/covf 无前视反例/D min-obs/ridge）。
- **缺失关键反例（建议补，正是两 P0 的捕获器）**：
  a) `risk_leg_targets` 对「有 z 无风险工件」的部署窗前月（t=2005-01-31）应 passthrough 不抛错（捕 P0-1）。
  b) 4 腿变体 frozen_outer 权重列 ⊆ books 键 / evaluate_portfolio 不抛 KeyError（捕 P0-2）；dry-run 应加 4 腿 frozen_outer 玩具。
  c) `fm_b` 训练窗截止反例（标签月 >CUT 不得入 b）。
  d) `rolling_D` 未来残差扰动不改 D（covf 已有，D 缺）。
  e) `new_ipca_targets` cov="frozen"（C1）取 regime 首月 covf 的反例。
  f) `hac_regression` 缺月→raise 的反例。
- verify 真独立 ✓（不 import 实验指标函数），但 bootstrap 独立实现与原算法同构（规定算法的独立复算，可接受）；degenerate 重采样下 verify sharpe 无 ptp==0 守卫而原函数有（实际数据概率~0，P2 级）。

### 8. PREREG 与代码一致性 — **FAIL（P0-2/P1-1 + 文档缺口）**
- 变体登记 12 个 ✓（VARIANTS OrderedDict 89-102 = PREREG §3 表）；窗口 ✓（warmup/formal 训练窗、部署 2010-01..2025-11、主窗 2015-02..2025-12/131、IPCA 共同窗 130）；闸门阈值 ✓（corr0.99/0.95、基线 1e-12/Sharpe1e-10、bootstrap seed20261209）。
- 披露 ✓：M1 未跑（PREREG:23,model:645）、外部事件缺失（26,646）、2025-11 扩展（21-22,648）、link 重建哈希（16-18,475-480；data_prep/link.parquet+02_build_link.py+link_report.txt 存在）。
- **不一致**：① frozen_outer 4 腿对齐规则未定义且代码崩（P0-2）；② §5.2 全指标未交付（P1-1）；③ B1 截负代理正文缺（P2-1）；④ AP10_B 条件句 vs 无条件读（P2-4）；⑤ K6 同闸门严于主闸门措辞（P2-8）；⑥ §5.8 容差 1e-10 vs verify 1e-9（P2-9）。

---

## 修复优先级与放行条件
1. 修 P0-1（passthrough 部署窗前月）+ P0-2（PREREG 冻结 4 腿 frozen_outer 重归一规则后实现），各补 1 条反例测试并纳入 dry-run。
2. 修 P1-1（summary 取 p01 全指标块）。
3. 建议一并处理 P2-3（跨源包含断言前置）、P2-5（tot_ret≥−1 守卫）、P2-9（verify 容差对齐 1e-10）。
4. 重跑 `--dry-run` + `test_ipca_true.py` + model `--self-test` 全绿 → 阶段1 `--full`（忠实度闸门 K5 corr≥0.99 主闸）→ 阶段2 `--full`（基线同一性硬闸门）→ `verify_ipca_true.py` 全绿 → 独立复算 → 更新 AGENT.md。
5. 存疑项验证方法：P2-6 min-50 是否触发→读阶段1 panel_year_audit.csv finite_labels 最小值；P2-3 跨源宇宙→阶段2开跑前断言 z_panel.permno⊆d.close.columns（逐部署月）；忠实度近似总差异→阶段1 fidelity_report.csv min_corr/max_abs_diff/rms_diff_over_std。

（审查未修改任何被审代码；唯一写入=本报告。）