# B3 代码审查包：动量崩溃与空头反弹连续控制（code_audit_b3.md）

日期：2026-12-02　HEAD：7563246　状态：**只写代码 + 编译 + 合成玩具测试 + 变异探针完成，未启动全量回测**（预注册 §6 顺序：写代码→审查包→独立审查→复核→玩具/扰动/变异→通过后才全量）。

验证退出码（本次实测）：
- `py -3.14 -B -m py_compile b3_crash_control.py test_b3.py` → **0**
- `py -3.14 -B test_b3.py` → **0**（Ran 75 tests, OK；UTF-8 与原生 GBK 控制台均 0）
- `py -3.14 -B b3_crash_control.py --dry-run`（原生 GBK 控制台）→ **0**（ALL PASS）
- `--dry-run`（PYTHONIOENCODING=utf-8）→ **0**
- run_full 依赖 import 冒烟（exp_combo_methods / factors / portfolio_multifactor / portfolio_multifactor_strategy / characteristics_alpha3 / sota_additions / momentum_targetvol / data_loader，仅 import 不调用 build_legs）→ **0**（1.8s，无模块级数据加载）
- 变异探针（temp/b3_mutation_probe.py，8 类故意植入 bug）→ **8/8 CAUGHT，退出 0**
- `git diff --check` → 干净；生产文件（exp_combo_methods / holdings_ledger / fiveleg_variant_utils / momentum_targetvol / regime_analysis / portfolio_multifactor / factors / data_loader）`git status` → **空**（零改动）。

---

## 1. 目的与预注册引用
- `PRE_REGISTRATION.md` §4 第二批「**核心多空分开 + 空头反弹连续控制**」（任务编为 B3，第三批针对 core 最大弱点 2009 崩溃）。背景：core 动量 2009 崩溃 worst09≈−0.083（RESEARCH_LOG / P0-4 core 主引擎）。
- **Daniel-Moskowitz(2016)**：动量崩溃可预测——市场急跌后高波动 → 动量（尤其空腿=高β输家）暴力反弹。市场状态是**领先指标**。
- B3 假设：用市场状态（mktrf 已实现波动/短期趋势/空腿β/可选宽度）**连续缩放**动量暴露（非二元清仓），温和向固定先验收缩，改善 CVaR/最差月，**即使平均夏普不升**（尾部改善保留为风险模块，预注册 §7「解释缓解失效状态」可继续）。
- §5 已有结论：core cap60%/小盘1001-3000/等权/iv3 rolling36 等冻结规格不动；本实验**不加新腿、不改选股名、不改信号权重、不改成交时点**，只加连续暴露缩放叠加层。
- §1 统一口径：rf 日度复利到**实现月**（label+1）严格匹配；标准夏普=√12·mean(e)/std(e,ddof=1)；禁 mean/std 冒充；禁重复扣 rf；**禁纯P&L机械减rf冒充资本化**（审计 P1-1）。
- 与 B4 关系：B4 改 core **选股名**（质量过滤空头，已证五腿 +0.077iv/+0.095PB 经风险/分散渠道）；B3 改 core **暴露缩放**（市场状态连续控制）。两者正交，可后续叠加（本批不合并，隔离机制）。

## 2. 新增文件清单（无任何生产文件修改）
| 文件 | 性质 |
|---|---|
| `results/fiveleg_improvement_20261201/b3_crash_control.py` | 新增入口（--dry-run / 全量），5 变体 + 市场状态信号 + 连续缩放 + 崩溃窗 + 五腿/p03 接入 |
| `results/fiveleg_improvement_20261201/test_b3.py` | 新增合成单元测试（71 例） |
| `results/fiveleg_improvement_20261201/code_audit_b3.md` | 本审查包 |
| `results/fiveleg_improvement_20261201/dryrun_b3/{b3_variants,b3_core_monthly,b3_fiveleg,b3_crash_windows}.csv, b3_config.json` | dry-run 玩具产物（独立子目录，不触碰正式产物名） |
| `Temp/alphalab_audit_verify/b3_mutation_probe.py` | 变异探针（临时工作目录，非仓库产物；monkeypatch 验证测试必抓，不改研究/生产文件） |

- 全量模式正式产物（**尚未生成**，审查通过后才运行）：`b3_variants.csv / b3_core_monthly.csv / b3_fiveleg.csv / b3_crash_windows.csv / b3_config.json`（本目录）。`_guard_outputs` 未核验不覆盖（--force 显式）。
- **只读 import**：`holdings_ledger.{Month,combined_net,scaled_core,target_book,freq_dates}`、`p01_baseline.{align_realized,cvar,load_rf_daily,rf_monthly,stats_block,sharpe_excess}`、`p03_capital_ledger.{CapitalConfig,exposure_from_books,build_ledger,_estimate_flags}`、`fiveleg_variant_utils.daily_returns_from_targets`。全量分支再 lazy import `exp_combo_methods`（build_legs / rolling_alloc / _targets / _target_sleeve / _delayed_market，全部只读调用）、`factors.{FactorData,prepare,raw_momentum}`、`portfolio_multifactor.{zscore_frame,hedge_series}`、`portfolio_multifactor_strategy.build_intra_mom`、`characteristics_alpha3.{all_chars_alpha3,EXPECT_SIGN}`、`sota_additions.iv3_weights`、`momentum_targetvol.realized_vol`（仅交叉校验）、`data_loader.load_crsp`。**dry-run 不触碰 CRSP/sklearn/matplotlib**（市场状态用合成 mktrf，账本用玩具 Month）。

## 3. 收益语义与口径（资本化口径！与 P0-1/3、B4 审计 P1-1 完全一致，禁混用）
- 腿 / `combined_net` 输出 = **纯多空 P&L**（自然月、形成月标签、含 10bp 交易费、跨月边界 carry 归下月），**未含未占用现金 rf**。
- **原始 P&L 行**（core_full / core_mainwin / fiveleg_iv_roll / fiveleg_freeze_base_W）只报**纯P&L诊断 Sharpe**（`sharpe_pure_pnl_DIAGNOSTIC`=√12·mean(net)/std(net,ddof=1)，**不减 rf**），不得出现 `sharpe_rf_excess_STANDARD` / `rf_cagr` 标签（单元测试断言）。
- **正式 rf 超额指标仅 fiveleg_cap_PB / fiveleg_cap_regT 行**：p03 层 `total_net = ls_net + 现金/proceeds/保证金利息 − 融资/违规缺口利差/借券/不可借/基差展期`；rf 入账一次（净基数=E−N）后再减**实现月**(label+1) rf；标准夏普=√12·mean(e)/std(e,ddof=1)。**非纯P&L机械减rf**——单元测试 `test_capitalization_not_mechanical_rf_subtraction` 手算 total_net−rf 且断言 ≠ port_net−rf（经济反例），变异探针植入机械减rf必抓。
- **PB 主口径**（`p03_config_pb.json`，15/15 保证金，raise）；regT 对照（50/50，warn）。沿用 p03 审计 P1-3 修复：warn 违规月资金缺口按完整 rf+spread 计息（rf 经负 cash_interest、利差经 violation_spread_cost），本层只读复用，不重复入账。ESTIMATE 费率（short_mix/借券/融资利差/基差/不可借）按 p03 `_estimate_flags` 如实标注。**PB raise 违规月处理**：`safe_build_ledger` 包装——某变体在 PB 下保证金违规 → 该变体该口径判**无效**（NaN 指标 + `total_capital_INVALID_margin` 标注 + n_margin_violations=−1），**不中止整个实验**（预注册「变体无效」语义）；非保证金错误（rf 缺失/对账失败/非有限）照常 raise，不静默吞掉正确性问题。regT warn 不 raise（截断+标记）。
- core 单独评估窗 = 全共同窗（core 历史早于 2010，含 2009 崩溃）+ 主窗（实现月 2015-02..2025-12）两行；五腿评估窗 = p01 主窗（131 月，base 软校验 vs baseline_stats.csv）。**五腿主窗 2015-2025 不覆盖 2009**（IPCA 腿 2010 起），故五腿崩溃窗仅 2020 有值、2009→NaN（如实报 n）；2009 崩溃改善看 **core 全窗**行。

## 4. 市场状态信号 PIT（全部仅用 ≤t 数据）
- **vol21/vol63**：`mk_daily = d.ff["mktrf"].reindex(d.close.index).fillna(0.0)`，每个形成日 t 取 `mk.loc[:t].tail(21/63).std(ddof=1)·√252`（与生产 realized_vol / regime_analysis 同 ddof=1）。窗口不足→NaN。
- **trend21**：`(1+mk.loc[:t].tail(21)).prod()−1`（过去 21 日累计）。
- **vol_spike**：vol21/vol63（骤升代理，>1=短期波动高于长期）。
- **short_beta**（「输家高β」度量）：当月生产 core 空腿名（base_targets[t] 负权名，形成日 t 由 composite≤t 确定）等权日收益对 mktrf 的滚动 β=cov/var（过去 63 日，min_obs40，ddof=1，仅≤t）。空腿名在 t 已知、其历史收益≤t 可知 → PIT 安全。
- **breadth**（可选横截面宽度，COMPUTE_BREADTH=True，信息项不驱动变体）：universe 内过去 21 日累计收益>0 占比（仅≤t）。**平均相关性为更重替代，未实现（需裁决）**。
- 单元测试：closed-form（numpy 独立对设计数组切片重算 vol21/63/trend21/spike）；**直接值断言** vol63[t]==std(mk≤t.tail63)（杀全样本/未来窗突变）；未来扰动（mk 未来 +0.5 / 追加极端日 / 收益未来 +0.3）不变过去信号/short_beta/breadth（逐位）；min_obs 热身 NaN；ddof=1≠ddof=0。变异探针：全样本 market_signals / 全样本 short_beta 必抓。

## 5. 连续缩放逻辑（温和 + 向固定先验收缩，不二元清仓）
**统一缩放函数**（手算可验证）：
```
s_raw = 1 − SENS·dev
s     = 1 + SHRINK·(s_raw − 1)        # 向固定先验 1 收缩
s     = clip(s, LO, HI)               # 温和界 [0.5,1.5]
dev 缺失（热身）→ s = 1（中性先验）
```
默认 SENS=0.5, SHRINK=0.5（**有效敏感度 0.25**），LO=0.5, HI=1.5。手算：dev=0→1，1→0.75，2→0.5，4→0.5(clip)，−1→1.25，−2→1.5，−4→1.5(clip)，NaN→1。**空腿最低 0.5×（非二元清仓）**。

**各变体 deviation**（固定先验参考水平 VOL_REF=0.16/TREND_REF=0.10/BETA_REF=1.0/SPIKE_REF=1.0）：
| 变体 | 机制 | dev | 方向 |
|---|---|---|---|
| base | 生产 core（target-vol+β对冲） | — | 对照 |
| vol_whole (a) | whole-core 杠杆叠加 | vol63/VOL_REF−1 | **对称**（低波动温和加杠杆 s>1，高波动减仓 s<1） |
| trend_short (b) | 空腿目标缩放+重建 | max(0,−trend21/TREND_REF)·(vol63/VOL_REF) | **单边≥0**（急跌+高vol→只降空腿 s≤1） |
| crowd_short (c) | 空腿目标缩放+重建 | max(0,short_beta/BETA_REF−1)+max(0,vol_spike−SPIKE_REF) | **单边≥0**（输家高β+骤升→只降空腿） |
| combo (a+b) | trend_short 重建 + vol_whole 叠加 | 两者 | 展示可叠加 |

**两种缩放机制（关键，均叠加在现有 target-vol 之上，非替换）**：
1. **whole-core（vol_whole / combo 的 vol 层）**：`scale_book_whole(base_scaled, s_vol)` 把生产 scaled_core 输出账本**所有美元头寸/P&L × s(t)**。数学上**恒等于 `scaled_core(raw, lev·s, beta, market, carry)`**（整体杠杆再缩放，单元测试逐位验证 gross/carry/target/end_value 恒等）→ 多/空/期货同比例缩放，**保持美元中性（Σ股票=0）+ β 中性**。s=1→与 base 逐位一致。
2. **short-leg（trend_short / crowd_short / combo 的 trend 层）**：`scale_short_targets(base_targets, s_short)` **只缩空腿负权**（多头不动）→ 净多=1−s → `rebuild_core_scaled` 重建 raw book → **同一** target-vol(12%)+rolling36 β 对冲（`hedge_series` 对净多账本重估 β → scaled_core 自动「升对冲」）。s=1→与 base 逐位一致。
- 单元测试：whole-core 手算（gross .0192×.75=.0144）+ ==scaled_core(lev·s) 恒等 + s=1 恒等 + 美元/β中性保持 + no-op 必抓；空腿手算（多{a,b}.5不动/空{g,h}−.5×.6=−.3/净多.4）+ 误缩多头必抓 + s=1 恒等；玩具 core gross 崩溃月 t2 base−.055→short06−.035（缓解，仍亏损非清仓翻转）。

## 6. 总风险控制（保持总风险预算可比）
1. **whole-core**：s_vol 叠加在 target-vol 之上，有效波动=12%·s_vol；clip[0.5,1.5]+收缩使平均≈基准（低波动加/高波动减对称）。
2. **short-leg**：空腿缩放后**同一** target-vol(12%,cap1.5,126日)+β 对冲重估（β 自适应净多账本），core 目标波动仍≈12%（**成分变安全，非加杠杆**）；iv3 信号权重用基准成分收益计算一次全变体共享（缩放不改信号权重）。
3. **诊断层**：逐变体 mean_sigma_hat / mean_leverage_targetvol / mean_leverage_effective（=lev×whole叠加）/ mean_beta / mean_scale_short / mean_scale_whole + **core 年化波动比 vs base**（权威可比性指标，从实际 core_nats std 计算）；波动比超出 **[0.80,1.25]** 标记（信息项，不自动否决；需裁决）。
4. `realized_vol_past` 为 momentum_targetvol.realized_vol 的只读复刻（8行同公式）；全量模式对 base 日序列与**生产实现逐位交叉校验 <1e-12**（硬闸门 crosscheck_replica，NaN位置/索引/空交集守卫）。
5. **重构恒等硬闸门（P0）**：base 变体重构 core（同 prepare/active列/信号/iv3/账本/缩放）自然月 net 与 `build_legs(books=True)` 生产 core **逐位一致 <1e-10**，否则 raise。各变体 core 自然月指数必须一致（热身同步）；base 五腿 vs p01 baseline_stats.csv 夏普软校验（过渡口径诊断对账）。

## 7. 时间线 / 无前视论证（预注册 §6/§11 闸门）
- 信号：composite/iv3 形成日≤t；市场状态 mktrf/空腿β/breadth 全部仅用≤t 日收益；缩放 s(t) 在形成日 t 决定，作用于 t→t+1 持有期。
- 成交：`target_book(execution_prices=d.close, execution_clock="next_close")` → **次一交易日收盘成交**，旧仓等待期继续 earning，跨月 carry 归下月（生产账本本体，未改动）。单元测试：首收益形成日+2；**故意把收益放形成日+1（同日成交）→ next_close 账本赚不到（变异必抓）**。
- whole-core 叠加：s(t) 乘在已形成账本上，不引入新信息；short-leg 重建：s_short(t) 仅用≤t 市场状态，重建后 σ̂/β 仅≤t（hedge_series rolling cov shift(1)）。
- 权重：rolling_alloc iv（t 月权重只用 <t 腿收益，warmup60/reest6/vol_win36，生产实现）；freeze_base_W 诊断冻结基准路径（隔离缩放 vs 配比反馈）。
- PIT 扰动：改未来 mktrf/收益 → 过去信号/short_beta/breadth/缩放逐位不变（单元测试 + 变异探针）。
- rf：实现月严格匹配，缺 rf 直接 raise（p01.align_realized）；窗掩码 Period 比较（December 纳秒末边界回归测试）。

## 8. 运行命令 / 内存 / 输出目录
```
# 玩具（不加载 CRSP，秒级）
py -3.14 -B results/fiveleg_improvement_20261201/b3_crash_control.py --dry-run
py -3.14 -B results/fiveleg_improvement_20261201/test_b3.py
# 变异探针（临时目录，验证测试必抓）
py -3.14 -B C:/Users/21696/AppData/Local/Temp/alphalab_audit_verify/b3_mutation_probe.py
# 全量（重：审查通过后才允许；串行防 OOM；不得与其他 CRSP/IPCA 面板任务并行）
py -3.14 -B results/fiveleg_improvement_20261201/b3_crash_control.py
```
- 全量内存路径：build_legs(books=True)（第一次面板，取其余四腿+生产 core 对照后 del/gc）→ prepare+adjopen（第二次面板，与 b4/p04 先例同）→ alpha3（del/gc）→ iv3 合成 → base 重构恒等校验 → 市场状态信号（mktrf 日频 + 空腿β 逐月 + 可选 breadth）→ 逐变体：whole-core 叠加（轻，无重建）/ short-leg 重建（raw book 用后 del/gc）→ 五腿 rolling iv + combined_net + p03。**short-leg 重建 2 次（trend/crowd）+ combo 复用 trend 重建**，与 b4 逐变体重建同量级；质量帧不加载（B3 无 Compustat）。
- 输出：全量写本目录 b3_*；dry-run 写 dryrun_b3/；`_guard_outputs` 防未核验覆盖；config 存 commit/数据 sha16/参数/窗口/检查/裁决点/信号摘要/风险诊断。

## 9. 需裁决假设（NEEDS_ADJUDICATION，config 同步标注）
1. **缩放函数形式/敏感度**：s=clip(1+SHRINK·((1−SENS·dev)−1),LO,HI)，SENS=0.5/SHRINK=0.5（有效0.25），界[0.5,1.5]。未扫参（预注册§8 粗网格先行，本首批只测机制）；tanh 软压缩/线性/幂律替代、SENS/SHRINK 邻域、更温和界[0.7,1.3]需裁决。
2. **固定先验参考水平**：VOL_REF=0.16/TREND_REF=0.10/BETA_REF=1.0/SPIKE_REF=1.0（固定先验中性水平，非 expanding 自适应）。expanding 中位/分位归一（regime_analysis 路线）为替代，需裁决。
3. **deviation 组合形式**：vol 对称（可加杠杆）vs trend/crowd 单边（只降空腿）；trend=急跌×波动水平乘积、crowd=高β+骤升加和。乘积/加和/门控替代需裁决。
4. **信号窗口**：vol21/63、trend21、short_beta63(min40)、breadth21。21/63 为任务指定；short_beta 窗/逐股β加权/条件β（下行 regime β 放大，regime_analysis 路线）为更细替代，需裁决。
5. **short_beta 代理**：「输家高β」以当月空腿名等权日收益滚动β度量；逐股β加权/市值加权为替代（未实现）。
6. **breadth 可选**：横截面宽度=过去21日累计>0占比（信息项，不驱动变体）；**平均相关性未实现**（更重，需裁决是否补）。
7. **机制选择**：whole-core（保持美元/β中性，有效波动随状态变）vs short-leg（重建+target-vol重估，成分变安全但再杠杆可能部分抵消减仓）。两者经济含义不同，并列对照不预设 winner；combo 叠加可能过度减仓（clip 0.5 兜底）。
8. **资本配置**：PB主(raise)/regT对照(warn)沿用 p03 JSON；ESTIMATE 费率需实测；**PB raise 下违规变体经 safe_build_ledger 判该口径无效（NaN+INVALID标注），不中止整个实验**；regT warn 上报不阻断。whole-core 温和加杠杆(s≤1.5)且 PB cap 宽松(0.85L)，违规概率低；若发生需裁决是否改 invalidate 政策或调缩放上界。
9. **崩溃窗**：反弹窗实现月 2009-03..12/2020-04..12；CVaR99 在 10 月窗尾部仅~1月（统计噪声大，报 n）；core 2009 窗覆盖取决于 CRSP 起点（不覆盖→NaN）；五腿主窗不覆盖 2009。

## 10. 单元测试覆盖（test_b3.py，75 例，全过）+ 变异探针（8/8 必抓）
- **手算缩放/收缩/clip**：crash_scale 8点（含clip/NaN→1）；有效敏感度0.25（dev=1→0.75≠忽略shrink的0.5）；温和界[0.5,1.5]且>0（非清仓）；dev=0→1（向先验收缩）；单调递减；坏界/坏shrink报错。
- **deviation 手算**：vol对称/trend单边/crowd单边（toy t2崩溃月 dev_vol=1/dev_trend=2/dev_crowd=1.5）；NaN传播→中性；变体机制映射（base两层None）。
- **市场状态 PIT**：closed-form（numpy独立重算 vol21/63/trend21/spike，末21高波动spike>1）；直接值断言≤t；未来扰动/追加极端日不变过去；min_obs热身NaN；全样本窗≠末63（杀全样本突变）；ddof1≠ddof0。short_beta手算(t3=−3.0)+90日日频面板PIT；breadth手算(0.5)+PIT+热身NaN。
- **whole-core 叠加**：手算gross .0144；==scaled_core(lev·s)恒等（gross/carry/target/end_value）；s=1恒等；美元中性Σ股票=0+期货同比例；no-op必抓；NaN缩放→中性。
- **空腿缩放**：手算目标（多不动/空×s/净多1−s）；s=1恒等；误缩多头必抓；no-op必抓；逐月缩放t1中性=base/t2崩溃缓解。
- **玩具 core gross**：base t1=.07/t2=−.055；short06 t1=.054/t2=−.035（崩溃缓解，仍亏损非翻转）。
- **风险控制/时点**：σ̂封闭形式(120天±0.01)/min_obs/past-only；lev=min(0.12/σ̂,1.5)/NaN→1；scaled_core手算；next_close首收益形成日+2；同日成交变异必抓。
- **rf 资本化口径**：实现月(label+1)匹配；纯P&L诊断无STANDARD/rf_cagr标签+手算ddof1；**资本化Sharpe(total_net−rf)手算且≠纯P&L机械减rf（经济反例）**；CVaR95/99手算；December窗边界。
- **崩溃窗**：2009 worst−.08/CVaR95/99/均值/月数手算；2020无覆盖→NaN；窗前月(2009-02)不入窗。
- **五腿/p03**：combined_net手算t1=.0385；敞口L/S/F提取（含scaled_core期货F=.48）；whole叠加后敞口同比例缩放（L/S/F×.5）；空腿缩放后空头名义降/多头不变/净多.4；总资本恒等式/rf实现月；freeze vs 重估权重必不同。
- **crosscheck_replica 闸门**：索引/NaN位置/全NaN/值差报错+正常通过。
- **safe_build_ledger（PB raise 优雅无效化）**：正常敞口 ok=True；L=S=5 触发 PB(0.15/0.15) need4.75>cap4.25 违规 → ok=False/led=None **不 raise**；rf 覆盖缺失（非保证金错误）**照常 raise**（不吞正确性问题）；invalid_capital_rows 结构（INVALID caliber/n_margin_violations=−1/NaN 指标/崩溃窗 n=0）。
- **变异探针 8/8 CAUGHT**：①全样本market_signals(PIT)②crash_scale no-op③去clip④忽略shrink⑤误缩多头⑥whole-core no-op⑦资本化机械减rf⑧全样本short_beta(PIT)。

## 11. 相对生产变化
- **零生产文件修改**。b3 是独立研究入口：其余四腿直接取生产 book；core 用生产 helper（ecm._targets/_target_sleeve/_delayed_market）+ 生产缩放/对冲（scaled_core/hedge_series）重构，base 恒等硬校验兜底。
- 新增决策：`market_signals/short_leg_beta/market_breadth`（市场状态信号）+ `crash_scale/scale_short_targets/scale_book_whole`（连续缩放叠加）+ `safe_build_ledger/invalid_capital_rows`（PB raise 违规变体优雅无效化，不中止实验），其余全部复用生产口径。
- 不引入新数据源（mktrf 已在 d.ff 内）；不改变成本/成交/carry/rf 口径；不改选股名/信号权重/冻结规格。
- **与现有 target-vol 区别（叠加非替换，核心）**：生产 target-vol 用 **core 自身**过去126日已实现波动（**滞后**，崩溃中 core 波动飙升才减仓）；B3 叠加层用 **市场状态 mktrf**（**领先**，市场急跌/高波动先于动量崩溃，Daniel-Moskowitz）。两者**相乘**：whole-core l_eff=lev_targetvol·s_vol；short-leg 重建后仍过同一 target-vol/β对冲。B3 不删除/不替换 target-vol。
- 已知限制：①市场波动与 core 波动相关，whole-core vol 缩放与 target-vol 部分重叠（领先 vs 滞后是区别，净增量是实证问题）；②short-leg 重建后 target-vol 再杠杆到12%可能部分抵消减仓（成分变安全是主渠道，β自适应升对冲）；③固定先验未必跨 regime 居中（expanding 替代需裁决）；④combo 双层叠加可能过度减仓（clip 0.5 兜底）；⑤RESTATED 不涉及（B3 无基本面）；⑥反弹窗 CVaR99 统计噪声大（报 n）；⑦五腿主窗不覆盖 2009（看 core 全窗）。
```