# B4 代码审查包：盈利质量×动量核心增强（code_audit_b4.md）

日期：2026-12-02　HEAD：7563246　状态：**只写代码 + 编译 + 合成玩具测试完成，未启动全量回测**（预注册 §6 顺序：写代码→审查包→独立审查→复核→玩具/扰动→通过后才全量）。

验证退出码（本次实测）：
- `py -3.14 -B -m py_compile b4_quality_core.py test_b4.py` → **0**
- `py -3.14 -B test_b4.py` → **0**（Ran 43 tests, OK）
- `py -3.14 -B b4_quality_core.py --dry-run`（原生 GBK 控制台）→ **0**（ALL PASS）
- `--dry-run`（PYTHONIOENCODING=utf-8）→ **0**
- run_full 依赖 import 冒烟（exp_combo_methods / factors / portfolio_multifactor / portfolio_multifactor_strategy / characteristics_alpha3 / characteristics / sota_additions / momentum_targetvol / data_loader，仅 import 不调用）→ **0**，无模块级数据加载。
- `git diff --check` → 干净；生产文件（exp_combo_methods / holdings_ledger / fiveleg_variant_utils / characteristics / characteristics_alpha3 / data_loader）`git diff`/`git status` → **空**（零改动）。

---

## 1. 目的与预注册引用
- `PRE_REGISTRATION.md` §4 第三批「**盈利质量第六腿/替换/核心过滤**」；提示词 B4：不要简单平均加新腿，优先测试 cfo_at×动量二维排序 / 质量只过滤动量空头 / 质量只增强动量多头 / 高质量+价格确认 vs 低质量+价格恶化不对称。**首个实验只改 core 最强最弱端，保持总风险不变，检查动量崩溃与 CVaR**。
- §5 已有结论：弱因子平均稀释强因子（边际贡献才是目标）→ 本实验**不加第六腿**，只替换 core 两端选股；core cap60%/小盘1001-3000/等权等已冻结规格不动。
- P0-4 归因（p04_attribution.py / leave_one_out.csv）：core 是主 alpha 引擎（ΔSharpe +0.244）→ 增强主引擎而非稀释。
- 盈利质量族跨期稳定证据：characteristics.py EXT_FUND_CHARS（cfo_at/accr_bs/gp 等）；portfolio_multifactor 方向B（ep/cfo_at 抗行业中性）。
- §1 统一口径：rf 日度复利到**实现月**（label+1）严格匹配；标准夏普=√12·mean(e)/std(e,ddof=1)；禁止 mean/std 冒充；禁止重复扣 rf。

## 2. 新增文件清单（无任何生产文件修改）
| 文件 | 性质 |
|---|---|
| `results/fiveleg_improvement_20261201/b4_quality_core.py` | 新增入口（--dry-run / 全量），5 变体 + 风险控制 + 崩溃窗 + 五腿/p03 接入 |
| `results/fiveleg_improvement_20261201/test_b4.py` | 新增合成单元测试（43 例） |
| `results/fiveleg_improvement_20261201/code_audit_b4.md` | 本审查包 |
| `results/fiveleg_improvement_20261201/dryrun_b4/{b4_variants,b4_core_monthly,b4_fiveleg}.csv, b4_config.json` | dry-run 玩具产物（独立子目录，不触碰正式产物名） |

- 全量模式正式产物（**尚未生成**，审查通过后才运行）：`b4_variants.csv / b4_core_monthly.csv / b4_fiveleg.csv / b4_config.json`（本目录）。`_guard_outputs` 未核验不覆盖（--force 显式）。
- **只读 import**：`holdings_ledger.{Month,combined_net,scaled_core,target_book,freq_dates}`、`p01_baseline.{align_realized,cvar,load_rf_daily,rf_monthly,stats_block}`、`p03_capital_ledger.{CapitalConfig,exposure_from_books,build_ledger,_estimate_flags}`、`fiveleg_variant_utils.{decile_target,daily_returns_from_targets}`。全量分支再 lazy import `exp_combo_methods`（build_leg_variants / rolling_alloc / _targets / _target_sleeve / _delayed_market，全部只读调用）、`factors.{FactorData,prepare,raw_momentum}`、`portfolio_multifactor.{zscore_frame,hedge_series}`、`portfolio_multifactor_strategy.build_intra_mom`、`characteristics_alpha3.{all_chars_alpha3,EXPECT_SIGN}`、`characteristics.{fundamental_chars,fundamental_chars_ext}`、`sota_additions.iv3_weights`、`momentum_targetvol.realized_vol`（仅交叉校验）、`data_loader.{load_crsp,merge_comp_crsp,add_avail}`。**dry-run 不触碰 CRSP/sklearn/matplotlib**（merge_comp_crsp/add_avail 用合成 link/帧，纯函数路径）。

## 3. 收益语义与口径（与 P0-1/2/3/4 完全一致，禁混用）
- 腿 / `combined_net` 输出 = **纯多空 P&L**（自然月、形成月标签、含 10bp 交易费、跨月边界 carry 归下月），**未含未占用现金 rf**。
- 组合/core 超额 = `align_realized(net, rf_m)`，rf 按**实现月**（label+1）严格匹配；标准夏普 √12·mean(e)/std(e,ddof=1)（复用 p01.stats_block，单元测试手算 ddof=1 + 与旧 mean/std 口径区分）。
- p03 总资本层：`total_net = ls_net + 现金/proceeds/保证金利息 − 融资/借券/不可借/基差展期`；rf 入账一次（净基数=E−N），**不重复**；10bp 交易费已含在 ls_net，本层不重复扣。沿用 `p03_config_regt.json`（RegT 50/50，warn）与 `p03_config_pb.json`（PB 15/15，raise）两配置并列报；ESTIMATE 费率（short_mix/借券/融资利差/基差/不可借）按 p03 `_estimate_flags` 如实标注。
- core 单独评估窗 = 全共同窗（core 历史早于 2010，含 2009 崩溃）+ 主窗（实现月 2015-02..2025-12）两行；五腿评估窗 = p01 主窗（131 月，base 软校验 vs baseline_stats.csv）。

## 4. 质量信号 PIT（RESTATED 标注）
- 来源：`characteristics.fundamental_chars(d)["gp"]`（(sale−cogs)/at）与 `fundamental_chars_ext(d)["cfo_at","accr_bs"]`（oancf/at；资产负债表应计 Sloan/Richardson）。**全部走生产 merge_comp_crsp 固定滞后 PIT**：年报 datadate+6mo=avail，月末 as-of（avail<=t），stale>549 日置 NaN；所有 lag 在年报层面 (gvkey,datadate) shift(1)；绝不 join 日频。
- **RESTATED 非严格 as-reported PIT**（comp_pit 未订阅）——与生产 IPCA/特征同源同风险，config `quality_RESTATED` 如实标注；as-reported 升级前结论等级受限（预注册 §7）。
- 质量分位 = 当月 **universe 内**截面 rank(pct=True)（仅当月截面，无前视）；Q=mean(q_cfo, q_gp, 1−q_accr)，**要求三项齐全**否则 NaN（不插补，防覆盖偏差）。
- 缺失处理（需裁决，见 §9）：过滤变体(a/b)缺失=**保留**（防偏向大/老公司）；二维排序缺失 cfo 排最后（池内按 composite 确定性顺延）；不对称缺失=不满足严格掩码。
- 单元测试用**生产 merge_comp_crsp 本体**（合成 link，不读磁盘）：avail 边界当日可见/前一日不可见、stale NaN、年报+6mo（test_quality_asof_boundary / test_quality_stale_nan / test_add_avail_annual_lag）。

## 5. 变体逻辑（只改 core 最强/最弱端；中段不持仓，与生产一致）
名数基准：n_long/n_short 取自**生产 decile 目标**的正/负名数（与 qcut(rank(method="first")) 完全一致，tie-break 列序优先）；base 变体直接复用生产目标（恒等）。每侧名义恒 **$1 等权**（只换名不换名义）。

| 变体 | 规则 | 名数 |
|---|---|---|
| base | 生产 composite（zm+zi+zh52 iv3）十分位 | n/n |
| short_filter (a) | 空头从最差端向上跳过**坏空头**（q_accr≥0.70 或 q_cfo≤0.30，盈利恶化），顺延补足；多头不动 | n/n（全 universe 顺延，必足） |
| long_boost (b) | 多头从最优端向下跳过**坏多头**（q_cfo≤0.30 或 q_gp≤0.30），顺延补足；空头不动 | n/n |
| cfo_double_sort (c) | 动量扩展池（顶/底 **2×**十分位名数）内按 **cfo_at 分位**重排（多降序/空升序，缺失最后），依赖式双重排序 | n/n |
| asymmetric (d) | 多池内 **Q≥0.70 且 high52w≥0.80**（高质量+价格确认）；空池内 **Q≤0.30 且 high52w≤0.50**（低质量+价格恶化）；存活不足名数→持有全部存活（名义仍$1，集中度上升上报）；**零存活→回退 base 端**（fallback 计数上报） | ≤n/≤n |

- (a) 经济假设：动量崩溃来自 junk 输家暴力反弹（2009/2020），空头剔除盈利恶化股缓解崩溃；(d) 是**竞争假设**（经典质量-动量不对称：空 junk 输家），两者并列对照，不预设 winner。
- high52w 用 `all_chars_alpha3` 原始比率（adjclose/252日adjhigh最大，与 zh52 同源），阈值 0.80/0.50 作用于原始比率。
- 二维排序为**依赖式**（先动量池后质量排）；独立 2×3 排序未实现（需裁决是否补，见 §9）。
- 手算玩具（8股，θ=.30）：base 多{a,b}空{g,h}；short_filter 空{g,e}（h/f 高应计被剔）；long_boost 多{a,c}（b 低CFO被剔）；cfo_double_sort 多{a,c}空{f,h}；asymmetric 多{a}（1股，权重1.0）空{h,f}。全部单元测试逐位验证。

## 6. 总风险控制（隔离选股效应，非风险效应）
1. **名义层**：每侧 $1 等权，与生产 decile_target 同（单元测试：各变体 Σ多=+1、Σ空=−1、Σ|w|=2，含不对称少名数情形）。
2. **信号权重层**：iv3 逆波动权重用**基准**成分收益（m/i/h，cost=0 账本）计算一次，全变体共享（rolling36/cap0.60，生产参数）——质量不改信号权重。
3. **缩放/对冲层**：与生产**完全相同**的 target-vol（σ̂=过去126日已实现波动，仅≤t；lev=min(0.12/σ̂,1.5)，热身 NaN→1.0）+ rolling36 past-only β 期货对冲（hedge_series）+ 同一 `_delayed_market` 市场序列/carry。
4. **诊断层**：逐变体报 mean_sigma_hat/mean_leverage/mean_beta/名数均值/fallback 月数 + core 年化波动比 vs base；波动比超出 **[0.80,1.25]** 标记（信息项，不自动否决；风险可比性需裁决）。
5. `realized_vol_past` 为 momentum_targetvol.realized_vol 的只读复刻（8行同公式）；全量模式对 base 日序列与**生产实现逐位交叉校验 <1e-12**（硬闸门），防复刻漂移。
6. **重构恒等硬闸门（P0）**：base 变体重构 core（同 prepare/active 列/信号/iv3/账本/缩放）自然月 net 与 `build_leg_variants(books=True)` 生产 core **逐位一致 <1e-10**，否则 raise。另：各变体 core 自然月指数必须一致（热身同步）；base 五腿 vs p01 baseline_stats.csv 夏普软校验。

## 7. 时间线 / 无前视论证（预注册 §6/§11 闸门）
- 信号：composite/质量/high52w 全部形成日 ≤t 信息（质量 avail<=t as-of）；目标在形成日收盘决定。
- 成交：`target_book(execution_prices=d.close, execution_clock="next_close")` → **次一交易日收盘成交**，旧仓等待期继续 earning，跨月 carry 归下月（生产账本本体，未改动）。单元测试：首收益在形成日+2；**故意把收益放形成日+1（同日成交口径）→ next_close 账本赚不到（变异必抓）**。
- 权重：rolling_alloc iv（t 月权重只用 <t 腿收益，warmup60/reest6/vol_win36，生产实现）；freeze_base_W 诊断冻结基准路径（隔离选股 vs 配比反馈）。
- σ̂/β：仅≤t 日收益 / rolling cov shift(1)（生产公式）；单元测试追加未来极端日不改过去 σ̂。
- PIT 扰动：改 t2 质量/composite → t1 目标逐位不变；改末月账本 → 过去逐月 net 不变（单元测试）。
- rf：实现月严格匹配，缺 rf 直接 raise（p01.align_realized）；窗掩码 Period 比较（December 纳秒末边界回归测试）。

## 8. 运行命令 / 内存 / 输出目录
```
# 玩具（不加载 CRSP，秒级）
py -3.14 -B results/fiveleg_improvement_20261201/b4_quality_core.py --dry-run
py -3.14 -B results/fiveleg_improvement_20261201/test_b4.py
# 全量（重：审查通过后才允许；串行防 OOM；不得与其他 CRSP/IPCA 面板任务并行）
py -3.14 -B results/fiveleg_improvement_20261201/b4_quality_core.py
```
- 全量内存路径：build_leg_variants(books=True)（第一次面板，取其余四腿+生产 core 对照后 del/gc）→ prepare+adjopen（第二次面板，与 p04 先例同）→ alpha3（del/gc）→ Compustat 年报两调用（fundamental_chars/ext，del/gc）→ 逐变体账本（raw book 用后 del/gc）。质量帧 3×(rebal×3000) 常驻（~20MB 级）。
- 输出：全量写本目录 b4_*；dry-run 写 dryrun_b4/；`_guard_outputs` 防未核验覆盖；config 存 commit/数据 sha16/参数/窗口/检查/裁决点。

## 9. 需裁决假设（NEEDS_ADJUDICATION，config 同步标注）
1. **过滤阈值 θ=0.30**：坏空头=q_accr≥0.70 或 q_cfo≤0.30；坏多头=q_cfo≤0.30 或 q_gp≤0.30。未扫参（预注册§8 粗网格先行，本首批只测机制）；阈值邻域是否补 0.2/0.4 需裁决。
2. **二维排序分位/结构**：依赖式（动量扩展池 POOL_MULT=2×十分位名数内按 cfo_at 重排，名数不变）；质量轴=cfo_at 单信号（按提示词命名）。独立 2×3 排序、Q 复合轴、POOL_MULT 邻域未实现——是否补需裁决。
3. **不对称阈值**：Q≥0.70/high52w≥0.80（多）、Q≤0.30/high52w≤0.50（空）；少名数持有全部存活（集中度上升）、零存活回退 base 端——回退策略需裁决。
4. **总风险控制方式**：采用「同一生产 target-vol+β 对冲+共享 iv3 权重+每侧$1」（缩放路线），而非显式波动约束优化；波动比信息带 [0.80,1.25] 超出仅标记——可比性判据需裁决。
5. **缺失质量政策**：过滤保留/二维排最后/不对称不满足（三变体不一致是有意设计，防覆盖偏差 vs 严格掩码）——需审查者确认。
6. **资本配置**：regT(warn)/PB(raise) 沿用 p03 JSON；ESTIMATE 费率需实测；regT warn 下 margin_violation 月数上报不阻断。
7. **RESTATED**：质量信号非 as-reported PIT，结论等级受限（§7 纪律）。

## 10. 单元测试覆盖（test_b4.py，43 例，全过）
- 手算：5 变体名单+权重（含不对称 1 股多头）；每侧名义$1；base vs 生产 decile_target（60股）逐位一致；σ̂ 封闭形式（120天±0.01，std=0.01·sqrt(120/119)·sqrt(252)）；lev 公式/cap/NaN；scaled_core gross=.0192/carry=.00024/期货 −0.48 手算；combined_net 五腿玩具 t1=.0385 手算；core gross 5 变体手算（.07/.04/.075/.07/.075）；CVaR95/99 手算；标准夏普 ddof=1 手算且 ≠ 旧口径。
- PIT：未来质量/composite 扰动不变过去目标；未来收益扰动不变过去逐月 net；merge_comp_crsp avail 边界/stale/+6mo（生产本体，合成 link）；σ̂ past-only。
- 时点：next_close 首收益形成日+2；同日成交变异必抓。
- 崩溃窗：2009 反弹窗最差月 −0.08/CVaR95/均值/月数手算；2020 窗无覆盖→NaN；窗前月（2009-02）不入窗。
- 五腿/p03：敞口 L/S/F 提取手算（含 scaled_core 期货 F=0.48）；总资本恒等式/rf 实现月；freeze vs 重估权重路径必不同。
- 变异防护：过滤 no-op 必抓；缺失质量三政策；未知变体/缺质量输入/名数不足报错；Q 三项齐全要求；universe 掩码。
- dry-run 额外：玩具产物落盘（b4_variants/b4_core_monthly/b4_fiveleg/b4_config）+ GBK/UTF-8 双控制台通过。

## 11. 相对生产变化
- **零生产文件修改**。b4 是独立研究入口：其余四腿直接取生产 book；core 用生产 helper（ecm._targets/_target_sleeve/_delayed_market）+ 生产缩放/对冲（scaled_core/hedge_series）重构，base 恒等硬校验兜底。
- 新增决策仅一处：`quality_variant_target`（两端选股替换），其余全部复用生产口径。
- 不引入新数据源（Compustat 年报已在生产特征链内）；不改变成本/成交/carry/ rf 口径。
- 已知限制：RESTATED；反弹窗 CVaR99 在 10 月窗内尾部仅 1 月（统计噪声大，如实报 n）；core 2009 窗覆盖取决于 CRSP 起点（不覆盖→NaN 标注）；asymmetric 少名数月集中度上升（target-vol 缩放部分吸收，诊断上报）。