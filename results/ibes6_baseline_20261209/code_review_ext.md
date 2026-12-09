# 独立代码审查（扩展批次 A/B/C）— code_review_ext.md

审查日：2026-12-10。审查员：独立新会话（只读审查，未跑回测、未加载大 CRSP parquet、未改被审代码）。
被审：`blend_analysis.py`（A 市场混合）、`orth_ibes_capacity.py`（B IBES 正交 μ 第五腿 + C 容量）。
规格：`PREREG_extensions.md`；基线＝已采纳 ibes6 五腿（H8 冻结预算 / PB 实测借券 / 10bp / 130 月 2015-02..2025-11）。
数值抽查：仅小 CSV 只读复算（`adoption_monthly_ibes6.csv` / `adoption_summary.csv` / `adoption_ff6.csv`），见 §4。

## 裁决：BLOCK

1×P0（B 的正交化回归子 mu4 与规格口径不一致，wq40 全截面秩列集漂移）+ 8×P1（含预注册交付缺口与 alpha 口径）。
A 脚本主体正确（资本闭合/bootstrap/FF6/危机逻辑全 PASS），仅缺逐年分段（P1-8）与 β ddof（P2-1）。
B/C 脚本须修 P0-1 与 P1-1..P1-7 后复审，再放行轻量测试与全量。

---

## 1. P0（阻断）

### P0-1 mu4 的 wq40 分量在与 ipca_true/生产不同的列集上计算 → 正交化回归子≠规格四腿复合
- 位置：`orth_ibes_capacity.py:64`（`d = prepare(start="2010-01-01", end="2025-12-31", top_univ=3000)`，**未做 active 列过滤**）→ `:88`（`g4 = all_chars_alpha4(d)`）→ `:100`（`zwq = zscore_frame(w40, d.univ)`）→ `:107`（mu4）。
- 机制：`characteristics_alpha4.py:284-298` wq_alpha40 = −corr(cs_rank(raw_high), cs_rank(vol))，**全截面秩**（注释明示"全截面（WQ 语义）"）；`alpha_ops.py:166-175` cs_rank 对传入面板**所有列**的有限值取百分位秩；`characteristics_alpha4.py:130-139` 原始 high/vol 面板 reindex 到 `d.close.columns`。故 wq40 值依赖 d 的列集。
- 参照口径：`ipca_true_experiment.py:384-387` 与 `exp_combo_methods.py:193-196` 均 `prepare(None,None)` 后 **过滤 active 列**（`d.univ.any(axis=0)`，全历史曾入宇宙名）。orth 用 2010-2025 未过滤面板（含从未入 top3000 的微盘列），cs_rank 分母/分子同时变化 → 宇宙内股票的 rh/rvol 百分位被非线性压缩（量级 O(0.1-0.3) 秩单位）→ wq40 → zwq → mu4 实质偏离。
- 后果：(a) go/no-go 截面相关（`:118-124`）对的是错误复合；(b) 正交残差（`:128-135`）对的是错误回归子；(c) 第五腿 μ 与"四腿复合正交"的宣称不符；(d) mu4 的 wq 分量甚至与本书内实际 wq40Q 腿 book（来自 ecm，过滤口径）的信号不一致。B 的科学问题被偷换。
- 次要叠加：prepare 起点 2010 → 2010 年 zm/zh52/on_mom 热身缺失，warmup 月 mu4 进一步退化（ipca_true 全历史无此问题）。
- 修法：mu4/zib 信号通道改用与 ipca_true 逐字相同的面板——`prepare(None,None,top_univ=3000)` + active 列过滤（FactorData 重组）；`signal_books`/容量/orth_book 执行仍可用 2010-2025 面板（signal_books 有 190 形成月冻结闸门，不能换全历史 d）。两面板串行、del+gc。修后 warmup 截断问题同时消失。加断言：mu4 形成月覆盖 ≥ ipca_true deploy_formations，且（可选）抽月比对 zwq 与生产 wq40Q 信号 z 的相关 ≈1。

## 2. P1（须修）

### P1-1 正交残差缺截距项（y−βx ≠ OLS 残差）
- `orth_ibes_capacity.py:134-135`：β 用去均值斜率（含截距回归的斜率），但残差写 `y - beta*x`，未减 α̂=ȳ−βx̄。真残差 = (y−ȳ)−β(x−x̄)。代码既非含截距残差也非过原点残差（过原点斜率应为 dot(x,y)/dot(x,x)）。
- 影响：`ipca_portfolio.py:63-71` tangency_ls 归一化 gross=1、**不美元中性**（Σw 一般≠0），μ 加截面常数 α̂ 会沿 Σ⁻¹1 方向改变权重（低 D 股倾斜+净敞口漂移）。zib 虽 z  scored，但 ok 子集（IBES 覆盖∩mu4 非缺）上 ȳ≠0、x̄≠0，α̂ 量级可达 ~0.05（相对残差 std~1 的 5%），非可忽略。
- 修法：`orth.loc[t, ok[ok].index] = (y - y.mean()) - beta * (x - x.mean())`。

### P1-2 go/no-go FAIL 不停车（违反预注册"否则停止并报告"）
- `orth_ibes_capacity.py:124-135`：gate_pass=False 仅打印，继续建 orth 变体并写 orth_summary。PREREG_extensions.md:19 明示 FAIL → 停止。
- 修法：`if not gate_pass: 写 gate 报告后 raise SystemExit / return`（或至少跳过 B 变体与 orth_summary 的绩效行）。

### P1-3 缺第二闸门统计量：IBES 腿收益 vs 四腿复合收益相关
- `orth_ibes_capacity.py:116-125` 只算信号截面相关。PREREG_extensions.md:18-19 要求"及 IBES腿收益与四腿复合收益相关"，同受 |ρ|<0.3 约束。
- 修法：用 ibes6_book 自然月 net（`ecm._natural_book_series`）与四腿复合收益（books4 按 W 或等权合成，口径披露）算 Pearson，并入 gate 判定与 orth_summary。

### P1-4 B 缺采纳闸门输入：配对 bootstrap CI + 早/晚分段
- `orth_ibes_capacity.py:166-180` 只报全窗 sharpe/cagr/mdd。PREREG_extensions.md:23 "闸门同A（CI/早/晚）"；A 的闸门=ΔSharpe CI>0 且早/晚同号（:15）。
- 修法：复用 `core_window_experiment.block_bootstrap`（seed20261209, 2000×12）orth vs base_new；分段用 H8 口径早 2015-02..2020-01 / 晚 2020-02..2025-11（与 `adopt_ibes6_baseline.py:108-116` 一致）；落盘 orth_bootstrap.csv / orth_segments.csv。

### P1-5 base_new 无对冻结采纳输出的复算闸门（数据漂移静默风险）
- `orth_ibes_capacity.py:167-179`：base_new 从头重建（ecm.build_legs + signal_books + PB 账本），结构与 H8 等价（见 §3 逐项 5），但**无任何断言**证明其等于已采纳 ibes6（sharpe 1.575050 / cagr 0.0638435 / mdd −0.0235487，`adoption_summary.csv`）。Data/ parquet 若自 2026-12-08/09 后更新，base_new 与 orth 对照将静默漂移。
- 修法：仿 `adopt_ibes6_baseline.py:87-104` gate——base_new {sharpe,cagr,mdd} 对 adoption_summary ibes6 ≤1e-6，且月度 total_net 对 `adoption_monthly_ibes6.csv` net ≤1e-10；不符即 raise。

### P1-6 盈亏平衡 alpha 口径 ≠ 预注册 3.4%/年（ breakeven AUM 高估 ~1.64×）
- `orth_ibes_capacity.py:208-216`：alpha_ann = cagr − rf_ann ≈ **4.394%**（抽查实算）；预注册 C（PREREG_extensions.md:29）"冲击成本吃掉 alpha（**3.4%/年**）"= FF6 定价 alpha（`adoption_ff6.csv` ibes6 lag5 alpha_annual_arith = **3.4277%**）。(4.394/3.4277)² ≈ 1.64 → breakeven AUM 系统性高估。另 cagr（几何）− rf 算术年化混口径。
- 修法：主口径用 FF6 NW5 alpha（读 adoption_ff6.csv 或重算），breakeven=(alpha_FF6/imp0)²；如同时报"总超额收益口径"（arith_excess_annual 4.25%）须双列标口径。√AUM 缩放推导本身正确（§3 逐项 6）。

### P1-7 C 交付缺口：参与率口径未标 AUM + 缺小盘 vs ibes6 对照 + 缺 AUM-Sharpe 曲线
- `orth_ibes_capacity.py:205,210-218`：part = trade_frac/ADV 是 **$1 AUM 下的参与率**（量纲 1/美元），mean/p95/max 直接报出未标 AUM，不可用作"参与率"结论；预注册 C（:26-30）要求成交名义（=AUM×权重）/ADV、报 mean/p95/max、**对照原小盘腿 vs ibes6 腿参与率/流动性**（采纳的成本真实性论据）、**AUM-冲击后 Sharpe 曲线关键点**。后两者完全缺失。
- 修法：(a) 在披露 AUM（如 $100M 与 breakeven）下报参与率 mean/p95/max；(b) 用 base5 小盘 book（ecm old_books["small"]）与 ibes6_book 同法算参与率对照表；(c) 报 AUM∈{10M,50M,100M,300M,1B,breakeven} 的冲击后 Sharpe（net 序列减 imp0·√AUM 月拖曳，口径披露）。

### P1-8 A 缺逐年分段（预注册 A "分段：…+ 逐年"）
- `blend_analysis.py:54-58`：seg 仅 早H8/晚H8/P1/P2/P3，无 year 循环。PREREG_extensions.md:11 明示逐年；`adopt_ibes6_baseline.py:123-126` 有先例。
- 修法：对每个 w 按 realized_month.year groupby 追加 seg_rows（sharpe/cagr/n）。

## 3. P2（建议修/披露）

- **P2-1** `blend_analysis.py:46` β=np.cov(p,mkt)[0,1]/np.var(mkt)：cov 默认 ddof=1、var 默认 ddof=0 → β  inflated ×130/129（抽查 w=0.1：0.1007 vs 0.0999）。仓库惯例 ddof=0（`benchmark.py:260`）。修：`np.var(mkt, ddof=1)` 或 cov ddof=0。
- **P2-2** `blend_analysis.py:72-74` joint_neg_mean 每 w 行携带全部 4 个 blend 列（跨行重复值），仅 month 标签不同，易误读。修：每行只留本 w 的 blend 列，或单行宽表。
- **P2-3** `blend_analysis.py:34-37` 读 adoption CSV 无 n==130/窗口 PeriodIndex 守卫（adopt 有 P0-1 修复先例）。修：加 `pd.PeriodIndex(per.values).equals(pd.period_range("2015-02","2025-11",freq="M"))` 断言（Index 对 Index，避 pandas3 Series.equals(Index) 陷阱）。
- **P2-4** `orth_ibes_capacity.py:118-124` cors 无零方差/NaN 守卫：mu4 退化月（暖机 2010 初全零）→ np.corrcoef NaN → mean_corr NaN → 伪 FAIL。修：跳过 std=0 月、过滤非有限 corr，并在输出报有效月数。
- **P2-5** `orth_ibes_capacity.py:149-159` 缺 ipca_true 的跨源宇宙包含断言（`ipca_true_experiment.py:476-482`：z_panel permno ⊆ 生产列）与形成日历断言（:473-475）。缺月/缺名时 reindex.fillna(0) 静默置 μ=0。修：移植两条断言。
- **P2-6** `orth_ibes_capacity.py:56-59,169-173` 缺 H8 级防御断言：W 列序==LEGS、预算和≤1、非 small 腿逐位不变（`research_ibes_small_replacement_h8.py:38-65` fixed_allocations）；exp.index==W.index；det.net≈led.ls_net（H8:166-174）。修：移植。
- **P2-7** `orth_ibes_capacity.py:203-205` ADV 缺失/≤0 的成交名静默跳过 → 冲击低估（恰是流动性差名）。仓库先例用中位数托底（`execution_capacity.py:240-242` ADV_MED_FALLBACK）。修：托底或至少报被跳过成交占比。
- **P2-8** `orth_ibes_capacity.py:9` docstring "一次CRSP加载"不实：实际 ≥7 次 parquet 读（ecm.build_legs 内 prepare+adjopen+alpha4 日频列；orth prepare+adjopen+alpha4；[5] vol/prc）。单进程串行+del/gc 正确性无碍，但 [5] `load_crsp` 无 start/end → 全历史长表+宽表 advw 峰值内存可观。修：[5] 加 start="2009-12-01"（覆盖 2015 前 20 日热身足够）；docstring 改"单进程串行多次列式读取"；可选复用 ecm diagnostics 减重复信号计算。
- **P2-9** `orth_ibes_capacity.py:90` `from sota_additions import iv3_weights` 未使用（sw 经 ecm._core_signal_weights）。删。

## 4. 逐项裁决（必查清单）

### blend_analysis.py
| # | 项 | 裁决 | 证据 |
|---|---|---|---|
| A1 | 资本闭合 port=(1-w)net+w*mkt；net/mkt/rf 语义 | **PASS** | :43-46；net=采纳 ibes6 total_net（抽查 sharpe 1.575050/cagr 6.38435% 与 adoption_summary 逐位一致）；mkt=FF mkt=mktrf+rf 总收益（`benchmark.py:4,34`，H8:190 写入）；rf=实现月 rf（p03.build_ledger:335-336）。单一本金加权，e=p−rf 正确。w=0.1 抽查 sharpe=1.7500 与已知点估一致 |
| A2 | block_bootstrap 参数序 | **PASS** | :51 `(e, net-rf, p, net)` → v=blend/b=pure；`core_window_experiment.py:81-100` ds=sharpe(v_ex)−sharpe(b_ex) 方向正确；seed20261209/2000×12 与预注册一致；配对同 idx |
| A3 | regress_ff6 expected_n 与 130 月 | **PASS** | :61 expected_n=len(p)=130；`ff6_fiveleg_exposure.py:132-144` WIN 2015-02..2025-12 掩码+dropna+连续月守卫；ff6_monthly 月末索引与 :37 idx 对齐；vintage 覆盖 2025-11 由 adoption_ff6.csv n=130 实证 |
| A4 | 危机月/同跌月逻辑 | **PASS** | :64-74 worst5=argsort(mkt)[:5]（抽查含 2020-03/2022-06/2022-09）；joint=(net<0)&(mkt<0)（抽查 9 月，mkt 均 −4.78% < net 均 −0.51% → 同跌月混合更差，条件性可检验）；报 blend vs pure 当月/均值。P2-2 展示冗余 |
| A5 | pandas3 Series.equals(Index) 陷阱 | **PASS（不存在）** | 全文无 .equals 调用；分段用 Period 比较布尔掩码（:57），FF6 用索引对齐，无陷阱面 |
| A6 | 预注册 A 覆盖 | **P1-8** | 缺逐年分段（:54-58）；其余（w 网格/指标/bootstrap/分段/FF6/危机）齐 |

### orth_ibes_capacity.py
| # | 项 | 裁决 | 证据 |
|---|---|---|---|
| B1 | build_legs/signal_books/rolling_alloc 复用 + W 冻结转移 | **PASS**（P2-6 防御缺） | :51-59；b4.leg_natural≡ecm._natural_book_series（b4:340-351 vs ecm:84-90，同 combined_net cost=0.001）→ l5≡H8:124；rolling_alloc 参数≡H8:125-126；130 月守卫 :56；W=assign(ibes=small).assign(small=0) ≡ H8 fixed_allocations replace（H8:42-46）；signal_books 含 PIT+190 月冻结计数闸门（H8:70-103） |
| B2 | mu4 ≡ ipca_true + 季度携带 | **P0-1** | 携带 loop :101-106 ≡ carry_quarterly（ipca_true:287-297）；composite :97 ≡ ipca_true:431-433；0.25 权重 :107 ≡ :467-468；zsmall/rank_band 列集不变（overnight_smallcap_leg:82-97 秩在 elig 内，微盘列秩>3000 不影响 band）；**但 w40 全截面秩列集漂移**（P0-1） |
| B3 | 残差公式 + go/no-go | **P1-1/P1-2/P1-3**（P2-4） | :134-135 缺截距；:124-125 FAIL 不停；缺收益相关闸门；截面 Pearson 逐形成月平均本身符合规格 |
| B4 | tangency_ls 工件键/D/Γ 切换 | **PASS**（P2-5 断言缺） | :139-147 键 (regime,formation) K5 过滤 ≡ ipca_true load_model_artifacts:148-171；regime ≤2014-12 warmup :151 ≡ ipca_true_model:605；B=Z@G NAMES 序 ≡ :57；D=raw.get(p,med)+isfinite→med+floor 0.0025 :157 ≡ risk_inputs:186-196 + D_FLOOR:68；covf 矩阵 getattr covf_ij ≡ :162；Γ 切换无前视（继承 ipca_true 已审设计）；tangency_ls(mu,B,covf,D) 序 ≡ ipca_portfolio:63 |
| B5 | B 对照仅 ipca book 不同 | **PASS**（P1-5 闸门缺） | :167-168 use={**books4,"ibes":ibes6_book,"ipca":ipca_book}，循环仅换 ipca_book；W/COST/cfg/rf_m/mcap/univ 共享；base_new 结构 ≡ H8 replace_small_ibes6 账本链（H8:163-174），但无对冻结采纳的复算断言 |
| B6 | C 容量公式 | **PASS 推导 / P1-6/P1-7 口径与交付** | trade=\|cur−prev\| :201（目标差，预注册定义，忽略漂移须披露）；part=trade/ADV20 :205（$1 AUM）；imp=trade_frac·c·√part/1e4 :213；imp0=月度和均值×12 :214；**√AUM 推导正确**：part(A)=A·trade/ADV → imp(A)=√A·imp(1) → breakeven A=(alpha/imp0)² :216；ADV20=rolling(20,min10).median(vol·\|prc\|) :185-187 ≡ 仓库 dollarvol 约定（factors:63）与预注册 20 日；index_future 对冲名因 ADV NaN 自动排除（:203-205，无害）；alpha 口径 P1-6；参与率报告/对照/曲线 P1-7 |
| B7 | 一次加载/内存/gc | **P2-8** | 单进程串行 ✓；del+gc 关键节点齐（:60-61,70,76,87,113-114,188-189）；但 ≥7 次 CRSP 读、[5] 无界全历史加载、docstring 宣称不实 |
| B8 | import 副作用 | **PASS** | research_ibes_small_replacement_h8（ROOT，:14-30）及其链 b4/c1/p01/p03/benchmark/research_ibes_fiveleg_ablation/research_ibes_insider_h7/research_ibes_alpha/research_new_data_alpha 模块级仅常量/函数定义（逐文件扫描无模块级 prepare/load_crsp/read_parquet）；ipca_true_model/ipca_portfolio/exp_combo_methods 同；CRSP 仅在 main() 内加载；H8DIR 无同名 shadow（仅 verify_h10_fpi_outputs.py） |

## 5. 数值抽查（只读，小 CSV）

输入 `adoption_monthly_ibes6.csv`（130 行，2015-02..2025-11）：
- pure sharpe=1.575050、cagr=0.0638435 → 与 adoption_summary ibes6 逐位一致（net 语义证实）。
- w=0.10：sharpe=1.7500 / cagr=7.24% / β(ddof0)=0.0999；w=0.20：1.5446；w=0.30：1.3222。
- β ddof1 vs ddof0：0.1007 vs 0.0999（P2-1 实证，×130/129）。
- 同跌月 9 个；mean mkt=−4.775% vs mean net=−0.507% → 同跌月混合更差（预注册条件性检验方向成立）。
- 市场最差 5 月：2020-03/2022-04/2018-12/2022-09/2022-06。
- alpha_ann（脚本口径 cagr−算术 rf）=4.394%；rf_ann=1.991%；FF6 NW5 alpha=3.4277%（adoption_ff6.csv）→ P1-6 实证（breakeven 高估 (4.394/3.4277)²≈1.64×）。

## 6. 修复顺序建议

1. P0-1（mu4 面板口径）→ 2. P1-1（残差截距）→ 3. P1-2/P1-3（闸门停车+收益相关）→ 4. P1-5（base_new 复算闸门）→ 5. P1-4（B bootstrap/分段）→ 6. P1-6/P1-7（C 口径与交付）→ 7. P1-8（A 逐年）→ 8. P2 批量。
修后独立复审（含规格 vs 原始代码闸门）→ 轻量测试 → 串行全量 → 落盘独立复算。已做回测不重跑纪律不变；A 仍从落盘月度复算。