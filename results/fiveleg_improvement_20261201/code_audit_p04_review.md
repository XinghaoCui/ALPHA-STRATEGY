# P0-4 独立代码审查复核（code_audit_p04_review.md）

审查者：独立子智能体（未参与编写）。日期：2026-12-01。HEAD：7563246（与审查包一致）。
对象：`results/fiveleg_improvement_20261201/p04_attribution.py`（1040 行）+ `test_p04.py`（421 行）+ `code_audit_p04.md`（164 行）。
参照（只读核实）：`exp_combo_methods.py:126-268`（build_leg_variants/build_legs）、`holdings_ledger.py`（Month:8 / scaled_core:177 / combined_net:206 / target_book:54）、`p01_baseline.py`（align_realized:85 / stats_block:165 / sharpe_excess:121）、`factors.py`（prepare:52 / raw_momentum:116）、`characteristics_alpha3.py`（EXPECT_SIGN:55 / qmj_safety:300 / all_chars_alpha3:321）、`factor_fundamentals_ext.py:61`（load_industry_map）、`fiveleg_variant_utils.py:19`（decile_target）、`data_loader.py:204`（load_comp）。协议：`PRE_REGISTRATION.md` §3 P0-4 / §1 / §6 / §8 / §9 / §11。

## 0. 总裁决

**通过（PASS），可跑全量。未发现 P0 / P1。** 发现 7 项 P2（记录后可跑，预注册 §6"P2 记录后可跑"），均为文档措辞 / 测试覆盖 / 健壮性一致性，不影响归因正确性、不引入前视、不混用口径。

实测验证（本次独立复跑，非转述审查包）：
- `py -3.14 -B -m py_compile p04_attribution.py test_p04.py` → **0**。
- `py -3.14 -B test_p04.py` → **0，Ran 36 tests OK**（原生 GBK 与 UTF-8 均 0）。
- `py -3.14 -B p04_attribution.py --dry-run --outdir <临时隔离目录>` → **0，ALL PASS**（原生 GBK 与 UTF-8 均 0；未触碰正式产物 / 未用 --force）。
- **独立合成探针 56 项全 PASS**（`C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\probe_p04_review.py`，含 statsmodels 独立复核 OLS/Newey-West、手算 LOO/多空/scaled_core、未来扰动、同时钟净额化、单连接聚类证伪）。
- `git diff --stat HEAD -- exp_combo_methods.py holdings_ledger.py factors.py characteristics_alpha3.py factor_fundamentals_ext.py fiveleg_variant_utils.py data_loader.py` → **空**；`git diff --check` → 干净；生产零改动属实。

## 1. 逐项审查（file:line + 判定）

### 重点 1 — leave-one-out 两版（renorm / freeze）：**正确，无 P0/P1**
- `loo_weights`（p04:168-184）：renorm = `W2[drop]=0; rs=W2.sum(axis=1)(skipna); W2.div(rs.where(rs>0))`，其余腿归一到和 1；freeze = 仅 `W2[drop]=0`，其余原值不变。`W2.mask(W.isna(), np.nan)`（p04:183）保持热身期 / 缺腿 NaN 掩码，被剔腿不得在无效行由 NaN 变 0。
- **与生产逐一移除一致（独立证实）**：`exp_combo_methods.main:450-454` 用 `w=b[others]/b[others].sum()`。探针 P1：固定权重下 p04 renorm 权重 == 生产 renorm 权重（atol 1e-12），且 `combined_net(被剔列=0)` == `combined_net(删除该列)`，**maxdiff=0.00e+00**（两腿均验）。combined_net:218 `if w==0: continue` 保证置 0 与删列等价。
- renorm 和=1 / freeze 原 iv 不变 / freeze 和<1 / 热身 NaN 保持：探针 P2 全 PASS（独立于单元测试）。
- Δ 定义（p04:205-209）：ΔSharpe/ΔCAGR = full − loo（正=该腿有边际价值）；ΔMDD = base_mdd − loo_mdd（MDD 为负，Δ>0=剔腿后回撤更深=该腿减轻回撤），符号约定与 docstring:191 一致。探针 P3 独立复算 Δ=full−loo 逐行吻合。
- **两版 ΔSharpe 可异号——如实披露且属实**：dryrun_p04/leave_one_out.csv 腿 A renorm ΔSharpe=−0.0704 vs freeze=+0.1620（**异号**）；腿 B renorm=+0.0369 vs freeze=+0.2341。审查包 §9.1"两者 ΔSharpe 可异号（玩具即如此）"属实。探针 P3 独立重现。
- 手算 t1 封闭形式（toy_hand_loo_t1:675-686）独立复核：full=0.019 / dropB_renorm=0.029 / dropB_freeze=0.0145 / dropA_renorm=0.009 / dropA_freeze=0.0045，探针逐项 atol 1e-12 吻合（gross .03/.01、vol 1.0/.5、10bp 边界费手算一致）。
- **主口径裁决建议见 §2。**

### 重点 2 — 多空拆分：**正确，无 P0/P1**
- `month_long_short`（p04:262-287）：c_i=end_value_i−target_i；target>0→long，target<0→short，`index_future`→hedge 单列，target==0 且 end≠0 按 end 符号归类。恒等式 long+short+hedge=total 由构造成立（每 key 恰入一桶）。
- 探针 P4（独立构造含 hedge + carry≠0 + target==0 carried 键）：long=0.04（含 carried_long）、short=0.0（含 carried_short −0.01）、hedge=−0.01、total 恒等；**Σ(end−target)=gross=0.030000**（单目标月、carry≠0 仍成立，因 gross=nav−1+paid+boundary_cost=主段+carry，费用对现金收取不入 positions，holdings_ledger:146）。
- 探针 P5（scaled_core:177 合成）：hedge_contrib=hedge×market=−0.0096（含期货边界 carry），total=scaled gross=0.0144，long=lev×raw long。core 期货对冲分离正确。
- `per_stock_contrib`（p04:290-309）默认排除 index_future；跨腿按 permno 聚合 w×(end−target)。探针 P12：含 hedge 腿时分组和=逐股总贡献（**不含 hedge**）0.060000，hedge 不入组。
- `long_short_attribution`（p04:312-345）PORT=Σw×leg（naive 加权），附 combined_net 与 `recon_gap_informational=total_contrib−combined_net`（信息项，不抹平）。单元测试 test_recon_gap（test_p04:215-222）首月 gap=0.001 边界费手算验证。
- 空头符号（test_p04:174-185）：股涨→空头亏（−0.02）、股跌→空头盈（+0.02），独立手算吻合。

### 重点 3 — 风格归因：**正确，无 P0/P1**
- `style_regression`（p04:424-467）：OLS 含截距 alpha，报 β/alpha(月)/alpha_annual_arith(×12)/R²/条件数/OLS t/Newey-West t。
- **statsmodels 独立复核（探针 P6，n=60 三因子含噪声）**：β/alpha/R²/OLS t 与 `sm.OLS` 吻合（atol 1e-9/1e-7）；**Newey-West t 与 `sm.OLS(cov_type='HAC', maxlags=6, use_correction=False)` 吻合 maxdiff=2.77e-13**；`_nw_cov`（p04:411-421）协方差矩阵与 statsmodels cov_params atol 1e-12 吻合。Bartlett 核 w=1−l/(lag+1)、Γ0+Σw(Γ_l+Γ_l')、pinv 防奇异——数学正确。NW 无小样本校正（标准做法），OLS se 用 dof=n−k。
- **mom 与 umd 共线提示——如实标注**：docstring:50-51、config style_collinearity_note（p04:1009-1011）、审查包 §4.4/§9.6。完全共线 pinv 不崩 + 条件数>1e6（test_p04:251-260，探针 P15 独立重现）。
- **qual=qmj_safety RESTATED 限制——如实标注**：characteristics_alpha3.qmj_safety:300 用 `_lev`（fundamental_chars_alpha3:80 dltt/at，load_comp→comp_funda RESTATED，AGENT.md:54 确认）+ `_beta`（CRSP 日频）。审查包 §5/§9.5 + config data.char_factors（p04:1003）明确"RESTATED 非严格 as-reported PIT、与生产 IPCA 同源同风险、不引入新前视"。EXPECT_SIGN 核实：low_vol=−1、qmj_safety=+1、amihud=+1（characteristics_alpha3:55-59），信号方向与 docstring 一致。lowvol/liq/mom 纯 CRSP 日频无 RESTATED 问题。
- **风格因子 cost=0 纯基准——如实标注**：build_char_factor_nets:384 `target_book(...,0.0,...)`、leg_natural(cost=0.0)；docstring:57-58、审查包 §5/§9.4"纯因子溢价基准，非可交易腿，与 FF 理论因子同口径"。
- **contemporaneous 对齐无前视（探针 P7 独立证实）**：style_factor_frame:392-408 FF 取实现月日历收益、特征因子取形成月 net（P&L 实现于 label+1），逐行配对。monkeypatch 合成 char nets + 合成 FF：输出索引=实现月、char 行==形成月行、FF 行==实现月日历 FF；**扰动末实现月 FF/char → 过去行逐位不变**。
- y=组合实现月超额（已扣 rf），因子零投资/超额（mktrf 已 market−rf），**不重复扣 rf**（审查包 §3，探针 P14 excess=net−realized rf 吻合）。
- 玩具 t~6.7e14（探针 P15）：R²=1 退化（resid~1e-17→se~0→t 极大），**数学正确非 bug**，审查包 §8 已披露。

### 重点 4 — 行业/市值分组：**正确，无 P0/P1**
- **as-of SIC2 PIT**：load_industry_map（factor_fundamentals_ext:61-87）`searchsorted(starts,t,'right')−1` 取 secinfostartdt≤t 最新分类，历史重分类不回填。group_attribution:494/503 用之。
- **市值三分位**：cap_bucket（p04:470-480）universe 内 quantile[1/3,2/3]，small≤q1<mid≤q2<large。探针 P8：60 只→20/20/20，small=最小、large=最大。
- **PIT 澄清（非缺陷）**：d.mcap 为形成日收盘市值（factors.prepare:62 无 shift），决策收盘已知，相对实现月滞后；与生产 universe/cap 权重同口径（prepare:74-77、_targets）。docstring"当月滞后市值"指相对实现月滞后，**非 prepare 内 shift(1)，无前视**。措辞易误读，建议 clarify（见 P2 澄清）。
- **分组贡献和=总逐股贡献（不含 hedge）**：探针 P12 行业/市值组和均=0.060000=逐股总贡献；缺失行业→UNKNOWN（test_p04:366-376）。share_of_total 按 group_type 归一（p04:520）。

### 重点 5 — 最差月逐股逐腿：**正确，recon_gap 信息项如实报告（P2-4 建议补列）**
- worst_months（p04:528-589）：按组合 net 取最差 n 月；PORT contrib=combined_net（探针 P16：PORT=−0.035012==combined net，naive 腿和=−0.035007，gap=−0.000005）；腿 contrib=w×leg_natural_net（naive 加权）；long/short/hedge/stock 为 gross 口径（end−target 含 carry）。top n 正+负贡献股去重（seen），含行业/市值档。
- gross 与 combined_net 差作信息项不抹平：docstring:533-534 声明"与 combined 差为净额化/费用/carry，信息项"。**但 worst_months.csv 无显式 recon_gap 列**（long_short_attr.csv:344 有）→ P2-4。

### 重点 6 — 腿相关矩阵：**对称/对角 1 正确；聚类为单连接（P2-1 docstring 误标）**
- leg_correlation（p04:595-635）：Pearson 对称、对角 1（探针 P9 + test_p04:270-276）；|ρ|>0.70 标记重复风险预算；union-find 超阈值腿对合并。
- **证伪 docstring"average-linkage 近似"（p04:599）**：探针构造 AB=0.804、BC=0.818、AC=0.315 → 聚类=[A,B,C]（AC<0.7 仍经 B 传递合并）；average-linkage {A,B} vs C=(0.315+0.818)/2=0.567<0.7 本不应合并。**实为单连接（阈值图连通分量），非 average-linkage**。审查包 §4.6"union-find 贪心聚类"准确，仅代码 docstring 误标 → P2-1。单连接链式效应（一腿可经单一高相关伙伴入簇而与其他成员低相关）宜加注。

### 重点 7 — add-one 顺序依赖：**如实标注，无 P0/P1**
- add_one（p04:228-256）canonical LEGS 顺序（core→small→wq40Q→neissQ→ipca），Δ=step_k−step_{k−1}，首步 Δ=NaN，单腿基线亦报。order 可覆盖（test_p04:132-136）。
- 顺序依赖 + 未做 Shapley/全排列：docstring:24/232、审查包 §4.2/§9.2、config loo_weight_assumption.add_one（p04:770）均如实标注。add_one_weights 含腿 renorm（单腿→1，全腿==原 W，test_p04:110-119）。
- **P2-3**：add_one_weights（p04:217-225）缺 loo_weights:183 的 `mask(W.isna())`，被剔腿 NaN→0 不恢复（探针 P10 证实偏 NaN 行行为不对称）；生产 W 行均匀（rolling_alloc 于 dropna 后 l5）无影响。

### 重点 8 — PIT/未来扰动：**正确，36 例覆盖，非空真**
- 未来扰动不变过去（test_p04:304-340 三例 + dry-run）：扰动末月 A→过去多空逐位不变；扰动末月 B→过去逐股不变；扰动末月 W→过去 loo/add_one 权重行不变。探针 P17 额外扰动**中间未来月（第 3 月）**→第 1-2 月逐股不变；P7 扰动末实现月风格因子→过去行不变。
- month_long_short/per_stock_contrib 只读当月 book；combined_net carry 来自上月（无未来）；权重逐行变换。**结构性 PIT**。
- **非空真**：手算封闭形式（LOO t1 五值、多空 t1、β 1.5/−0.8/alpha .005、Pearson ρ=1）为独立硬证据；恒等式/对称在 PORT 聚合层与逐股交叉路径验证（非仅腿层重言）；renorm≠freeze 变异防护（test_p04:73-80）。探针 P1-P18 独立复核全 PASS。
- 36 例覆盖逐类核实（探针 P19 unittest discovery）：LeaveOneOut 7 / AddOne 4 / LongShort **7** / StyleRegression 5 / Correlation 4 / FuturePerturbation 3 / GroupAttribution 3 / WorstMonths 1 / WindowMask 2 = **36**。审查包 §8 表"TestLongShort(8)"误（表合计 37≠36）→ P2-2。

### 重点 9 — 测试质量：**手算独立复核成立**
- LOO/多空/风格 β/相关手算均经独立探针复核（P1/P4/P5/P6/P9/P15）。leg_natural==生产 _natural_book_series（探针 P18，atol 1e-12）。标准夏普 ddof=1 独立手算吻合（P14）。window_mask 131 含末 December、剔 2015-01/2026-01（P13）。rf 实现月=label+1（P14）。

## 2. LOO 主口径裁决建议

**建议 renorm 为主口径，freeze 为并列补充诊断（与代码默认 / 审查包默认一致，本审查者认同）。** 理由：

1. **与生产一致**：exp_combo_methods.main:450-454 逐一移除即 renorm（b[others]/b[others].sum()）；探针 P1 证实 p04 renorm 与生产公式及 combined_net 完全等价（maxdiff 0.0）。
2. **与已采纳基线一致**：已采纳基线为 rolling iv 风险平价、权重和=1（满仓）。"该腿是否配得上 iv 配比中的一席"的正确反事实 = 同一 iv 规则剔腿后重归一（iv 规则本就会归一）= renorm，隔离**构成/分散边际价值**（预注册 §8"留一腿与组合边际优先"之本意）。freeze 令现金闲置，回答的是另一个（去杠杆）问题。
3. **freeze ΔSharpe 被去杠杆 + 过渡口径现金不计 rf 混淆**：玩具中 freeze ΔSharpe 对两腿均比 renorm 更正（A +0.162 vs −0.070；B +0.234 vs +0.037），A 异号。在 P0-3 总资本现金账本（闲置现金获 rf）落地前，freeze 无法干净隔离该腿纯边际价值。freeze 隐式现金不计 rf 属过渡口径已知限制（p04:39、审查包 §4.1/§9.1 已披露），与 full/renorm 同口径，**非重复扣 rf/混用口径**，不构成 P1。
4. **执行要求**：两版继续并报（已做）；异号如实披露（已做）；**不得单用 freeze 判定某腿边际价值**；解读"某腿边际价值"以 renorm 为准，freeze 仅作去杠杆对照并待 P0-3 现金账本后再评。

## 3. P2 清单（记录后可跑，不阻止）

| 编号 | 位置 | 问题 | 建议 |
|---|---|---|---|
| P2-1 | p04:599 docstring | "average-linkage 近似"误标；实为单连接（union-find 连通分量）。探针证伪：AB .804/BC .818/AC .315→全合并，average 本不应合并 C | 改"single-linkage（union-find 超阈值连通分量）"，加链式效应注（一腿可经单一高相关伙伴入簇）。审查包 §4.6 已准确 |
| P2-2 | code_audit_p04.md:121 | 表"TestLongShort(8)"，实际 7（表合计 37≠标题/实际 36） | 改 7 |
| P2-3 | p04:217-225 add_one_weights | 缺 loo_weights:183 的 mask(W.isna())，被剔腿 NaN→0 不恢复（探针 P10 不对称）。生产 W 行均匀无影响 | 补同款 mask 求对称/防未来偏 NaN 行；非阻断 |
| P2-4 | p04:528-589 worst_months.csv | 无显式 recon_gap 列；PORT/腿 contrib 为 net 口径而 long/short/hedge/stock 为 gross 口径混表（docstring/审查包 §4.5 已声明信息项） | 补 recon_gap_informational 列或口径标注列，防读者误加总腿/股 contrib 到 PORT |
| P2-5 | toy_books_attr:641 / test_p04:215 | 玩具 A=close/B=open 异时钟异名，recon_gap 仅=边界费 0.001，**未演练同时钟跨腿净额化**（探针 P11 同时钟重叠 permno→gap 0.0001≠0.001）。p04 报告正确，净额化正确性由 p01._combined_recon 上游闸门覆盖 | 增同时钟重叠股玩具例展示 recon_gap 净额化分量；覆盖性建议 |
| P2-6 | p04:490 group_attribution | 硬编码 COST（无 cost 形参），而 evaluate_portfolio/worst_months/long_short_attribution 接受 cost。生产恒 COST，无影响 | 加 cost 形参求一致；美观项 |
| P2-7 | p04:945 run_full | legs_all 赋值后未用（leg_nets 经 leg_natural_frame 重算）；错过免费对账。探针 P18 已证 leg_natural==生产，值一致 | 可加 assert leg_nets==legs_all[LEGS] 作冗余对账；建议项 |

**澄清（非缺陷）**：
- cap_bucket"当月滞后市值"= 形成日收盘市值（决策已知，相对实现月滞后），与生产 universe/cap 同口径，非 prepare 内 shift(1)，无前视。建议措辞 clarify"形成日收盘市值（相对实现月滞后）"。
- 玩具风格 t~6.7e14 = R²=1 退化（非 bug，审查包 §8 已披露）。
- NW 无小样本校正 = 标准 Newey-West（与 statsmodels use_correction=False 吻合 2.8e-13）。

## 4. 预注册 §6 最低闸门复核

| 闸门 | 复核结论 |
|---|---|
| 编译导入小样本 dry run | ✅ compile 0 / test 36 OK / dry-run ALL PASS（GBK+UTF-8 均 0，独立复跑） |
| 手算玩具持仓 | ✅ LOO t1 五值 / 多空 t1 / scaled_core / β / Pearson 独立探针复核 |
| 索引对齐 | ✅ 实现月 rf/因子 contemporaneous（P7/P14）；逐股 permno 聚合；window_mask Period 131（P13） |
| 未来扰动不变过去 | ✅ 多空/逐股/权重/风格因子（test 3 例 + 探针 P7/P17 中间未来月） |
| 植入同日成交/未来标签必抓 | N/A（p04 不构造信号/账本）；等价变异=未来扰动+符号手算+renorm≠freeze ✅ |
| label_realized_at≤decision_time | ✅ 复用生产 book（p01/p02 已闸门）；归因只读已实现 Month |
| 收盘后信号下一可交易时点 | ✅ 风格因子 next_close（target_book）；腿 book 生产时点安全 |
| 退市拆股分红停牌缺失开盘成交失败 | ✅ 复用生产 target_book/combined_net（p01 对账覆盖），p04 不新建成交 |
| 末完整期不年化成整月 | ✅ window_mask 131；n≠131 warn（p04:955-956） |
| 现金对冲融资借券费用逐项对账 | 部分：hedge 单列✅；交易费 recon_gap 信息项✅；融资/借券/现金 rf 属 P0-3（纯多空口径不重复实现，已披露） |
| git diff --check + 回归 | ✅ diff --check 干净；生产零改动（独立 git 核实）；36 测试 OK |

## 5. 全量运行前置条件（预注册 §6/§9）

1. **串行**：不得与其他全量 CRSP/IPCA/Compustat 面板任务并行（防 OOM/输出覆盖）。run_full 内 prepare 复用一次（build_legs 内部 prepare 与本脚本 step5 prepare 顺序执行，del+gc 已做）。
2. **输出保护**：正式产物名（leave_one_out.csv 等 7 CSV + p04_config.json）当前不存在于主目录（仅 dryrun_p04/），_guard_outputs（p04:736-742）未核验不覆盖；**不得对未核验旧产物用 --force**。
3. **落盘后独立验收**：全量落盘后派独立子智能体 result_audit（预注册 §6），复核 n_win=131、基准指标与 p01 baseline_stats 一致、recon_gap 信息项、风格条件数/共线、聚类标记。
4. P2 建议（尤其 P2-1/P2-2 文档订正、P2-3/P2-4/P2-5 健壮性/覆盖）可与全量并行或随后处理，**均不阻断全量**。

## 6. 结论

8 项审查重点 + 测试质量逐项核实：**LOO 两版正确且与生产逐一移除等价（maxdiff 0.0）、异号如实披露；多空恒等式/hedge 分离/carry 口径正确；风格 β/alpha/R²/OLS t/Newey-West t 经 statsmodels 独立复核（NW maxdiff 2.8e-13）、contemporaneous 无前视、mom~umd 共线与 qual RESTATED 与 cost=0 均如实标注；行业 as-of SIC2 PIT/市值三分位/分组和=总（不含 hedge）正确；最差月 gross 与 combined_net 差作信息项不抹平；相关矩阵对称、聚类实为单连接（docstring 误标 P2-1）；add-one 顺序依赖如实标注；未来扰动不变过去归因（36 例非空真，手算独立复核成立）。** 未发现未来函数、标签穿越、错误成交时点、rf 重复扣减、训练测试污染、部分期年化、维度错位等任何 P0/P1。

**裁决：通过，可跑全量（串行 + 输出保护 + 落盘后独立验收）。LOO 主口径建议 renorm（freeze 并列补充，待 P0-3 现金账本后再评纯边际）。** 7 项 P2 记录后可跑。