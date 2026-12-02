# C1 资本效率实验 —— 独立结果验收报告

- 验收对象：`results/fiveleg_improvement_20261201/` 下 C1 落盘结果（`c1_subsets.csv` / `c1_monthly.csv` / `c1_bootstrap.csv` / `c1_borrow_sensitivity.csv` / `c1_leg_borrow.csv` / `c1_subperiod.csv` / `c1_borrow_saving.csv` / `c1_config.json`）
- 只读核实代码：`c1_capital_efficient.py`、`p03_capital_ledger.py`、`p01_baseline.py`、`factors.py prepare`、`b4_quality_core.py`、`exp_combo_methods.py`（build_legs/rolling_alloc）、`data_loader.py`
- 验收方式：**只读**。子智能体下派工具不可用（不能嵌套），按预案在主上下文自审 + 独立复算脚本。脚本与中间产物置于临时目录 `C:\Users\21696\AppData\Local\Temp\alphalab_audit_verify\`（`verify_c1.py` / `diag_fallback.py` / `c1_verify_out.json` / `c1_fallback_data.json`），**未修改任何项目代码或结果文件**。本报告是唯一写入项目的文件。
- 复算口径独立重写（不 import 项目模块）：Sharpe=√12·mean(e)/std(e,ddof=1)；total CAGR=∏(1+r)^(12/n)−1；geo_excess(ratio)=(∏(1+port)/∏(1+rf))^(12/n)−1；geo_excess(compound)=∏(1+e)^(12/n)−1；vol_annual=std(total,ddof=1)·√12；MDD 含起始净值1；CVaR=≤q分位尾部均值。主窗=实现月 2015-02..2025-12（131月）。
- 验收日期：2026-12-02

## 总裁决

**通过（PASS）。P0=0，P1=0，P2=5（均为文档/透明度/命名建议，不阻断）。**

全部硬闸门与关键指标独立复算与主表吻合到浮点精度（最大差 ~1.2e-14）；配对圆块自助 CI 逐位可复现（~1e-15）且确为配对；子期不一致属实；借券节省 0.149pp/年精确；**wq40Q/neissQ fallback 经结构+数据双重诊断为真实数据现象（季频 carry + 退市/停牌），非 BUG**；无未来函数；口径分离正确；no_small「不可采纳/时段依赖候选」裁决成立、诚实。未发现把点估帕累托冒充显著/稳健之处。

## 一、独立复算 vs 主表对照（关键指标）

| 项 | 主表/落盘值 | 独立复算值 | 绝对差 | 结论 |
|---|---|---|---|---|
| 闸门 base5 统一mix PB Sharpe | 1.3662483821428273 | p03_pb账本 1.3662483821428353 / 从c1+p03 S重构 1.3662483821428162 | 8.0e-15 / 1.1e-14 | ✓ |
| P04 LOO NONE(full) / c1_subsets base5 uniform | 1.3662483821428273 | 同值（逐位） | 0 | ✓ |
| uniform borrow_fee == S·0.98·170bp/12 | — | 逐月成立 | 9.95e-17 | ✓ |
| 桥接 total_net_measured == total_net_uniform − Δborrow_fee | — | 131月逐月成立 | 1.04e-16 | ✓ |
| base5 实测PB Sharpe | 1.3034471086716481 | 1.3034471087 | 9.99e-15 | ✓ |
| no_small 实测PB Sharpe | 1.485959781825029 | 1.4859597818 | 9.77e-15 | ✓ |
| no_small ΔSharpe(实测PB) | +0.18251267315338082 | +0.18251267315338082 | 0 | ✓ |
| no_small 实测PB CAGR / MDD / worst_month | 6.2788% / −2.0475% / −1.9185% | 同值 | <1e-14 | ✓ |
| no_neiss / no_small_no_neiss / core_ipca 实测Sharpe | 1.39384 / 1.41165 / 1.21945 | 同值 | ≤1.2e-14 | ✓ |
| 自助 no_small ΔSharpe CI | [−0.091686, +0.439707] sig=False | [−0.091686, +0.439707] sig=False | 4.5e-15 | ✓ |
| 自助 no_neiss / nsnn / core_ipca CI | 全含0 sig=False | 逐位复现 | ≤5.3e-15 | ✓ |
| 子期 early ΔSharpe | −0.16801452920896365 | −0.168015 | 5.6e-17 | ✓ |
| 子期 late ΔSharpe | +0.3688658469369297 | +0.368866 | 0 | ✓ |
| 借券节省 annual_borrow_saving | 0.0014892037686448766 (0.1489pp) | 0.0014892038 | 0 | ✓ |
| 隐含加权借券率均值（c1 borrow_fee ÷ p03 S） | config mean_mix 推导 203.894bp | 203.89bp（min180.49/max216.32） | ~0.004 | ✓ |

**复算最大差异 ~1.2e-14（浮点舍入），无实质偏差。** 额外强交叉验证：c1_monthly 逐月 borrow_fee 经 p03_pb short_notional 反推的加权借券率均值 203.89bp，与 config `mean_mix_small=0.40011/mean_mix_large=0.26127`（mid=0.33862）按 50/150/350bp 推导的 203.894bp 线性吻合——把 monthly 借券费、p03 空头名义、config mix 均值三者独立 tying 一致。

## 二、逐项结论

### 1. 闸门（base5 统一mix PB 复现 P04）—— 通过
c1_monthly 仅落 measured/PB 行，uniform 未落 monthly。改用两条独立路径：(a) 直接对 `p03_pb/p03_ledger_monthly.csv`（统一170bp账本）主窗 excess_total 复算 Sharpe=1.3662483821428353；(b) 从 c1_monthly measured excess + p03 short_notional 重构 uniform excess（total_net_measured + borrow_fee_measured − S·0.98·170bp/12）复算 Sharpe=1.3662483821428162。两者与参考常数 1.3662483821428273 差 ≤1.1e-14，且与 P04 `leave_one_out.csv` NONE(full)、c1_subsets base5/uniform/PB 逐位一致。config `checks.base5_uniform_PB_vs_P04_diff=0.0`、n_window=131 属实。**闸门精确复现。**

### 2. 实测 mix 复算 —— 通过
5 子集 measured/PB 的 Sharpe/CAGR/vol/MDD/CVaR95/99/worst_month/geo_excess 全部从 c1_monthly 独立复算，与 c1_subsets 吻合 ≤1.2e-14。base5 1.3662→1.3034（实测mix更高小盘借券拉低夏普，证实统一mix低估借券费）；no_small 1.4860、ΔSharpe=+0.18251267315338082 精确。点估帕累托属实：no_small 相对 base5 Sharpe↑、CAGR 6.0424%→6.2788%(+0.236pp)、MDD −3.74%→−2.05%、worst_month/CVaR 均改善。实测Δ(+0.1825)>统一Δ(+0.1567)，与「small 腿小盘借券贵、实测mix强化 drop-small」一致。

### 3. 自助 CI 可复现 + 配对确认 —— 通过
独立实现配对圆块自助（default_rng(20261202)，每 rep 抽 ceil(131/12)=11 个起点、模131圆块拼至131、同期重采样 a/b），4 子集 ΔSharpe/ΔCAGR 95% CI 与 c1_bootstrap 逐位吻合（≤5.3e-15），sig 全 False。no_small CI[−0.0917,+0.4397] 含0。**配对确认**：非配对对照 CI[−0.9095,+1.2556] 宽度 2.165，配对宽度 0.531，窄 4.07×——证同期重采样正确实现且必要（保跨序列相关）。点估用全样本（非自助均值），CI 跨零诚实标 sig=False。

### 4. 子期不一致核验 —— 通过（裁决关键依据属实）
独立复算：early2015-2019（n=59）ΔSharpe=−0.168015（反伤）、late2020-2025（n=72）Δ=+0.368866；third1 −0.046143 / third2 +0.372702 / third3 +0.161944；full +0.182513。与 c1_subperiod 吻合 ≤8.3e-17。滚动36月 ΔSharpe>0 占比 0.8333、中位 +0.1786（n=96）。**「全样本改善由晚段驱动、早段反伤」属实**：早段（2015-2019）剔 small 反而伤夏普，改善集中 2020 后。这是 no_small 不可采纳的核心证据，独立确认。

### 5. 借券机制量化 —— 通过（归因方向正确，数值略需更新）
借券节省复算精确：base5 1.1510%/年 → no_small 1.0021%/年，节省 0.1489pp/年。ΔSharpe 分解（用 excess 口径）：
- 总 Δ=+0.18251 = 均值效应 +0.07793 + 波动效应 +0.10458。
- **借券费贡献 ≈ saving/vol_excess(no_small) = +0.0536**（用 base5 vol 则 +0.0496）；占 Δ 约 29%。
- **非借券（风险/收益重构）≈ +0.1289**（占 71%），其中波动效应 +0.1046 为主导——剔 small 使组合月波动 σ 0.008662→0.008019（−7.4%），机械抬升 Sharpe；另有非借券均值增益 +0.0243。
- 日志声称「~+0.04 借券 / ~+0.14 风险」：**方向正确**（借券少数、风险重构多数），但数值略低估借券份额（实为 ~0.054）、略高估风险份额（实为 ~0.129）。建议更新为 ~0.05/~0.13。不影响「机制非纯借券」结论。
- 借券敏感性内部一致：350bp 行与主表 measured 逐位相同（diff 0）；150/350/550bp → Δ +0.1655/+0.1825/+0.1995 单调增，即使 small 档降至 150bp（=mid 档）Δ 仍 +0.166>0。**改善非 350bp 假设产物，稳健。**

### 6. wq40Q/neissQ fallback 核查（重点）—— 非 BUG，真实数据现象
**结构诊断（决定性）**：主窗 131 形成月中，季末形成月（month%3==0）=43，carry 月=88。wq40Q/neissQ `n_out_univ_months=88` **与 carry 月数精确吻合**。机制：wq40Q/neissQ 仅在季末月用 `signal.where(d.univ)` 形成目标（宇宙掩码→形成月 0 漂出），随后 2 个月 carry 旧目标；carry 月按当前月末 mcap/univ 分类，持仓漂出 top3000 或退市/停牌→NaN。月频腿 core/small/ipca 每月从合格名重新形成→`n_fallback=0`、`n_out_univ=0`（干净）。wq fallback 68、neiss 61 均 ≤88 carry；base5=82=union(68,61)（重叠47）；no_small=82（同含两腿）；no_neiss=68（仅wq）；core_ipca=0。全部自洽。

**数据诊断（直接证据）**：对 2018-06/2020-03/2023-09 三个季末→carry 过渡，按生产 prepare 同口径建 top3000 宇宙，统计前季宇宙名单在 carry 月的 mvel1 NaN：0.43%–1.29%（且逐月递增，carry2>carry1），漂出 top3000 2.15%–5.61%。**关键：所有 NaN 名在季末形成日 mcap 均 finite（13/13、24/24、11/11…）→ NaN 系 carry 期间退市/停牌所致，非日期对齐 bug。** mvel1=前一日市值（滞后，≤t），退市/停牌日 prc/mktcap NaN→mvel1 NaN，合理。观测 wq 68/88≈0.77、neiss 61/88≈0.69 高于全宇宙基率（~50名空头 P(≥1NaN)≈0.2-0.5），因空头偏小盘/distressed（wq40Q 空 alpha40 底部、neissQ 空高净发行），NaN 率高于宇宙均值，且空头名数可能 >50，量级合理。

**对 Δ 结论影响**：base5 与 no_small 同含 wq+neiss → fallback 月集合相同（82），NaN→small 保守归类对称作用；no_small 对 wq/neiss 权重更高（4腿 vs 5腿逆波动重配）→ fallback 名义略多→借券费略高→**方向上对 no_small 保守（低估其优势），而非制造改善**。故 +0.1825 的 Δ 结论稳健，fallback 非其来源。

**逐腿诊断可靠性**：wq40Q/neissQ `mean_mix_small`（0.383/0.431）被 NaN→small 保守归类抬高，是上界、**部分不可靠，需标注**（日志已标）。core/small/ipca 0 fallback，mix_small（0.531/0.680/0.252）干净可信；small 腿 mix_large=0、mix_small 0.680、借券费 2.78%/年（最贵最集中小盘）证实机制。

**裁决：fallback 是数据现象（季频 carry + 退市/停牌），非 BUG；保守归类方向正确；Δ 结论稳健；逐腿 wq/neiss mix 诊断需标注部分不可靠。**

### 7. 未来函数 / 口径专项 —— 通过
- **≤t 信息集**：measured_short_mix 逐月只用 weights.loc[t]、books[name].get(t).target、mcap.loc[t]（mvel1 滞后=前一日，≤t）、univ 按形成月 period。无 shift(-1)/未来行。rolling_alloc `hist=legs.iloc[:k]` 严格 <t（past-only）。生产 books target 由 ≤t 信息形成（次开/次收成交，holdings_ledger 已审计）。**无未来函数。**
- **口径分离**：纯P&L行（caliber=pure_pnl_DIAGNOSTIC）只报 sharpe_pure_pnl_DIAGNOSTIC=√12·mean(net)/std(net)（不减rf）；正式 rf 超额仅 cap_PB/regT 行（excess_total=total_net−实现月rf，rf 各现金池入账一次）。自助输入用 excess_total（资本化rf超额），口径正确。c1_subsets 纯P&L行无 STANDARD 键、cap行无 DIAGNOSTIC 键，分离干净。
- **宇宙三分位（P1-1 已修）**：现版用 `prepare(top_univ=3000)` 的 mcap/univ，size_tiers 对宇宙内（mc_univ）有限 mvel1 取三分位，宇宙外置 NaN 不参与断点。非全 CRSP 截面。config tier_definition 与实现一致。先前审查 P1-1（全CRSP偏差）确已修复。
- 实现月对齐：build_ledger `real=idx.to_period("M")+1`，rf 按实现月匹配，缺月报错。window_mask 用 Period 比较（避免纳秒末边界剔末月）。

### 8. 诚实性裁决 —— 通过
- **no_small「不可采纳/时段依赖候选」成立**：CI 含0（不显著）+ 子期不一致（早−0.168/晚+0.369）+ 机制非纯借券（借券仅~29%）。131月开发历史伪OOS太短。裁决诚实、依据充分。
- **无冒充显著/稳健**：RESEARCH_LOG 先记「帕累托改善」（点估）随即澄清「统计不显著…可复现候选，非可并入旗舰」，后修正为「不可采纳…时段依赖候选」。c1_bootstrap sig 全 False，subsets Δ 为点估。无把点估帕累托包装成显著/稳健之处。honest_caveats 明列伪OOS/样本内成分/借券ESTIMATE/三分位建模选择。
- **子期 CAGR 口径**：c1_subperiod/c1_bootstrap 用 compound 几何超额 ∏(1+excess)^(12/n)−1（base5 full=0.039358），与主表 port_cagr（total=0.060424）区分，日志 line24 已明示。注意主表另有 geo_excess_cagr（ratio=0.039298），与 compound 差 6e-5——两种几何超额定义并存（均合法），日志未显式区分此 6e-5 差异（见 P2-4）。

## 三、no_small 采纳裁决

**维持「不可采纳，时段依赖候选」。** 独立复算支持：点估帕累托真实（Sharpe/CAGR/MDD/CVaR/worst 全改善）但 (1) 配对自助 CI[−0.092,+0.440] 含0、sig=False；(2) 子期不一致，早段反伤、改善由晚段驱动；(3) 机制 ~71% 来自剔 small 的波动重构（非纯借券），借券仅 ~29%；(4) 借券率仍 ESTIMATE（敏感性 150-550bp 下 Δ 恒正、稳健，但非实测借券数据）。**不并入旗舰**；如需推进，须独立样本/晚段机制确认（小盘反转 alpha 是否 2020 后衰减）+ CI 收窄。与项目既有「多数改善 CI 跨零」模式一致。

## 四、发现的问题（均 P2，不阻断；fallback 非 bug）

- **P2-1 透明度缺口**：逐月 mix_large/mid/small 与 fallback 名义占比未落盘（仅 config/leg_borrow 聚合计数）。故 fallback 对 Δ 的精确名义影响无法从盘上量化，只能结构+方向判定（已确认对称、保守）。建议落逐月 mix 帧（含 NaN 名义占比）以 fully 审计。
- **P2-2 命名误导**：`fallback_uniform`/`n_fallback_uniform` 名不副实——逐名 NaN-mcap 实际行为是「归 small + 标记」，**非回退统一mix**；等权(1/3)回退仅在宇宙断点退化（<3 有限值）时触发，而 top3000 恒有 ~2500-3000 有限值→从不触发。故 82 实为「有≥1 NaN-mcap 空头的月数」，131 月全部仍用实测逐名 mix。建议改名 `n_nan_mcap_months`/`n_conservative_small_months`，避免读者误以为 82 月用了统一mix。measured_short_mix docstring「空头不在宇宙…标记 fallback」亦不准确（宇宙外但 mcap finite 只计 n_out_univ、不置 fallback）。
- **P2-3 注释口径笔误**：measured_short_mix 注释「univ 按实现月 period 查找」，实际按**形成月** period（per=t，t=形成日）。代码正确（形成月宇宙 ≤t），注释误导，建议改「形成月」。
- **P2-4 CAGR 口径标签**：子期/自助用 compound 几何超额，主表 geo_excess_cagr 用 ratio 几何超额，二者差 ~6e-5（base5 full 0.039358 vs 0.039298），日志只区分了「≠total CAGR」未区分此两种几何超额。建议子期表列名明示 `geo_excess_compound`，避免与主表 geo_excess_cagr 混淆。非 bug。
- **P2-5 机制归因数值**：日志「~+0.04 借券/~+0.14 风险」宜更新为「~+0.05 借券/~+0.13 风险」（复算 0.0536/0.1289），方向不变。

**无 P0/P1。** 所有硬闸门通过、无未来函数、口径分离正确、自助配对可复现、子期不一致属实、fallback 非 bug、裁决诚实。

## 五、验收方法附记

子智能体下派工具不可用（不能嵌套），未假装下派；改为主上下文自审 + 两个独立复算脚本（临时目录，不碰项目产物）：`verify_c1.py`（闸门/桥接/实测指标/自助/子期/借券分解/fallback结构，输出 `c1_verify_out.json`）、`diag_fallback.py`（轻量 CRSP 季末→carry NaN-mcap 数据诊断，输出 `c1_fallback_data.json`）。CRSP 诊断仅读 3 个有界窗口（6列），未重建 books、未触发全量 pivot，防 OOM。所有项目文件只读，git 工作树未改（本报告除外）。