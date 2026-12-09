# 独立代码审查：adopt_ibes6_baseline.py（2026-12-09）

审查员：独立新会话（只读审查 + 小型只读复算；未改被审代码、未跑回测、未加载大 parquet、未 git 写）。
环境：pandas 3.0.3 / numpy 2.4.6。复算仅用 h8_replacement_monthly.csv（136KB）、h8_replacement_summary.csv、
her/AP 因子 CSV（83KB/53KB）、ff_fivefactors.parquet（304KB，FF 日频因子，非 CRSP 大文件）。
被审脚本未修改；下文可行性验证在审查员临时 harness 中用「修正后的窗口比较」执行，仅读已落盘数据。

## 总体裁决：BLOCK

P0 × 1（脚本在本机必然运行时崩溃，从未产出任何工件），P1 × 1（预注册承诺的复算闸门缺项），P2 × 3。
修复 P0/P1 后可放行：全部下游数值路径（p01 全指标 / FF6 NW3-5 / FF6+AP10_B / IPCA K5K6 / bootstrap）
已由审查员在已落盘数据上端到端实跑验证通过，n=130、无错位、无静默丢月。

## 问题清单

### P0-1 窗口守卫恒假 → load_variant 必然抛错，脚本无法运行
- 位置：`results/ibes6_baseline_20261209/adopt_ibes6_baseline.py:72`
- 问题：`g["per"].equals(pd.period_range("2015-02","2025-11",freq="M"))` 是 **Series 对 PeriodIndex** 比较。
  本机 pandas 3.0.3 下 `Series.equals` 要求同类型且逐元素（含索引）一致，对 Index 参数恒返回 False。
  实测：两变体 `win_ok=False`（数据本身窗口完全正确）。因此 line 73 必然
  `RuntimeError("window not 2015-02..2025-11")`，main() 走不到任何落盘。
  旁证：目录内只有 PREREG.md / 脚本 / __pycache__，无任何 adoption_* 输出。
- 修法：改为 Index 对 Index 比较（与 core_window_experiment.py:171 的既有正确模式一致）：
  `if not pd.PeriodIndex(g["per"].values).equals(pd.period_range("2015-02","2025-11",freq="M")):`
  审查员用此修法在 harness 中实测通过（130 月、窗口逐月相等）。
- 注意：pandas 3 的 `Series.equals` 连索引标签也比较（同值不同索引 → False）。脚本其余处无同类误用；
  跨变体 rf 的 `.equals` 若有人仿写也会踩坑（本脚本未用，rf 值实测逐月 maxdiff=0.0）。

### P1-1 独立复算闸门缺项（预注册 §5 承诺未兑现）
- 位置：`adopt_ibes6_baseline.py:104-108`；对照 `results/ibes6_baseline_20261209/PREREG.md:40`
- 问题：PREREG 承诺「Sharpe/CAGR/**MDD** 与 H8 summary 差 ≤1e-6；**账本 net 与 ls_net+已知分项一致性抽查**」。
  实现只对 **NEW 一个变体** gate 了 Sharpe/CAGR：
  1) 无 MDD 闸门（summary 有 mdd 列，复算实测差 4.2e-16，本可通过）；
  2) 无 base5 同口径闸门（base5 复算实测差 9.8e-15，本可通过；manifest 却直接宣称 1.285491）；
  3) 无 net 分项一致性抽查。
- 分项恒等式核实（p03_capital_ledger.py:236-238 + p03_config_pb.json）：
  `total_net = ls_net + cash_interest + proceeds_interest + short_margin_interest − financing_cost − borrow_fee − unborrowable_cost`
  （PB：proceeds_earns_rf 默认 True，short_margin_earns_rf=true，m_S=0.15 → 两项利息 = rf·S·1.15；
  无违规月 n_margin_violations=0；unborrowable_policy=penalty 200bp/年）。
  实测 `net − (ls_net + cash_interest + rf·S·1.15 − financing_cost − borrow_fee)` ∈ [−2.9e-5, −2.0e-6]，
  全 130 月为负、量级 ≈ (0.02/12)·S·u（u≈1.9% 不可借比例，**CSV 未存 u**）→ 与 unborrowable_cost 吻合。
  另 h8_replacement_reconciliation.csv 已落盘 max_resid_identity=0.0（四变体）。
- 修法（任选其一，建议 a+b）：
  a) 闸门扩为 {Sharpe, CAGR, MDD} × {ibes6, base5}，容差 1e-6 不变；
  b) 分项抽查：`|net − (ls_net + cash_interest + rf·S·(1+m_S) − financing_cost − borrow_fee)| ≤ (0.02/12)·S`
     （u≤1 上界，m_S/penalty 从 p03_config_pb.json 动态读），或直接断言已落盘 reconciliation 的
     max_resid_identity ≤ 1e-10 并记入 manifest。禁止写成不含利息项的裸恒等式（会差 ~rf·S·1.15，量级 3e-4/月）。

### P2-1 早/晚段切分与 H8 口径差一个月，数字不可跨文档直接引用
- 位置：`adopt_ibes6_baseline.py:79-80`；对照 `research_ibes_insider_h7.py:119-121`（annual_stats 按
  **formation_date** <2020-01-01 切 early/late → 实现月 2015-02..2020-01 共 60 月 / 2020-02..2025-11 共 70 月）。
- 问题：脚本按**实现月**切 2015-02..2019-12（59 月）/ 2020-01..2025-11（71 月）。实测差异不可忽略：
  base5 早段 1.571139（脚本口径）vs 1.450726（H8/PREREG 引用值）；ibes6 1.341004 vs 1.326158。
  定性结论不变（早段 Δ=−0.230 / H8 口径 −0.125，均早负晚正），标签也明示了窗口（诚实），
  但 PREREG:13 引用的 1.326<1.451 与本脚本 segments CSV 数字对不上，报告混引会误导。
- 修法：segments 增加 H8 对齐段（实现月 2015-02..2020-01 / 2020-02..2025-11，标注 formation 切分），
  或在报告显著注明两套切分定义；「P1 2015-2019」与「早段」完全同窗，属冗余可合并。

### P2-2 manifest 数字硬编码 + bootstrap 口径须标注
- 位置：`adopt_ibes6_baseline.py:184`（"1.285491"/"1.366248" 字符串硬编码）。
- 核实：当前数值正确（base5 复算 1.2854909795；旧正式 1.3662483821 = core_window BASELINE_SHARPE），
  但违反「数字动态读 CSV」规则：base5 值应从 old 复算结果 f-string 注入，避免日后数据变动时 manifest 与 CSV 脱节。
- 另：本脚本 bootstrap（core_window.block_bootstrap，seed 20261209）实测 CI [−0.1435, +0.6159]，
  与 PREREG:12 引用的 H8 bootstrap（c1.paired_block_bootstrap）CI [−0.1228, +0.5670] 不同种子不同实现。
  点估计完全一致（ΔSharpe=0.289559，两法同值），均跨零。manifest/报告引用 CI 时必须标注是哪套 bootstrap。

### P2-3 预注册承诺的 ADOPTION 报告未产出；caliber 注释列被丢弃
- 位置：`adopt_ibes6_baseline.py:114`（`{metric: value}` 丢掉 stats_block 的 window/caliber 列）；
  PREREG.md:41 承诺「+ ADOPTION 报告」，脚本只落 7 CSV + manifest。
- 影响：指标名自带 STANDARD/DEPRECATED 标签，口径损失有限；报告若由负责人另行撰写则可接受，但须在
  PREREG 或 manifest 注明报告责任归属，避免「预注册交付物静默缺失」。修法：保留 caliber 列或补报告。

## 逐项结论（任务书 7 项）

1. **列语义 — PASS**。`net` = PB 总资本账本 total_net（research_ibes_small_replacement_h8.py:189
   `"net": row.total_net`；ls_net 为独立列 :190，脚本未误用）。excess=net−rf 正确（rf 为实现月账本 rf）。
   独立复算对账 H8 summary(all)：ibes6 dSharpe=1.04e-14 / dCAGR=1.94e-16 / dMDD=4.23e-16；
   base5 dSharpe=9.77e-15 / dCAGR=8.33e-17 / dMDD=2.36e-16。跨变体 rf 逐月 maxdiff=0.0。
2. **索引对齐 — PASS**。四路索引统一 `Period.to_timestamp(how="end")` 月末约定：
   脚本 :68（H8 纳秒末 realized_month 经 period 归一）、:133（her）、:139（AP）、
   ff6_fiveleg_exposure.py:109（ff6_monthly）。ff6m 覆盖 1963-07..2025-12；regress_ff6 的
   WIN mask=2015-02..2025-12（ff6_fiveleg_exposure.py:35,132）+ dropna + 连续月守卫 + expected_n=130
   与 2015-02..2025-11 完全兼容（2025-12 行 y=NaN 被 dropna 剔除）——实跑两变体均 n=130 通过。
   `joint.loc[y.index]` 130 行 0 NaN（AP10_B 覆盖 2015-02..2025-12，无重复索引）；
   her K5/K6 各恰好 130 个连续月（2015-02..2025-11），intersection 无洞，HAC 守卫通过。
3. **窗口/变体提取 — 语义 PASS，执行被 P0-1 阻断**。variant 名 replace_small_ibes6/base5 与 H8 VARIANTS
   一致；130 月、2015-02..2025-11 断言意图正确且数据满足；但 :72 的 Series.equals(Index) 恒假（见 P0-1）。
4. **复用函数调用 — PASS**。四个签名逐一核对并实跑：regress_ff6(y,ff6m,lags=(3,4,5),expected_n=130)
   （内部 NW 手动协方差交叉校验 ≤1e-8 通过）；hac_regression(y,X,lags,label)（手动 Bartlett 与
   statsmodels HAC 交叉校验 rtol 1e-11 通过）；block_bootstrap(v_ex,b_ex,v_net,b_net,nboot=2000,block=12,
   seed=20261209)（配对同 idx 重采样，位置对齐由排序+窗口断言保证）；p01.stats_block(g["net"],g["rf"],window)
   （过滤后非连续行索引下 port/rf 同标签对齐正确，实测与 summary 一致到 1e-14）。
   导入链（p01/ff6/ipca_true/core_window 及其依赖）静态扫描无模块级数据加载，不会触发回测/CRSP。
5. **独立复算公式 — PASS（闸门覆盖见 P1-1）**。sharpe=√12·mean/std(ddof=1)、cagr=∏(1+r)^(12/n)−1、
   mdd 含起始净值 1.0，与 H8 annual_stats（research_ibes_insider_h7.py:136,139）及
   max_drawdown（research_ibes_fiveleg_ablation.py:132-134）逐项同式。1e-6 容差合理：
   CSV 17 位有效数字往返，实测残差 ~1e-14，闸门松紧适度且非摆设。
6. **口径标注 — PASS**。manifest:181 明确「成本真实性驱动，非验证 alpha 升级」；:184 实测借券 130 月
   （base5=1.285491）与统一借券 131 月（1.366248）显式分离「不同口径勿混」；PREREG:28-30 同。
   1.575 只与同口径 1.285 并列。硬编码问题另见 P2-2。
7. **边界披露 — PASS**。manifest:183「130月，IBES无2025-12」；caveats 保留 CI 跨零/早负晚正/
   2021+2024 驱动/增益主要靠删小盘/81 月借券 fallback（与 reconciliation fallback_months=81 一致）/
   PIT 待终验/2015+ 伪 OOS/容量未验证。bootstrap 实跑 ΔSharpe=+0.289559，CI [−0.1435,+0.6159] 跨零，
   p_boot=0.166，与「非验证升级」定性自洽。早/晚段定义差异见 P2-1（不改定性结论）。

## 审查员实跑记录（修复 P0 后的可行性证据，非回测）

- p01 全指标：两变体 n=130，sharpe/cagr/mdd 与 H8 summary 差 ≤1.1e-14。
- FF6 NW5：ibes6 alpha_ann=3.428%（t=4.401, p<0.0001）；base5 alpha_ann=3.428%（t=4.848）。
- FF6+AP10_B（HAC4）：ibes6 alpha_ann=3.412%（t=4.474）；base5 3.427%（t=4.752）；n=130。
- IPCA K5 her（HAC4）：ibes6 alpha_ann=3.326%（t=3.515, p=0.0004）；base5 3.382%（t=3.492）。
  K6：ibes6 3.043%（t=3.570）；base5 3.058%（t=3.616）。n=130。
- bootstrap（seed 20261209, 2000×12 月块）：ΔSharpe +0.289559 [−0.143546, +0.615883]，
  ΔCAGR +0.004144 [−0.006099, +0.016028]，均跨零。
- 以上仅为审查验证，未写入任何 adoption_* 工件；正式产出须由修复后的被审脚本生成。

## 放行条件

1. 修 P0-1（Index.equals 比较），修 P1-1（闸门补 MDD/base5/分项抽查）——必须。
2. P2-1/P2-2/P2-3 建议随修复一并处理（段口径标注、动态数字、报告归属）。
3. 修复后重跑脚本产出全套工件，再由独立路径从落盘 CSV 复算验收（沿用本项目惯例）。