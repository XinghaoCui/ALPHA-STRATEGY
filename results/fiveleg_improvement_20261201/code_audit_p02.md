# P0-2 代码审查包：新固定IPCA接回五腿（code_audit_p02.md）

编码子智能体产出，供独立审查（预注册§6：IPCA/延迟成交/动态选参/复杂账本 → 建议两路审查：
时点PIT成交账本 + 模型切分选参统计归因）。**本包阶段只写代码+编译+合成测试，未启动全量IPCA拟合/全量回测。**

## 1. 目的与预注册引用
- 预注册 `PRE_REGISTRATION.md` §3 **P0-2**：以rf超额夏普重做内层K选择（不假设K=6仍最优）；
  输出新固定模型逐股目标/换手/完整结算收益；接入统一五腿账本；同窗比较6变体；
  回答IPCA边际价值来自收益预测/协方差/低波分散/风格暴露。
- 统一口径 §1：rf按**实现月**(label+1)严格匹配；标准夏普=√12·mean(net−rf)/std(net−rf,ddof=1)；
  禁净收益mean/std冒充标准夏普。
- 生产事实（只读核实，HEAD 7563246）：
  - 生产五腿IPCA读 `results/ipca_full_ols_holdings_20100101.csv` 的 target_weight
    （`exp_combo_methods.py:187-193`），发布版 **K\*=9**（`ipca_full_meta_20100101.csv` Kstar_valsharpe=9，
    旧 mean/std 验证净夏普选K）。该发布版本身即 **mu=OLS FM b + cov=IPCA**（`ipca_full.py:216`）。
  - 11-30 `fixed_nested` 实验（`ipca_window_compare.py:270`）2010时点同规则选 **K=6** 冻结，
    190完整结算月 2010-01→2025-10，但逐股目标未落盘（`main:424 del nested_targets`）。
  - 原 `choose_k:174` score=sharpe(net)（旧mean/std，`sharpe:42`）。**P0-2 改用rf超额夏普选K。**
  - rf已核实正确（Ken French 2位小数rounding，零化是低利率期固有精度，非损坏；RESEARCH_LOG）。

## 2. 新增文件清单（无任何生产文件修改）
| 文件 | 作用 |
|---|---|
| `results/fiveleg_improvement_20261201/p02_ipca_reconnect.py` | 主脚本（rf超额选K+目标落盘+五腿6变体+归因） |
| `results/fiveleg_improvement_20261201/test_p02.py` | 合成单元测试（21例） |
| `results/fiveleg_improvement_20261201/code_audit_p02.md` | 本审查包 |
| `results/fiveleg_improvement_20261201/dryrun_p02/` | dry-run玩具产物（toy_*，非正式） |

`git diff --stat` 为空 → **零生产文件改动**。全部为只读调用：
`ipca_window_compare`(fit_candidate_named/validation_ols_ipca/targets_for_model/slice_months/
fixed_targets/fully_realized_common)、`ipca_portfolio`(tangency_ls/fm_ols_b)、
`ipca_full`(covf_stable，经fit_candidate_named)、`ipca_kselect`(fit_ipca/d_to_master)、
`exp_combo_methods`(build_leg_variants/rolling_alloc)、`holdings_ledger`(target_book/book_series/
combined_net)、`walkforward_protocol`(annual_decisions/refit_window/return_realization_dates)、
`p01_baseline`(rf/口径/指标函数)。**不修改原 choose_k**，新写 `choose_k_rf_excess`。

## 3. 数据输入 / 输出 / 收益语义
输入（全量模式才加载）：
- CRSP日度（`factors.prepare(top_univ=3000)` + active过滤）→ close/ret/mcap/dollarvol/ff/rebal/univ。
- Compustat RESTATED基本面（`characteristics.all_chars_ext` → L=18面板，`build_panel(impute_fund=True)`，
  `forward_returns_delayed` 次日成交标签）。
- `Data/ff_factors_daily.parquet` 日度rf（1999-12→2025-12，sha256落config）。
- 发布版逐股目标 `ipca_full_ols_holdings_20100101.csv`（191形成月 2010-01→2025-11）。

输出（全量写本目录；dry-run写 dryrun_p02/；`--force`才允许覆盖，预注册§9）：
- `ipca_fixed_targets.csv`：选中K的fixed模型**逐股** date/permno/target_weight（生产接线所需）。
- `ipca_fixed_returns.csv`：formation_date/realized_month/port_net(自然月净)/rf/excess/turnover/
  book_series_net/cost。**完整结算收益**（settled_only过滤）。
- `p02_kgrid.csv`（K网格rf超额评分+旧口径对照）、`p02_refit_audit.csv`（窗口边界+latest_realized_at）、
  `p02_leg_returns.csv`/`p02_leg_summary.csv`（腿级190窗）、
  `p02_variant_returns.csv`/`p02_variant_summary.csv`（组合级共同窗+P0-1窗）、
  `p02_attribution.csv`（FF3风格β+敞口+腿级边际）、`p02_k_mapping.csv`（旧K\*=9→新K）、`p02_config.json`。

收益语义（强制标注）：
- 腿/组合 net = **纯多空P&L**（自然月、形成月标签、含10bp交易费、跨月carry归下月），
  **未含未占用现金rf**（总资本现金账本属P0-3，不在此实现）。
- r_excess = net − rf(实现月)；标准夏普=√12·mean/std(ddof=1)。旧mean/std仅作DEPRECATED对照列。
- 输入序列分类：本脚本所有序列均为"纯多空P&L(未含现金利息)"，非"已是超额因子收益"，
  故扣rf一次、不重复（预注册§1）。

## 4. IPCA RESTATED 风险（明确标注）
- IPCA面板特征含 **Compustat RESTATED** 基本面（非严格 as-reported PIT），与生产发布版**同源同风险**。
  本脚本不引入新的前视（特征仍PIT滞后、标签次日成交、选K只用已实现历史），但**结论受RESTATED限制**：
  不能宣称严格as-reported PIT（预注册§7"仅RESTATED"不能单独放弃；§11禁RESTATED冒充as-reported）。
- CRSP价格为复权口径（生产同）；rf为Ken French日度2位小数精度（零化年rf低估≤~1.26%/年，源精度固有，
  对夏普影响~0.02-0.04，已核实非损坏）。
- config落 `ipca_panel.RESTATED` 字段显式标注。

## 5. 信号→决策→成交→持有→退出→结算时间线（全部继承生产，p02不改）
1. 形成日t收盘：完整close/high/volume信号 + PIT滞后特征 → 逐股目标（targets_for_model/本地构造器，
   **不读任何ret**）。
2. 决策/选K：2010时点 annual_decisions 首个决策日；inner_train/validation/refit 全部
   `realized_at ≤ decision`（assert_realized硬闸门），`refit_end < decision`。
3. 成交：**次一交易日收盘**（target_book execution_prices=d.close, execution_clock="next_close"）；
   缺失入场价→不分配（持现金）；旧仓等待期继续earning。
4. 持有：逐日CRSP总收益（含退市/分红）；跨月边界carry归下月（combined_net）。
5. 退出：下一形成月的次一交易日收盘（delayed label）；末形成月延迟退出不可观测→realized_at=NaT。
6. 结算/评价：仅保留 realized_at 非空的形成月（settled_only/fully_realized_common），
   rf按实现月(label+1)匹配；**不把部分期年化成整月**。
- 手算验证：toy gross = Σ w·(Π rows i0+2..i1+1 (1+ret) −1)，与 book_series gross 逐位一致（atol 1e-12）；
  同日成交变异（execution_prices=None）必被抓（test_same_close_mutation_detected）。

## 6. K选择样本切分（内层train/val，外层test）
- 复用 `refit_window(formations, realized_at, decision, history=None, val=36, min_train=36)`：
  eligible = realized_at≤decision 的形成月；validation=eligible末36月；inner_train=eligible其余；
  refit=eligible（选后重拟合）。**外层test = decision之后部署月（2010+），绝不参与选K。**
- `choose_k_rf_excess`：K候选[2,4,6,8,10]；每个K在inner_train拟合(fit_candidate_named)，
  在validation跑 validation_ols_ipca（次日成交精确期账本）→ val_net=val_ret−2·COST·val_to →
  **score=rf_excess_sharpe(val_net, rf实现月)**。eligibility=score有限&非弱识别；argmax；平手取最小K。
- 与旧 choose_k 唯一差异=评分目标（旧mean/std无rf）。test_choose_k_rf_excess_with_stubs 用合成桩
  证明：同一组val收益下 **rf超额选K=6 而旧mean/std选K=4**（目标确实改变，非沿用旧口径）。
- 选K只用已实现历史：validation/inner_train 含未结算月 → ValueError（test_guard_*）；
  rf覆盖缺失 → 该K失败，全失败 → 显式ValueError（test_all_k_fail_raises，禁静默）。
- 选后refit冻结：fixed_nested_rf 一次选择后永久冻结（同11-30 fixed_nested规则），部署2010+。

## 7. 变体定义与解释假设（审查重点：b/d区分）
五腿组合统一用生产 `rolling_alloc("iv", warmup=60, reest=6, vol_win=36)` + `combined_net`，
IPCA腿book按变体替换；(c)在4腿上重估配比。腿级另报190完整结算月窗（无warmup）。

| 变体 | mu | cov | K | 说明 |
|---|---|---|---|---|
| a_hist | OLS FM b | IPCA | 9(发布) | 生产现状，旧mean/std选K，历史逐股目标 |
| b_fixed_rf | OLS FM b | IPCA | K_rf | **接回候选**：rf超额选K，与发布版同构造 |
| c_strict4 | — | — | — | 剔IPCA腿，rolling iv在4腿重估 |
| d_ols_kpub | OLS FM b | IPCA | 9(同窗refit) | 隔离**K值效应**（vs b）与历史规则效应（vs a） |
| e_shrunk_mu | z@(0.5·b_ols+0.5·Γλ) | IPCA | K_rf | 固定收缩先验（**不调参**），隔离收益预测通道 |
| f_minvar | Σ⁻¹1截负归一 | IPCA | K_rf | 长-only最小方差**代理**（非精确约束QP，如实标注） |
| f_invvol | 1/√D | 对角D | K_rf | 长-only逆idio波动=简单分散/低波通道 |
| aux_ipca_mu | Γλ(IPCA预期) | IPCA | K_rf | 辅助：纯IPCA收益预测通道 |
| aux_diag_cov | OLS FM b | diag(D) | K_rf | 辅助：无因子协方差结构（隔离协方差通道） |

**解释假设（需审查者确认）**：预注册把"新固定IPCA五腿(b)"与"OLS预期+IPCA协方差(d)"列为两行，
但发布版/新固定模型本身即 OLS mu+IPCA cov。本实现取 **d=发布版K\*=9同窗refit**（隔离K值），
b=rf超额选K；并增设 aux_ipca_mu / aux_diag_cov 两条辅助腿直接回答"收益预测/协方差"通道。
若审查者认为d应另指他义，仅需改 build_variant_targets 中d的K来源，不影响其余代码。
- 边际价值回答路径：b vs a=选K口径+K值总效应；b vs d=K值效应；b vs e/aux_ipca_mu=收益预测通道；
  b vs aux_diag_cov=协方差因子结构通道；b vs f_minvar/f_invvol=低波分散通道；
  p02_attribution FF3 β=风格通道；组合 vs c=IPCA腿边际。
- f变体为长-only（净多头敞口），与L/S的IPCA腿性质不同 → p02_attribution 报 net/gross exposure 如实标注。

## 8. 运行命令与资源
```bash
# 玩具（已跑，PASS，不加载CRSP）
py -3.14 -B results/fiveleg_improvement_20261201/p02_ipca_reconnect.py --self-test   # exit 0
py -3.14 -B results/fiveleg_improvement_20261201/p02_ipca_reconnect.py --dry-run     # exit 0
py -3.14 -B results/fiveleg_improvement_20261201/test_p02.py                          # 21例 exit 0
# 全量（审查通过后才允许；重任务，须串行，防OOM/输出覆盖）
py -3.14 -B results/fiveleg_improvement_20261201/p02_ipca_reconnect.py
```
- 输出目录：全量=本目录；dry-run=dryrun_p02/（不覆盖正式产物）。`--force`显式覆盖。
- **预计内存/时间（估算，未实测；全量未跑）**：
  - 阶段1面板(prepare+all_chars_ext+build_panel L=18) ~0.5-1GB / ~60s（参照 ipca_window_compare meta 91.5s含面板+10拟合+2账本）。
  - 阶段2-3选K(5拟合)+refit+K9 refit+9个target_book ~1-2GB / ~3-6min。
  - 阶段4 build_leg_variants（内部第二次prepare+adjopen+alpha3/4 chars+五腿book）峰值 ~3-6GB / ~3-8min。
    **面板z/d在阶段3后del+gc，再进阶段4** → 避免双面板叠加。
  - 阶段5-6 9组合rolling_alloc+combined_net+bootstrap(9×2×4000) ~1GB / ~1-2min。
  - **总计约8-20min，峰值RAM约6-8GB**。务必串行，禁与其他全量CRSP/IPCA/Compustat任务并行（预注册§9）。
  - 跨面板一致性硬校验：发布版IPCA book（build_leg_variants内部d2）vs 本地d1重建 → max diff<1e-10，否则RuntimeError。

## 9. 单元测试 / self-test / dry-run（全部通过，退出码0）
- `test_p02.py` **21例 OK**（exit 0）：rf超额公式手算(ddof=1/实现月/区别于旧口径)、rf缺失报错、
  select_k argmax/平手/弱识别、choose_k合成桩(新选6旧选4)、未结算validation/inner_train闸门、
  全K失败报错、目标ret扰动不变/未来特征扰动不变过去目标/小月跳过、Woodbury vs直接求逆、
  对角/最小方差/逆波动手算、次日成交gross/net/turnover手算、同日成交变异必抓、rf实现月匹配、
  末完整期过滤、rolling iv只用过去行、严格四腿=剔IPCA、换book生效。
- `--self-test`（exit 0）：rf超额K目标/已实现闸门/无收益目标/Woodbury手算/次日成交账本/实现月rf/末完整期。
- `--dry-run`（exit 0）：120股×3形成月合成玩具，手算IPCA目标(直接求逆)→次日成交账本→实现月rf超额→标准夏普手算→select_k逻辑；写 dryrun_p02/。
- 覆盖回归：`test_p01.py` 17例 OK、`test_timing_ledger.py` PASS（生产账本未受影响）。
- 编译：`py_compile` 两文件 OK。

## 10. 相对生产实现的变化（只读调用）
- **零生产文件修改**（git diff空）。新增独立研究脚本，只读import生产函数。
- 新写 `choose_k_rf_excess`/`select_k_from_table`/`rf_excess_sharpe`/`assert_realized`/
  `paired_block_ci_excess`（标准rf超额口径CI，原paired_block_ci为旧mean/std，不改它）/
  `targets_diag`/`targets_minvar`/`targets_invvol`/`build_variant_targets`/`composite_series`/
  `settled_only`/`style_betas`/`exposure_stats`。
- 复用生产目标构造 targets_for_model（mu=z@b_ols）；(e)收缩mu通过传入 b_shrunk 给同一函数实现（不改函数）。
- 配比/账本/成交时点完全继承生产（rolling_alloc iv / combined_net / target_book next_close）。

## 11. 提请审查者重点核查
1. **b/d解释假设**（§7）：d=发布版K\*=9同窗refit 是否符合预注册意图；aux腿是否充分回答通道归因。
2. **f_minvar为截断代理**（Σ⁻¹1 clip≥0 renorm），非精确约束QP；f变体长-only净多头敞口与L/S腿混合的恰当性。
3. **窗口**：腿级190完整结算月（2010-01→2025-10形成）；组合级rolling iv warmup60→2015+，
   共同窗≈130月（实现2015-02→2025-11）。P0-1的131月窗含末形成月2025-11（延迟退出右删失），
   本脚本完整结算过滤将其剔除→130月，如实标注（不年化部分期）。审查者确认是否接受130 vs 131。
4. **RESTATED**（§4）：结论不能宣称严格as-reported PIT。
5. **跨面板一致性**：本地d1与build_leg_variants内部d2均prepare(top_univ=3000)+active过滤→应逐位一致；
   已设硬校验。审查者确认两通道univ/日历确实相同。
6. **e_shrunk_mu固定0.5先验**不调参（预注册禁测试期选参）；Γλ为训练窗低秩隐含b，PIT。
7. 选K平手取最小K（确定性，不咨询部署/test收益）；弱识别排除继承生产守卫。
8. rf精度限制（零化年）对rf超额夏普影响~0.02-0.04，源固有，非bug。