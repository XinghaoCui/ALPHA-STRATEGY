# Sharpe 攻坚预注册：五腿 × 指增并行（2026-12-02）

目标：在**代码正确、成本口径一致、统计纪律不降级**的前提下，最大化五腿资本化 PB 标准夏普与指增超额夏普/IR；两线可互相借鉴。2015–2025 是开发历史/伪 OOS，不是独立样本。

## 0. 冻结基线

- 五腿：core/small/wq40Q/neissQ/ipca，滚动 iv(60/6/36)，资本化 PB 夏普 **1.366248**、CAGR 6.24%、MDD −3.57%，131 实现月。
- 指增：CRSP 宽市市值加权代理，行业×市值组内 z，长仓非负 tilt；当前 6 因子（cfo_at/pm/gp/−accr/roa/rd_at）λ1.0 开发 CAGR 14.86%/超额 +1.00pp/夏普 0.839。**当前数字为 lag0 形成日收盘成交口径，必须先按下一交易日收盘重跑，冻结新基线。**
- 跨期 TOP6（含 intra_mom、不含 rd）是另一套复合，不与最终 6 因子混用。

## 1. P0 正确性前置（未通过不得优化）

**X0 指增执行时钟统一**：
- 形成日 t 收盘后可知信号，下一交易日收盘成交；新仓首个可赚取收益为 t+2。
- 旧仓在形成日→成交日之间的收益归旧库存；相对成交日漂移库存计算换手和成本；新仓持有至下月末。
- 零主动、零成本、单股票手算、两股票换仓、退市/缺失、未来扰动必须通过。
- 正式指增基线（基准/5因子/6因子/单CFO/精确复合）全部按新口径重跑；旧 lag0 数字保留为历史诊断，不用于新旧直接比较。
- IPCA 的 `forward_returns_delayed` 标签保持原语义（持有到下次执行日），不得误改；指增快速筛查新增月度 next-close 标签。

## 2. 第一批量产假设（先单机制，再组合）

### 五腿线
- **F-H03 small 多空拆解**：保留长侧、按过去12月空头净贡献连续压缩贵空侧；固定 γ 对照、随机打乱对照；不得偷偷加长侧杠杆。
- **F-H01 core 盈利残差倾斜**：cfo/pm/gp/−accr/roa 组内 z 复合，残差化行业/市值/core 动量后，以 κ=0.20 倾斜原 core；κ=0 恒等、随机残差对照。
- **F-H02 严格 walk-forward 风险预算**：IV/ERC/置信IV/置信ERC 四规则，年度冻结、内层验证、成本后 bootstrap 下界选规则；ρ=0.5 主规格；打乱跨腿配对/延迟12月对照。

### 指增线
- **I-H2 CFO 锚定去冗余**：单CFO、5因子、CFO+去相关残差、收缩协方差权重；κ∈{0,0.25,0.5} 预注册，不全样本挑最优。
- **I-H4 凹形 tilt + 主动集中度上限**：线性 clip、tanh(c=1.5)、死区三组；单票主动上限0.25%、top10主动占比上限40%；同TE/同换手对照。
- **I-H5 严格行业中性投影**：若 H4 行业偏离显著则升级；硬约束行业主动权重和=0、非负、全投资、单票上限；QP 残差硬校验。

### 跨策略
- **X1 共享执行/资本层**：指增接入统一 next-close 账本；五腿 P03/C1 借券 mix 思想转译为指增流动性/成本分层；IPCA 协方差仅作风险约束，不冒充 alpha。

## 3. 正确性闸门（每个变体）

1. 预注册卡与唯一 trial ID；代码/数据/参数/种子哈希。
2. 纯函数玩具手算；base 恒等；未来扰动过去不变；NaN/缺失/退市/维度反例。
3. 独立子智能体代码审查（P0/P1 未清不得跑重活）。
4. 重活串行：build_legs/prepare/Compustat/IPCA 单进程；轻量审查/文献并行。
5. 正式绩效只由精确账本产出；快速筛查不得与精确结果混排。
6. 结果落盘后独立复算验收；代码对≠产物对。

## 4. 统计与采纳纪律

- 主指标：五腿资本化 PB 标准夏普；指增净 IR/超额夏普差。同时报 CAGR、MDD、CVaR、TE、β、换手、成本、集中度、effN。
- 配对 12 月区块 bootstrap（≥2000次）报 Δ 指标 95% CI；报早段/晚段/逐年/滚动36月符号一致性。
- 所有试验按家族登记，做 DSR 或 Bonferroni/BH-FDR；禁止只报赢家。
- **CI 含 0 或子期反号 → 候选，不采纳**；点估帕累托≠可靠升级。
- 增益仅来自波动/TE/β下降 → 归类风险改善，不计新 alpha。
- 随机同换手/同集中度安慰剂不能显著落后 → 优先判实施/风险效应。
- 真实借券、as-reported PIT、S&P500 成分/TR、TAQ、实际期货未补齐前，相关结论降级为“条件于现有数据/估计”。

## 5. 数据优先级

P0：逐股逐日借券费率与可借数量；S&P500 历史成分+官方TR；IBES；OptionMetrics；Form4。
P1：Compustat as-reported/Snapshot；TAQ；实际股指期货/保证金/基差。
P2：SEC filing文本；ETF/基金持仓与流量。
学校 WRDS 订阅均待登录核实，不得把产品存在写成已订阅。

## 6. 停止规则

- P0/P1 正确性问题未清：停止对应变体，不回测。
- 随机安慰剂同样好、仅晚段有效且早段显著反伤、只能靠全窗选参成立：不采纳。
- 剔 mega-cap/top10 后转负：结论写“集中度驱动”。
- 真 PIT 缺口未解：所有基本面优化统一标“RESTATED 条件结果”。

## 7. I-H10 基础换手率水平因子（负责人 2026-12-02 指定）

**与既有因子的区别**：`abnormal_to`（20/240异常）、`to_zscore`（60日时序z）、`ind_turn_shock`（现有实现与to_zscore结果 identical，存疑）、`to_split_rev`（换手split反转）、`amihud`（非流动性）均已测且多数为负；本实验测试尚未干净测试的**横截面换手率水平**。

**经济机制**：高换手反映投机/注意力/过度定价，低换手常有持有需求与信息优势；Datar-Naik-Radcliffe(1998)、Lee-Swaminathan(2000)、Xing(2008)、Chen-Velikov(2023)。方向先验=低换手超配、高换手低配。必须控制规模、Amihud、波动，避免把低波/BAB/微盘当新alpha。

**构造**：
- CRSP turnover=vol/(shrout×1000)，月末形成日t取过去20/60交易日均值（严格≤t）。
- 主信号 `-log1p(mean_turnover_20d)`；60日仅稳定性敏感性。
- 行业×市值三分位组内z；残差版再对logME、Amihud、idio_vol回归取残差。
- 长仓非负tilt `w=b*(1+λclip(z,-2,2))`，λ预注册0.5/1.0；next-close精确账本、10bp。
- 通过后才测 `CFO + 0.25×低换手` 复合，CFO为锚，不整体等权。

**验收**：净CAGR差/IR/超额夏普差、TE、β、组合换手、20/30bp成本、ADV参与率/容量代理、早/晚段、配对12月块bootstrap CI、与CFO/动量/低波相关。CI含0或子期反号只记候选；若仅降波动/降β改善，归类风险渠道；若高换手/低流动性集中导致容量差，披露并不采纳。

**2026-12-02 实现修订（负责人明确“交易量占流通股数的总比值，越低打分越高”后冻结）**：
- 主规格=20日**累计** CRSP存储turnover字段；60日累计与20日有效日均值仅敏感性。存储字段含发行所κ调整（2000–2003 NASDAQ κ≠1），不按字面vol/(shrout×1000)重算。
- 20/60日最小有效日=15/40；零成交日置缺失，不当低换手；inf/负值拒绝。
- 残差控制变量明确为 logME、log1p(Amihud21)、**total-vol21**（非idio_vol），行业×规模组内1/99 winsorize、最小观测15、满秩/条件数守卫。
- CFO复合要求CFO有效；换手缺失时CFO-only。
- 容量代理=指定本金K下目标权重变化/21日ADV（非实际漂移订单、非认证容量）；K=$1M/$10M/$100M。
- 6信号×2λ×3成本=36试验，随机同组安慰剂、滚动36月、CVaR、覆盖率和配对CI全部登记；结果仅为描述性，直到多重检验/真实容量补齐。

## 8. F-H08 CFO＋低换手多空腿替换 neissQ（跨策略移植，2026-12-03）

**证据输入**：I-H10 指增中 CFO+0.25低换手 λ1.0 夏普0.853（+0.073）、主动IR+0.44、Δ夏普CI[0.008,0.134]排除0、早晚全正、成本稳健；单独换手无alpha、残差换手显著为负。neissQ 五腿资本化LOO Δ−0.096，且与small相关0.575。

**假设**：把同一 CFO锚定低换手复合做成行业×规模中性的十分位多空腿，可替换负边际neissQ，提供不同的盈利/低投机分散，而不引入长仓β。

**构造**：
- top3000生产宇宙；CFO=cfo_at（RESTATED、生产PIT）；turnover20=ΣCRSP turnover（零成交缺失、min15）；两者行业×市值三分位组内z。
- 复合 `zcfo + 0.25*zto`，CFO必须有效；换手缺失时CFO-only。
- 十分位多空、等权、next-close；**季度调仓主规格**（与neissQ同频），月频仅敏感性。
- 一对一替换neissQ，其他四腿book逐位不变；rolling iv(60/6/36)＋P03 uniform/measured mix PB/regT。
- 对照：base、no_neiss（C1已有）、replace_q、replace_m。

**验收**：新腿standalone净P&L/β/借券mix/与既有腿相关；五腿资本化PB夏普/CAGR/MDD；配对12月块bootstrap CI、早/晚/逐年/滚动；随机同组信号替换安慰剂。CI含0或子期反号只记候选；若增益仅来自β/去风险或替换后相关过高，不采纳。

## 9. 五腿 FF6 暴露补跑（负责人 2026-12-03 指定）

**目标**：为策略展示评分标准补齐当前资本化口径的 FF6 检验；已跑旧FF4/FF5不重跑。

**范围**：
- 组合：复用 `fiveleg_improvement_20261201/p03_pb/p03_ledger_monthly.csv` 的 total_net−实现月rf，不重建组合账本。
- 五腿：core/small/wq40Q/neissQ/ipca，各自独立$1权益接同一P03 PB资本账本，取total_net−实现月rf。core三分信号需第二次重面板，违反P1-4，本轮不跑；core腿级暴露已覆盖。
- 因子：`DAta.updated/Compustat/raw/ff_fivefactors.parquet` 的 mktrf/smb/hml/rmw/cma/umd（已含umd），日度复利到实现月。
- 回归：y=实现月资本化超额，OLS含截距，Newey-West HAC滞后3/4/5；报alpha、各β、t、R²、adjR²、n、条件数。

**边界**：这是同期资产定价归因，不是交易信号；RESTATED/估计资本费率/2015-2025开发历史须披露。旧exp_ff5（191月毛LS无umd）与P04 style_betas（FF4+自定义因子、NW6）不满足FF6要求，仅作对照，不重跑。

**验收**：因子日期/实现月对齐、无重复/缺失；组合资本序列复现P03夏普1.366248/n131；NW实现与statsmodels独立对照；腿/分信号序列逐月落盘可复算；报告区分统计显著alpha、风格暴露与风险/协方差渠道。

## 10. F-H10 WQ40 来源忠实度对照（负责人 2026-12-03 指定）

**问题来源**：生产 wq40Q 腿**不是** WorldQuant Alpha#40 原式。

- 原式（Kakushadze 2016, 101 Formulaic Alphas）：`Alpha#40 = (-1 * rank(stddev(high,10))) * correlation(high, volume, 10)`
- 生产（`characteristics_alpha4.py:284-298`）：`-ts_corr(cs_rank(raw_high), cs_rank(raw_vol), 10, min_obs=8)`

两处**结构性偏差**：(a) 删去 `rank(stddev(high,10))` 乘子；(b) Pearson 水平相关 → 逐日横截面秩相关。
偏差进入点＝候选调研笔记 `results/factor_candidates_batch4.html:78` 已写成 `−ts_corr(rank(H),rank(V),10)`；代码忠实实现了**错误规格**。全仓库搜 `stddev(high` / `rank(stddev` 零命中，无任何决策记录。

另三处是**有记录的忠实/PIT 选择，本实验保留**：用 `vol` 不用 `turnover`（AGENT.md:925，恒等式实测 `(vol/shrout)/turnover=1000`）；`cs_rank` 用全 active 截面而非仅当前 universe（AGENT.md:939，WQ 语义）；`raw high` 防未来拆股改写历史横截面秩（AGENT.md:1378）。

**假设**：补回波动乘子与/或水平 Pearson 相关，在同频、同成本、同执行时钟下可能改变 wq40Q 的 standalone 与五腿边际贡献。**方向不预设**：保留原式 −1，不套用 `EXPECT_SIGN`，不重学符号（重学属另一试验，本轮不开）。

### 10.1 PIT 复权口径（本实验新增，已实测核实）

CRSP 恒等式实测：`adjhigh = high / cfacpr`（`max|ratio×cfacpr − 1| = 2.22e-16`）；`cfacshr` 为股数因子（拆股变、分红不变），`cfacpr` 含分红调整。

窗口末 `i` 的 point-in-time 复权（只用 ≤i 已知的调整）：

- `pit_high_t = high_t × cfacpr_i / cfacpr_t`
- `pit_vol_t  = vol_t  × cfacshr_t / cfacshr_i`

剔除 `i` 之后的拆股/分红 → 无前视；同时正确处理**窗口内**拆股（raw 口径下拆股会同时污染 stddev 与 Pearson）。
守卫：`cfacpr`/`cfacshr` 必须有限且 >0，否则该观测置 NaN；不得 fillna。

### 10.2 2×2 因子设计 ＋ 数据对照 ＋ 安慰剂（6 信号变体）

全部：季末月 3/6/9/12 调仓、next-close 成交、$1/side 等权十分位多空、top3000 生产宇宙、10bp、信号只用 ≤t 日频。

| ID | 波动乘子 | 相关类型 | 价/量口径 |
|---|---|---|---|
| `V0_prod` | 无 | 秩相关 | raw high / raw vol（＝生产） |
| `V2_mult_rank` | 有 | 秩相关 | raw high / raw vol |
| `V4_data_ctrl` | 无 | 秩相关 | PIT high / PIT vol |
| `V3_pearson` | 无 | Pearson | PIT high / PIT vol |
| `V1_faithful` | 有 | Pearson | PIT high / PIT vol（＝原式） |
| `V5_placebo` | 有，但乘子逐日截面随机置换 | Pearson | PIT high / PIT vol |

- 乘子 = `cs_rank(ts_std(price, 10, ddof=1, min_obs=8))`，全 active 截面百分位秩 ∈(0,1]，与生产 `cs_rank` 同宇宙。
- 相关 = `ts_corr(..., min_obs=8)`，与生产同。
- 归因路径：`V2−V0`＝乘子效应（同数据同相关类型）；`V4−V0`＝PIT 数据效应（同公式）；`V3−V4`＝Pearson vs 秩相关（同 PIT 数据）；`V1−V3`＝Pearson 下乘子效应；`V1−V0`＝总忠实度效应；`V5` 检验乘子是否只起缩放/噪声作用。
- 安慰剂种子固定 20261203，逐形成日在有效截面内置换乘子秩，保留相关项不动。

### 10.3 恒等闸门（P0，不通过不得继续）

`V0_prod` 信号 → book 必须与 `ecm.build_legs(books=True)` 返回的 `holdings["wq40Q"]` 在**每个季末调仓日 target 逐位相等**（容差 1e-12，含股票集合相同）。此闸门端到端验证面板加载、cs_rank 宇宙、ts_corr、十分位切分、next-close 执行全链与生产一致。

### 10.4 组合层

变体：`base`(V0) / `V1` / `V2` / `V3` / `V4` / `V5` / `no_wq40`（剔腿参照）。一对一替换 wq40Q，**其余四腿 book 逐位不变**；rolling iv(60/6/36)；P03 `uniform` + `measured` mix × `PB` + `regT`。
主指标＝**五腿资本化 PB uniform mix 标准夏普**（对齐冻结基线 1.366248 / n=131）。共同窗取各变体交集，不得逐变体各取各窗。

### 10.5 统计与采纳纪律

- 配对 12 月区块 bootstrap ≥2000 次，报 Δ夏普 95% CI。主比较 `V1−V0`（PB uniform）；次比较各变体 × measured × regT。
- 早/晚半段、逐年、滚动 36 月符号一致性；standalone 净夏普/CAGR/MDD/换手/市场β/与其余四腿相关/借券 mix。
- 试验计数：6 信号 × 2 mix × 2 margin = 24 组合资本试验 ＋ 6 standalone ＋ 1 剔腿参照，按 **F-H10 家族**登记，BH-FDR 或 DSR；**禁止只报赢家**。
- **CI 含 0 或子期反号 → 候选，不采纳**；增益仅来自 β/波动下降 → 归类风险渠道，不计新 alpha；`V5` 安慰剂不显著落后 → 判缩放/实施效应而非信息效应。
- 拆股污染诊断：报 raw 口径下 10 日窗内 `cfacpr`/`cfacshr` 变动的股票-窗占比，作为 V0/V2 的诚实保留。

### 10.6 边界

纯价量，不涉及 RESTATED 基本面；2015–2025 为开发历史/伪 OOS；借券/融资/基差仍 ESTIMATE。原式 `stddev` 的 ddof 与 `rank` 的百分位约定论文未明确，本实验**固定** ddof=1、百分位秩 ∈(0,1]，作口径披露，不为此再开试验。

### 10.7 流程教训（跑完写入 AGENT.md，负责人指定）

审查链只校验「代码 vs 内部规格」，**缺「规格 vs 原始文献」闸门** → 调研转写错误可穿过代码审查、玩具反例、独立审计、全量验收全部关口。wq40 是被负责人问出来的，不是被审出来的。
