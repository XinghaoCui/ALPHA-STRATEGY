# A1 代码审查包：组合级目标波动（code_audit_a1.md）

日期：2026-12-01　HEAD：7563246　状态：**只写代码+编译+玩具测试完成，未启动全量回测**（预注册§6顺序）。
trial_registry：`A1-1`（资本效率 / 组合级目标波动5/7.5/10% / 风险缩放+融资 / 待P0-3账本）。

## 1. 目的与预注册引用
- `PRE_REGISTRATION.md` §4 第二批：组合级目标波动5/7.5/10% + 融资压力。§3 P0-3 已建总资本账本（现金rf/保证金/融资/借券），本实验为其上第一个杠杆/风险缩放研究。
- 经济假设：五腿组合当前年化波动~3%、rf超额夏普~0.99（纯多空）/1.18–1.37（总资本，p03_regt/p03_pb）。低波→加杠杆提CAGR最直接；杠杆同比例放大收益与波动，夏普近似不变，代价=绝对回撤放大+融资/借券成本。目标波动overlay用已实现波动动态缩放，崩溃前波动飙升→自动减仓。
- §1 统一口径：rf 实现月（label+1）严格匹配；标准夏普=√12·mean(r−rf)/std(r−rf, ddof=1)；禁止净收益mean/std冒充；禁止对绝对LS P&L重复扣rf。
- §8：粗网格先行、有平台才细化、报性能曲面邻域非只最优。§11：禁止未来函数/同日成交/重复入账/审查前全量。
- 生产事实（只读核实）：`build_legs()=build_leg_variants([("equal",1000)])`；`rolling_alloc("iv",warmup=60,reest=6,vol_win=36)`；`combined_net` 纯多空P&L（含10bp、carry归下月、跨腿同session净额化）；core腿已含自身target-vol（lev≤1.5）+期货对冲 → 组合级overlay是**额外嵌套杠杆**（帽控制总杠杆）。

## 2. 新增文件清单（无任何生产文件修改）
| 文件 | 性质 |
|---|---|
| `results/fiveleg_improvement_20261201/a1_target_vol.py` | 新增入口（--dry-run / 全量） |
| `results/fiveleg_improvement_20261201/test_a1.py` | 新增合成单元测试（48例） |
| `results/fiveleg_improvement_20261201/code_audit_a1.md` | 本审查包 |
| `results/fiveleg_improvement_20261201/dryrun_a1/a1_{grid,monthly,stress,surface}.csv, a1_config.json` | dry-run 玩具产物（独立子目录，不触碰正式产物名） |

`git status --porcelain` 仅显示新增目录 `?? results/fiveleg_improvement_20261201/`；`git diff --check` 干净（exit 0）。生产文件（holdings_ledger.py / exp_combo_methods.py / data_loader.py / fiveleg_variant_utils.py / momentum_targetvol.py 等）**零改动**。a1 只读 import：`holdings_ledger.combined_net`、`fiveleg_variant_utils.daily_returns_from_targets`、同目录 `p01_baseline`（rf/指标/对齐）、`p03_capital_ledger`（账本/敞口/CapitalConfig）；`exp_combo_methods.{build_legs,rolling_alloc}` 与 `data_loader.load_crsp` 仅全量分支延迟 import。导入期不加载 sklearn/scipy/data_loader/exp_combo_methods（已验证；pyarrow 为 pandas 3.0 自身依赖，非数据管线）。

## 3. 收益语义（核心不变量）
- `ls_net` = combined_net 输出 = **绝对**纯多空P&L（含10bp交易费、carry归下月）。股票价格+股息已全在其中。
- **杠杆施加 = 权重缩放**：`W'_t = k_t × W_t`，`ls_net' = combined_net(books, W')`。**不是**解析 `k×ls_net`：缩放权重后生产账本自动对杠杆变动产生的订单收10bp费，carry/(1+net) 归一分母随缩放变化 → `ls_net'` 与 `k×ls_net` 有小额差异，作信息项 `ls_gap_vs_k_base_mean_abs` 报告（首月无prior库存→精确k倍，测试验证）。
- **期初名义严格线性**：跨腿净额化是线性运算 → `exposure_from_books(books, k×W)` 的 L'/S'/F' = k×L/S/F。run_cell 逐月硬校验（rtol/atol 1e-12，失败 AssertionError）。
- 总资本映射（p03.build_ledger，每项入账一次）：`total_net = ls_net' + cash_interest + proceeds_interest + short_margin_interest + futures_margin_interest − financing_cost − borrow_fee − unborrowable_cost − futures_basis_roll_cost`。rf 净基数 = E−N（全利息开关），dollar-neutral 恰好赚一次rf。本层**不再**对 ls_net' 重复扣rf/股息/10bp。
- 主指标：总资本 rf 超额标准夏普（ddof=1，实现月rf）；同时报纯多空口径 sharpe_ls 作对照。禁止 deprecated mean/std 冒充（测试验证两者不同）。

## 4. 波动估计 PIT（审查重点）
- `sigma_hat_t` 只用**已实现**日频组合收益 `daily.loc[:t]`（严格 ≤t）。形成日 t 收盘决策时，day-t 收盘收益已实现已知；t+1 及以后收益不可见。`loc[:t]` 即 PIT 保证，等价于对 t+1 索引决策序列 shift(1)（与生产 `momentum_targetvol.realized_vol` 同约定，该函数亦用 `daily.loc[:t]`）。
- **日频组合收益 = 代理序列**（仅用于 sigma，**绝不**用于收益入账）：`combined_start_targets` 跨腿净额化期初合并目标（按 name 求和、跨 clock 合并、保留 index_future），经生产 `daily_returns_from_targets(execution_lag=1)` 重构；index_future 列 = FF 日度 mktrf（reindex 到 CRSP 日历、缺失填0，与生产 `_delayed_market` 同约定）。代理收益 = pnl/nav，持仓月内漂移、执行日再平衡到 target×nav。
- **近似（ASSUMPTION，需裁决）**：small 腿 next_open 成交在代理中按 next_close 处理（≤1日错位，仅影响 sigma 估计代表性，不影响收益权威）。全量模式 `proxy_monthly_check` 报代理月聚合 vs combined_net（实现月对齐）相关/波动比（信息项，corr<0.90 打 WARN 需人工核查，非硬闸门）。
- **无反馈回路**：sigma 基于**无杠杆基准**组合（k=1）日频代理；杠杆不进入自身波动估计（避免内生性，保持 PIT 简单）。所有 cell 共享同一 sigma 输入。
- min_obs=60（生产约定）：日频代理自 2015-01 组合成立起（W warmup=60月），前~3月 sigma NaN → 杠杆=1（warmup），所有 cell 共享同一 warmup。窗>可用观测时用可用观测（tail）。
- 估计器（全部 PIT）：
  - `window`：tail(window).std(ddof=1)×√252。
  - `ewma`：hist.ewm(halflife=63, adjust=True).std() 末值×√252。
  - `max_short_long`：max(tail(60).std, tail(252).std)×√252。
  - `stress_max`：max(当前窗, 历史最差窗) = base.expanding().max()（含当前，≤t PIT）。“压力波动”解释为**历史已实现最差窗波动**（非未来压力情景）。
  - `shrink`：(1−λ)·base + λ·base.expanding().mean()（向长期均值收缩，λ=0.5，≤t PIT）。
- 测试：独立 numpy 切片核对 sigma；未来日收益扰动不变过去 sigma/杠杆（**全部5估计器**）；故意植入未来窗 `[t, t+126]` 变异 → 与 PIT 结果必须不同（证明测试有判别力）；变波动 regime 下 stress_max 记住历史最差、shrink 介于 base 与长期均值、max_short_long 逐点取 max（零均值交替序列短窗 ddof 修正更大，首决策点短窗胜出——正确性质）。

## 5. 杠杆决策 / 成交 / 结算时间线
| 阶段 | 时点 | 信息集 |
|---|---|---|
| 波动估计 | 形成日 t 收盘 | 日频代理收益 ≤t（已实现） |
| 杠杆决策 | 形成日 t 收盘 | desired=min(target/sigma_hat_t, cap)；缓冲 |
| 权重缩放 | t 形成账本 | W'_t=k_t×W_t（rolling_alloc 权重只用 <t 腿收益） |
| 成交 | 次日收盘（close腿）/次日开盘（small） | 生产 target_book 延迟成交；杠杆变动订单收10bp |
| earning | t+2 起 | 新持仓开始计收益 |
| 结算 | 实现月 t+1（自然月） | rf 按实现月日度复利匹配；现金/融资/借券同月 accrue |

- 缓冲（相对语义）：`|desired − k_prev| ≤ band×k_prev` → 不调（k=k_prev）；否则 k=desired。band 默认 0.10，敏感性 0.00/0.20。warmup 杠杆 1.0 作为首个有效月 k_prev 参与缓冲。允许 k<1（高波动去杠杆），**无下限**（ASSUMPTION）。月度调整（形成日=月末）。
- 测试：手算缓冲序列 sigma=[.05,.052,.08,.075]→k=[1.5,1.5,0.9375,0.9375]（3.8%持有/37.5%调/6.7%持有）；band 0 恒调；band .2 持有13.8%变化；相对语义（k_prev 2.0，desired 1.9 持有/1.7 调）。

## 6. 融资账本接入与盈亏平衡
- **主口径 PB 机构保证金 15%/15%**（m_F=0.10，三利息开关全开，proceeds 赚rf，policy=raise），与 p03_pb 验收配置一致。基准锚点：sharpe_total=1.3662483821、cagr_total=0.0624444039（131月，commit 7563246）。全量 BASE cell 软校验复现（容差1e-6，WARN 非阻止）。
- 借款 `B = max(0, L' + m_S·S' + m_F·F' − 1) = max(0, k×margin_actual_base − 1)`。净额账本 baseline L≈0.54/S≈0.55/F≈0.02 → margin_actual_base≈0.627（PB）→ k≲1.6 无借款，k>1.6 融资随杠杆升。借券费 = 可借名义 S'(1−u)×档费率×mix → **严格线性 k**。融资费=(rf+利差/12)×B。
- **Reg T 50/50 仅可行性诊断**（`regT_violation_months`，逐月 need=L+0.5S+0.1F−1 > cap=0.5L 计数，不重跑账本）：净额账本 k≲1.8 可行，帽2.0/2.5 部分月超限 → 如实报告。**主口径不用 Reg T**（否则帽2.5全超限 raise）。保证金制度选择需裁决（§11）。
- **融资盈亏平衡点**（使 rf 超额=0 的利差，年化bp over rf）：
  - `total_net(spread) = total_net(spread0) − (spread−spread0)/120000 × B`，B 与利差无关（保证金结构固定）→ 超额对利差线性。
  - 算术：`spread_be = spread0 + 120000×mean(excess0)/mean(B)`（封闭形式）。
  - 几何：`geo_excess_cagr(spread)=0` 二分法（60次，单调递减，区间[−2000,30000]bp）。几何含波动拖累 → be 低于算术（测试验证）。
  - mean(B)=0 → 融资无关 → NaN + note `no_borrowing_financing_irrelevant`。负超额 → be<spread0（可为负）。
  - 压力窗内亦报算术盈亏平衡（逐窗 mean excess/mean B）。
- 测试：手算资本账本 k=2.5 vs k=1 全分项（B=0.54375/0，total m1=0.02539375/0.011575，m2=−0.01135625，m3=0.02189375）；融资随杠杆单调（k1/1.5→B0，k2→0.235，k2.5→0.54375）；借券费严格线性 k；盈亏平衡封闭形式一致 + 在 be 利差处重建账本 mean excess=0（atol 1e-12）+ 几何根 geo_excess≈0；Reg T 诊断 k2.5→3月超限/k1→0。

## 7. 稀疏网格先验（§8）
- 主网格 **27 cell**：target{5,7.5,10%} × cap{1.5,2,2.5} × window{60,126,252}，estimator=window，band=0.10。
- 变体面板 **4 cell**（参考点 7.5%/2.0/126）：ewma_hl63 / max_short_long_60_252 / stress_max / shrink_l0.5。
- 缓冲敏感性 **2 cell**（参考点）：band 0.00 / 0.20。基准 **1 cell**（k=1）。共 **34**。
- 先验：低波组合杠杆提CAGR最直接；帽控制总杠杆与回撤；窗短→响应快但噪声大，窗长→平滑但滞后；缓冲降换手。粗网格先行，**报曲面（a1_surface.csv：window×target×cap×metric）非只最优**；有平台才细化（细化须另预注册，本脚本不自动细化）。所有 cell 同窗同 rf 同账本配置，公平对比；基准先行算 delta（sharpe/cagr/mdd/geo_excess minus base）。
- 测试：default_cells 恰34、grid 27、id 唯一、(target,cap,window) 全覆盖、baseline/variant/band 计数正确；surface 覆盖 grid。

## 8. 运行命令与资源
```bash
# 玩具（已跑，PASS，不加载CRSP）
py -3.14 -B results/fiveleg_improvement_20261201/test_a1.py        # 48/48 OK, exit 0
py -3.14 -B results/fiveleg_improvement_20261201/a1_target_vol.py --dry-run  # ALL PASS, exit 0
# 全量（审查通过后才允许；重任务，串行防OOM）
py -3.14 -B results/fiveleg_improvement_20261201/a1_target_vol.py [--spread-bp 50] [--band 0.10] [--mix-json 实测.json]
```
- 全量管线：build_legs(books=True) → rolling_alloc iv → exposure_from_books/combined_net 基准 → combined_start_targets + load_crsp(tot_ret, permnos pushdown, start=首形成−10日, float32) + FF mktrf → build_daily_proxy → proxy_monthly_check（信息项）→ rf 实现月 → pb_capital_config → run_grid 34 cell（sigma 按 signature 缓存；每 cell combined_net+exposure+build_ledger+盈亏平衡二分+压力）→ BASE 复现 p03_pb 锚点 → 落盘。
- 内存/时间：build_legs 峰值约6–10GB、20–60分钟（同 p01/p03 估计）；日频面板 permnos pushdown（~数千名×~2750日×4B≈33MB，轻量）；34 cell 账本/指标为纯 Python+向量化，数据加载后秒–分钟级。dry-run <200MB、<2秒。**不得与其他全量 CRSP/IPCA 任务并行**（§9）。
- 输出：全量=本目录 a1_*；dry-run=dryrun_a1/。覆盖保护：已存在默认 FileExistsError，须 --force（§9）。Windows GBK 控制台：print 用中文+ASCII（避免 U+2212/σ/√ 直接打印）；CSV/JSON utf-8 落盘。
- 落盘产物：a1_grid.csv（34行×52列：参数+杠杆/缓冲+总资本/纯多空指标+换手/融资/借券+盈亏平衡+RegT诊断+delta基准）、a1_monthly.csv（cell×形成月长表：sigma/k/desired/adjusted/ls_net/total_net/rf/excess/借款/现金/融资/借券/L/S/F/换手/NAV）、a1_stress.csv（cell×5压力窗：杠杆/融资/回撤/最差月/盈亏平衡/状态）、a1_surface.csv（window×metric×target×cap 长表）、a1_config.json（version/commit/语义/网格/ESTIMATE flags/压力窗/锚点/资本配置/代理校验/复现）。

## 9. 单元测试清单（48例，全部通过，退出码0）
手算sigma封闭形式（交替±a，独立numpy切片三重核对）/ leverage=target/realized / 帽binding / warmup NaN→1 / 窗tail-only / **未来扰动不变过去sigma+杠杆（5估计器）** / sigma==独立numpy切片 / **未来函数变异必抓** / 未来月扰动不变过去账本 / 缓冲手算序列 / band0恒调 / band.2持有13.8% / 相对语义 / 敞口线性多k(0.5/1/1.5/2.5) / 首月net精确线性 / 后续月carry分母差小额(信息项) / **只缩多头变异必抓** / 手算账本k2.5全分项 / 封闭常数(m1 B.54375 total.02539375; m2 −.01135625; m3 .02189375; k1 total.011575 C.3825) / 融资随杠杆单调 / 借券费线性k / RegT诊断 / 盈亏平衡封闭形式 / be利差处mean excess=0 / 几何根+几何<算术 / 无借款NaN / 负超额be<spread0 / 夏普ddof1手算+deprecated不同 / rf实现月匹配 / CAGR/MDD手算 / BASE==p03账本 / 错误expected_n报错 / 逐月敞口缩放+sigma+缓冲列 / 2008 OUT_OF_SAMPLE / 2020窗逐月选择+杠杆均值+融资和 / 压力窗MDD局部 / EWMA正+PIT / max短长≥各窗 / stress_max expanding手算 / shrink介于base与长期均值 / min_obs warmup / **变波动regime估计器判别力** / 合并目标净额化 / 日频代理单名手算(=日收益,lag1 f+2起) / index_future=mktrf手算 / 配置校验拒坏值 / 稀疏网格定义 / surface覆盖。

已执行验证：py_compile 两文件通过；test_a1 48/48 OK（exit 0）；--dry-run ALL PASS（exit 0），产物落盘 dryrun_a1/ 并抽查（grid 3×52、monthly 9×37、stress 15×14、surface 10×5；BASE 盈亏平衡 NaN=无借款正确；TOY k2.5 RegT 3月超限；2008 OUT_OF_SAMPLE）；导入期无 CRSP/sklearn/scipy。**未运行全量 build_legs。**

## 10. 相对生产实现的变化
- **零修改**：只读 import 生产函数与 p01/p03；重导入仅全量分支。
- 新增逻辑仅为：TargetVolConfig、已实现波动（5估计器，PIT）、杠杆日程（缓冲）、日频组合代理重构（复用生产 daily_returns_from_targets）、融资盈亏平衡（封闭+二分）、RegT 可行性诊断、压力窗、单cell账本+指标、稀疏网格、落盘版本记录。
- 已知限制（如实声明）：日频代理 small next_open 近似 next_close（≤1日，仅 sigma）；sigma 基于无杠杆基准（无反馈）；min_obs=60 warmup 前~3月 k=1；stress_max=历史最差窗（非未来情景）；EWMA halflife 63 为选择；杠杆无下限；融资利差50bp/借券档/mix/不可借/基差/期货保证金继承 p03 ESTIMATE（需实测）；期初名义忽略月内漂移（p03）；Compustat RESTATED 继承生产；2015+ 伪OOS；**2008 压力不在样本**（books 自2010、组合自2015-01）→ OUT_OF_SAMPLE 如实标注，不伪造。

## 11. 需审查者裁决的关键假设
1. **波动估计**：(a) 日频代理 small next_open→next_close 近似是否可接受（仅 sigma，corr 信息项校验）；(b) sigma 基于无杠杆基准（无反馈）vs 杠杆后组合自身波动（有反馈，更激进减仓）——本实现选前者；(c) min_obs=60 + warmup k=1（前~3月）；(d) stress_max 解释为历史最差窗（expanding max）是否恰当，或应改用固定压力情景波动（含前视标注）；(e) EWMA halflife 63、shrink λ=0.5 为选择需敏感性。
2. **缓冲**：相对语义 |d−k_prev|≤band×k_prev（vs 绝对杠杆单位带）；warmup 1.0 参与首月缓冲；band 默认 0.10（任务书 10%–20%）；杠杆无下限（允许 k<1 去杠杆）是否需地板（如 0.5）。
3. **融资/保证金**：(a) **主口径 PB 15/15 vs Reg T 50/50**——Reg T 下帽2.0/2.5 超限，本实现 PB 为主、RegT 仅诊断，须裁决制度；(b) 融资利差 50bp ESTIMATE（盈亏平衡点已报，实测前结果定位=账本机制验证）；(c) 借券档/mix/不可借/基差继承 p03 估计；(d) 盈亏平衡定义：算术 mean excess=0 vs 几何 geo_excess_cagr=0（两者都报，几何含波动拖累更低）；(e) short_margin_earns_rf=True（PB 惯例，p03_pb 同）vs 保守 False。
4. **压力期**：2008 不在样本（数据自2010）→ 如实 OUT_OF_SAMPLE；补充窗 2015-16/2018 非预注册（supplementary 标注）。是否需另寻 2008 代理（如纯动量腿）不在本实验范围。
5. **嵌套杠杆**：core 腿已含自身 target-vol（lev≤1.5），组合级 overlay 是额外杠杆，帽控制**总**杠杆（core 内部杠杆×组合 k 可能使 core 实际敞口>k）——是否需在组合帽内再约束 core 有效杠杆，须裁决（本实现帽作用于组合权重，继承生产 core 内部杠杆）。

## 12. 提请审查者重点核查
1. §4 PIT：daily.loc[:t] 是否严格 ≤t；代理重构是否引入前视（targets 只用形成日信息，execution_lag=1）；未来扰动/变异测试判别力。
2. §3 收益语义：W'=k×W 过 combined_net（杠杆变动收费）vs 解析 k×ls 的差异是否如实报告；敞口线性硬校验；rf 入账一次不重复。
3. §5 时间线：决策 t 收盘→次日成交→t+2 earning→实现月 t+1 rf；缓冲相对语义与 warmup。
4. §6 融资：B=max(0,k×margin_actual_base−1)；盈亏平衡线性推导与二分单调；PB/RegT 制度选择。
5. §7 稀疏网格先验与曲面报告（非只最优）；§8 内存/串行/覆盖保护。
6. §11 假设裁决项（波动估计/缓冲/融资/2008/嵌套杠杆）。