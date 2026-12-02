# P0-4 代码审查包：完整边际归因（code_audit_p04.md）

日期：2026-12-01　HEAD：7563246　状态：**只写代码 + 编译 + 合成玩具测试完成，未启动全量回测**（预注册 §6 顺序：写代码→审查包→独立审查→复核→玩具/扰动→通过后才全量）。

验证退出码（本次实测）：
- `py -3.14 -B -m py_compile p04_attribution.py test_p04.py` → **0**
- `py -3.14 -B test_p04.py` → **0**（Ran 36 tests, OK）
- `py -3.14 -B p04_attribution.py --dry-run`（原生 GBK 控制台）→ **0**（ALL PASS）
- `--dry-run`（PYTHONIOENCODING=utf-8）→ **0**
- run_full 依赖 import 冒烟（exp_combo_methods / factors / factor_fundamentals_ext / characteristics_alpha3 / fiveleg_variant_utils，仅 import 不调用）→ **0**，无模块级数据加载。

---

## 1. 目的与预注册引用
- `PRE_REGISTRATION.md` §3 **P0-4 完整边际归因**：leave-one-leg-out / add-one-leg-at-a-time；收益/风险/尾部/成本/资金占用贡献；多空分别归因；行业/市值/β/低波/动量/质量/流动性归因；最差月逐股逐腿；同源腿聚类与重复风险预算检查。
- §1 统一口径：rf 用日度复利到**实现月**（label+1）严格匹配；标准夏普 = √12·mean(r−rf)/std(r−rf, ddof=1)；禁止净收益 mean/std 冒充标准夏普；禁止对已是超额 P&L 重复扣 rf。
- §8 多重试验：**留一腿与组合边际优先于单因子 IC/单腿夏普**——本脚本正是该原则的落地工具。
- §5 已有结论：弱因子平均稀释强因子，**边际贡献才是目标**；core cap60% 不绑定、IPCA 固定窗等已停扫——本脚本不重新选参/选配权，只对**已冻结生产五腿 + 已采纳 rolling iv 配比**做事后分解。
- 生产事实（任务书 + 只读核实 HEAD 7563246）：`LEGS=["core","small","wq40Q","neissQ","ipca"]`；`build_legs(books=True)`→holdings（每腿 book，`Month` 含 target/end_value/gross/internal_cost/overnight_carry/execution_clock）；`rolling_alloc(...,"iv")` 权重；`combined_net` 组合；core=`scaled_core`（杠杆 lev≤1.5 + index_future 期货对冲）。

**定位**：归因是**诊断/分解**，不产生新的可采纳配比。所有权重路径来自生产 `rolling_alloc`（PIT），本脚本只做逐行重加权与逐股分解，不引入新信号/新选参/新成交时点。

## 2. 新增文件清单（无任何生产文件修改）
| 文件 | 性质 |
|---|---|
| `results/fiveleg_improvement_20261201/p04_attribution.py` | 新增入口（--dry-run / 全量），8 组件 |
| `results/fiveleg_improvement_20261201/test_p04.py` | 新增合成单元测试（36 例） |
| `results/fiveleg_improvement_20261201/code_audit_p04.md` | 本审查包 |
| `results/fiveleg_improvement_20261201/dryrun_p04/{leave_one_out,add_one,long_short_attr,style_betas,worst_months,leg_corr,group_attr}.csv, p04_config.json` | dry-run 玩具产物（独立子目录，不触碰正式产物名） |

- `git diff --name-only` / `git diff --stat HEAD -- exp_combo_methods.py holdings_ledger.py factors.py characteristics_alpha3.py factor_fundamentals_ext.py fiveleg_variant_utils.py` → **空**（生产零改动）。
- `git diff --check` → 干净。`git status --porcelain` 仅显示新增（results/fiveleg_improvement_20261201/ 整个研究目录本就 untracked，p01/p02/p03 亦然）。
- p04 **只读 import**：`holdings_ledger.{Month,combined_net,target_book}`、同目录 `p01_baseline.{align_realized,cagr,load_rf_daily,max_drawdown,rf_monthly,sharpe_excess,stats_block}`（复用 rf 月复利/实现月对齐/指标块，避免重复实现口径漂移）。全量分支再 lazy import `exp_combo_methods.{build_legs,rolling_alloc}`、`factors.{prepare,raw_momentum}`、`factor_fundamentals_ext.load_industry_map`、`characteristics_alpha3.{all_chars_alpha3,EXPECT_SIGN}`、`fiveleg_variant_utils.decile_target`。**dry-run 不触碰任何重依赖/CRSP**。

## 3. 收益语义与口径（与 P0-1/2/3 完全一致，禁混用）
- 腿 / `combined_net` 输出 = **纯多空 P&L**（自然月、形成月标签、含 10bp 交易费、跨月边界 carry 归下月），**未含未占用现金 rf**（总资本现金账本属 P0-3，本脚本不重复实现）。
- 组合超额 = `align_realized(port_net, rf_m)` 的 `excess = port_net − rf`，rf 按**实现月**（label+1）严格匹配；标准夏普 √12·mean(excess)/std(excess, ddof=1)。
- **逐股 / 多空贡献口径**（本脚本新增分解，明确声明）：每股已实现美元 P&L `c_i = end_value_i − target_i`（直接取 `Month` 自身字段）。
  - 多头贡献 = Σ_{target>0} c_i = Σ w_long·r_i（r_i = end_i/target_i − 1）；空头贡献 = Σ_{target<0} c_i = Σ w_short·r_i；`index_future`（core 期货对冲）单列 **hedge**，不计入个股多/空。
  - 恒等式 **long + short + hedge = total_contrib**（逐腿与 PORT 均成立，单元测试硬验证 < 1e-12）。
  - 对单目标月（绝大多数腿每月仅一个形成目标）Σ(end−target) = `Month.gross`（含边界 carry、含费用加回）。
- **信息项对账（不强行抹平）**：逐股/多空贡献是 gross 口径（含 carry），与 `combined_net`（carry 归下月 + 跨腿订单净额化省费 + internal/边界费）存在差。`long_short_attr.csv` 的 `recon_gap_informational = total_contrib − combined_net` 如实报告该差（玩具首月 = 0.001 边界费，已手算验证）。此与 p01 `naive_weighted_gap_INFORMATIONAL` 同源同理，**不是错误，是口径差**，审查者勿误判为对账失败。
- 风格回归 y = 组合**实现月超额**（已扣 rf），因子为零投资/超额（mktrf 已是 market−rf；smb/hml/umd 及特征多空因子零投资），**不重复扣 rf**。

## 4. 归因方法（8 组件）

### 4.1 leave-one-leg-out（组件 1）——**两版权重处理，需裁决**
逐一剔腿，其余腿权重两版并报（`loo_weights(W, drop, mode)`）：
| 版 | 权重处理 | 经济含义 | 总敞口 |
|---|---|---|---|
| **renorm**（默认主口径） | W_loo[remaining] = W[remaining] / ΣW[remaining] | 保持总名义敞口=1，隔离该腿**构成/分散效应**（其余腿按原 iv 相对比例放大） | =1 |
| **freeze**（对照） | W_loo[remaining] = W[remaining] 原值不变，被剔腿=0 | 隔离该腿**纯边际贡献 + 去杠杆效应**，不放大其余腿；隐式现金未投资（本过渡口径不计 rf） | <1 |

- 两版均用生产 `combined_net`（被剔腿 w=0 自动跳过），Δ = full − loo：ΔSharpe/ΔCAGR>0 表示该腿有边际价值；ΔMDD>0（MDD 为负）表示剔腿后回撤更深→该腿减轻回撤。
- renorm 与生产 `exp_combo_methods.main` 逐一移除口径一致（`b[others]/b[others].sum()`）。
- 热身期/缺腿 NaN 行：`W2.mask(W.isna(), np.nan)` 保持原 NaN 掩码，被剔腿不得在无效行由 NaN 变 0（防误判可交易；单元测试 `test_warmup_nan_preserved`）。
- **裁决点**：主口径用 renorm 还是 freeze？renorm 回答"该腿在满仓组合中的构成价值"，freeze 回答"该腿拿掉后（其余不动）组合纯变化"。两者经济含义不同，默认 renorm，freeze 并列报，请审查者/用户裁定主口径（见 §9）。

### 4.2 add-one-leg-at-a-time（组件 2）
- 从单腿起按 **canonical LEGS 顺序**（core→small→wq40Q→neissQ→ipca）逐腿加入；含腿权重按原 iv 相对比例 renorm（单腿→1）。Δ = step_k − step_{k-1}。
- **顺序依赖**（如实标注）：增量归因随加入顺序变化；本脚本报 canonical 顺序路径 + 每步绝对指标。`order` 参数可覆盖（置换/玩具用）。未做全排列平均（成本高），审查者若需 Shapley 式对称边际可后续扩展。

### 4.3 多空分别归因（组件 3）
- `month_long_short(Month)`：按 target 符号拆 long/short，index_future 单列 hedge（target==0 但 end≠0 的 carried/中途仓按 end 符号归类）。
- `long_short_attribution`：逐形成月 × (每腿 + PORT) 长表；PORT = Σ_legs w·leg 贡献（naive 加权口径），附 combined_net 与 recon_gap（信息项）。
- `per_stock_contrib`：跨腿按 permno 聚合 c_i = Σ w·(end_i−target_i)，默认排除 index_future（期货非个股，行业/市值分组不适用）。

### 4.4 风格归因（组件 4）+ 行业/市值分组
- 回归：组合实现月超额 ~ FF4 + 4 特征多空因子，OLS 含截距 alpha；报 β、alpha(月)/alpha_annual_arith(×12)、R²、条件数、OLS t 与 **Newey-West(lag=6) t**（月收益自相关稳健）。`pinv` 防共线奇异。
- **共线提示**：mom（12-1 动量）与 FF umd 同源高度共线 → 条件数大、单 β 方差放大；config `style_collinearity_note` 如实标注，解释单 β 须谨慎（联合暴露/R² 更稳健）。完全共线单元测试验证 pinv 不崩。
- 行业/市值分组（`group_attribution`）：逐股 c_i 按当月 **as-of SIC2**（`load_industry_map`，secinfostartdt≤t，绝不回填最终 SIC）与**市值三分位**（`cap_bucket`，仅用当月滞后 d.mcap，universe 内 small/mid/large）分组求和；Σ组贡献 = 总逐股贡献（不含 hedge，单元测试）。缺失行业→UNKNOWN 组。输出主窗聚合表（total/mean/share）。

### 4.5 最差月逐股逐腿（组件 5）
- 按组合 net 取最差 5 月；每月报 PORT（net/excess）+ 各腿贡献（w·leg_natural_net，naive 加权）+ 各腿 long/short/hedge + top 5 正/负贡献股（含行业/市值档）。

### 4.6 同源腿聚类（组件 6）
- 腿自然月收益 Pearson 相关矩阵（对称、对角 1，单元测试）；|ρ|>0.70 标记**重复风险预算**对；union-find 贪心聚类（超阈值腿对合并）识别同源组（如 core 动量与小盘隔夜、wq40Q 与 neissQ 等，全量实测）。输出 leg_corr.csv 矩阵 + config flagged_pairs/clusters。

### 4.7 dry-run（组件 7）/ 落盘（组件 8）
- 合成玩具 4 形成月 × 2 腿（A close / B open，多股多空，carry=0/internal=0 → gross=Σ(end−target)），手算封闭形式验证 LOO/多空/风格 β/分组/相关/未来扰动，不加载 CRSP。
- 落盘 7 CSV + p04_config.json（commit/数据 sha16/窗口/口径/权重处理假设/共线提示/对账说明）。`_guard_outputs` 未核验不覆盖（--force 显式）。

## 5. 风格因子定义（full 构造，dry-run 用合成因子）
| 因子 | 来源 | 信号方向 | 构造 |
|---|---|---|---|
| mktrf/smb/hml/umd | `Data/ff_factors_daily.parquet` | FF 原值（mktrf 已超额） | 日度按自然月复利，取**实现月**当月日历收益 |
| lowvol 低波 | `characteristics_alpha3.low_vol`（252 日总波动 std） | EXPECT_SIGN=−1 → 信号=−low_vol，做多低波/做空高波 | top3000 等权十分位多空 |
| mom 动量 | `factors.raw_momentum`（12-1 月） | +1 → 做多赢家/做空输家（**与 umd 共线**） | 同上 |
| qual 质量 | `characteristics_alpha3.qmj_safety`（AQR 低 beta+低杠杆安全分量） | +1 → 做多高安全 | 同上 |
| liq 流动性 | `characteristics_alpha3.amihud`（21 日 \|ret\|/dollarvol） | +1 → 做多非流动/做空流动（非流动性溢价） | 同上 |

- 四特征因子均用**与腿相同的时点安全账本**：形成收盘信号 → 次一交易日收盘成交（`target_book(..., execution_prices=d.close, execution_clock="next_close")`），universe=top3000，等权十分位，**cost=0**（纯因子溢价基准，非可交易腿，与 FF 理论因子同口径）。形成月标签 → 实现月(label+1) 与组合 contemporaneous 对齐。
- **质量代理选择说明**：用 qmj_safety（安全分量）而非盈利分量——预注册 §5 已证盈利稀释动量；qmj 需 `_lev`（Compustat RESTATED 基本面）+ `_beta`（CRSP 日频），故 qual 因子受 **RESTATED 非严格 as-reported PIT** 限制（与生产 IPCA 同源同风险，如实标注，不引入新前视）。lowvol/liq/mom 纯 CRSP 日频，无 RESTATED 问题。

## 6. 时间线 / PIT / 无前视论证（预注册 §6/§11 闸门）
- **不新建信号/决策/成交**：归因对象是生产已构造的时点安全 book（形成收盘→次日收盘/开盘成交，旧仓等待期 earning，跨月 carry 归下月）。本脚本只读取 `Month.target/end_value/gross/...` 与 `combined_net`。
- **权重 PIT**：W 来自生产 `rolling_alloc`（t 月权重只用 <t 腿收益，warmup60/reest6/vol_win36）。`loo_weights`/`add_one_weights` 是**逐行**变换（不跨行），单元测试 `test_weights_rowwise_pit` 验证扰动末月 W 不改过去权重行。
- **逐月分解 PIT**：`month_long_short`/`per_stock_contrib` 只读当月 book；`test_past_long_short_invariant`/`test_past_per_stock_invariant` 验证扰动末月账本（gross×、target×2、end×3）→ 过去逐月归因**逐位不变**。
- **风格因子 PIT**：特征用形成日 ≤t 信息，next_close 成交；回归 contemporaneous 实现月（组合 excess 与因子同为实现月），无未来函数。
- **行业/市值 PIT**：`load_industry_map` as-of SIC2（searchsorted(starts,t,'right')−1，历史重分类不回填）；`cap_bucket` 用当月滞后 d.mcap（与生产 decile cap 权重同口径）。
- **rf 实现月**：复用 p01.align_realized（label+1，缺 rf 直接报错）；`test_evaluate_uses_realized_rf` 验证 toy 形成 2015-01→rf 2015-02。
- **末完整期**：主窗实现月 2015-02..2025-12（131 月，与 p01 同）；`window_mask` 用 Period 比较避免纳秒末剔末 December（`test_includes_last_december` 回归）。全量 n_win≠131 仅 warn（数据末端核查），不静默年化成整月。

## 7. 运行命令 / 内存 / 输出目录
```bash
# 合成玩具（轻，不加载 CRSP；审查前唯一允许的运行）
py -3.14 -B results/fiveleg_improvement_20261201/p04_attribution.py --dry-run
py -3.14 -B results/fiveleg_improvement_20261201/test_p04.py
# 全量（重：build_legs CRSP 面板 + all_chars_alpha3 特征面板 + prepare；审查通过后才允许，串行防 OOM）
py -3.14 -B results/fiveleg_improvement_20261201/p04_attribution.py
```
- 输出：dry-run → `dryrun_p04/`；全量 → 本目录（`leave_one_out.csv/add_one.csv/long_short_attr.csv/style_betas.csv/worst_months.csv/leg_corr.csv/group_attr.csv/p04_config.json`）。`--force` 显式覆盖，`--outdir` 可改。
- 内存纪律：全量 `prepare` **只调用一次**，d 复用于风格因子/行业分组/最差月（避免二次 prepare）；`build_char_factor_nets` 内部加载 6 日频列后 `del+gc`；特征 dict 用后 `del g3+gc`；step6 后 `del d,ind+gc`。**不与其他全量 CRSP/IPCA/Compustat 任务并行**（预注册 §9）。
- 控制台编码：print 避免非 GBK 字符（R²→R2），原生 Windows GBK 控制台与 UTF-8 均退出 0。

## 8. 单元测试与玩具账本（36 例，全 OK）
| 类 | 覆盖 |
|---|---|
| TestLeaveOneOut(7) | **手算 t1 full+2 腿×renorm/freeze**（0.019/0.029/0.0145/0.009/0.0045）；renorm 和=1；freeze 原值不变/和<1；renorm≠freeze（变异防护）；热身 NaN 保持；Δ 符号/full 行=0；未知 mode raise |
| TestAddOne(4) | 单腿权重 1；全腿 renorm==原 W；步数/首步 Δ=NaN/Δ=step_k−step_{k-1}；order 覆盖 |
| TestLongShort(8) | **手算 t1 多空**；恒等式 long+short+hedge=total（全行<1e-12）；PORT=Σw·leg；**空头符号**（股涨→空头亏）；**hedge 单列**+per_stock 排除；逐股和=stock_contrib；recon_gap=边界费(信息项) |
| TestStyleRegression(5) | **β 手算精确复**（1.5/−0.8/alpha .005/R²=1）；纯截距；样本不足 guard；**完全共线 pinv 不崩**+条件数>1e6；NW t 有限 |
| TestCorrelation(4) | 对称/对角 1；**手算 Pearson ρ=1**+标记+聚类；独立腿不标记/无聚类；月数不足 raise |
| TestFuturePerturbation(3) | 扰动末月 A→过去多空逐位不变；扰动末月 B→过去逐股不变；权重逐行 PIT |
| TestGroupAttribution(3) | 行业组和=总逐股；市值三分位 60→20/20/20；缺失行业→UNKNOWN |
| TestWorstMonths(1) | 最差月=argmin net；PORT/leg/stock 层级；rank1 最差 |
| TestWindowMask(2) | 末 December 含（131）；evaluate 用实现月 rf |

- dry-run 另含手算封闭形式（`toy_hand_loo_t1`/`toy_long_short_t1`/`toy_style_data`）与恒等式/对称/未来扰动断言，全部 PASS。
- 玩具 t-stats 退化说明：style 玩具无噪声 R²=1 → resid≈0 → se≈0 → t 极大（~1e14），**数学正确非 bug**；真实数据有噪声 t 正常。
- **未做**：故意植入同日成交/未来标签的变异测试针对的是**信号/账本构造**（p01/p02/p03 已覆盖）；p04 不构造信号/账本，其等价变异 = 未来扰动不变过去归因（已覆盖）+ 多空符号手算（已覆盖）+ renorm≠freeze（已覆盖）。

## 9. 需审查者 / 用户裁决的关键假设
1. **leave-one-out 主口径 renorm vs freeze**（§4.1）：默认 renorm（与生产逐一移除一致，隔离构成效应），freeze 并列（隔离纯边际+去杠杆）。两者 ΔSharpe 可异号（玩具即如此），**必须裁定主口径**再解读"某腿边际价值"。
2. **add-one 顺序依赖**（§4.2）：canonical LEGS 顺序，未做全排列/Shapley 平均。若需对称边际请指示扩展。
3. **逐股贡献 gross 口径 vs combined_net**（§3）：end−target 含 carry，与 net 差为信息项（净额化/费用/carry 时点），不强行抹平。审查者勿误判为对账失败。
4. **风格因子 cost=0**（§5）：纯因子溢价基准（与 FF 理论因子同口径），非可交易腿。若需净成本因子暴露请指示。
5. **qual= qmj_safety（RESTATED 基本面）**（§5）：受 RESTATED 非严格 PIT 限制（与生产 IPCA 同源）；lowvol/liq/mom 纯 CRSP 无此问题。
6. **mom 与 umd 共线**（§4.4）：单 β 方差放大，条件数提示；解释以联合暴露/R² 为主。
7. **相关阈值 0.70 / NW lag 6 / 最差 5 月 / 市值三分位**：诊断默认值，非选参（不参与采纳判定），可调。

## 10. 相对生产变化
- **零生产文件修改**（§2 git 证据）。p04 是纯只读归因层：import 生产账本/配比/口径，输出诊断 CSV。
- 不改变任何腿构造、配比方法、成交时点、rf 口径、成本假设。
- 与 p01（基准/对账）、p02（IPCA 变体/风格 β）、p03（资本账本）口径一致；p04 复用 p01 指标块与 align_realized，复用 p02 的 leg_natural/style 回归思路（但风格因子扩展到 FF4+4 特征因子、加 NW t/条件数/行业市值分组/最差月逐股/腿聚类，为 P0-4 专属）。

## 11. 预注册 §6 最低闸门逐项自检
| 闸门 | 状态 |
|---|---|
| 编译导入小样本 dry run | ✅ compile 0 / import 冒烟 0 / dry-run 0 |
| 手算玩具持仓 | ✅ LOO t1 / 多空 t1 / 风格 β / Pearson 手算 |
| 索引对齐 | ✅ 实现月 rf/因子 contemporaneous；逐股 permno 聚合；window_mask Period |
| 未来扰动不变过去目标 | ✅ 过去多空/逐股/权重逐位不变（3 测试） |
| 故意植入同日成交/未来标签必抓 | N/A（p04 不构造信号/账本）；等价变异=未来扰动+符号手算+renorm≠freeze ✅ |
| label_realized_at≤decision_time | ✅ 复用生产 book（p01/p02 已闸门）；归因只读已实现 Month |
| 收盘后信号下一可交易时点 | ✅ 风格因子 next_close；腿 book 生产时点安全 |
| 退市拆股分红停牌缺失开盘成交失败 | ✅ 复用生产 target_book/combined_net（p01 对账已覆盖），p04 不新建成交 |
| 末完整期不年化成整月 | ✅ window_mask 131 月；n≠131 warn |
| 现金对冲融资借券费用逐项对账 | 部分：hedge 单列✅；交易费 recon_gap 信息项✅；融资/借券/现金 rf 属 P0-3（本脚本纯多空口径，不重复实现） |
| git diff --check + 回归 | ✅ diff --check 干净；生产零改动；36 测试 OK |

## 12. 已知限制 / 后续
- 本脚本是**过渡口径**（纯多空 P&L + rf 超额）；总资本现金账本（现金 rf/保证金/融资/借券）属 P0-3，归因的"资金占用贡献"需在 P0-3 账本上扩展（当前报 long/short/hedge 名义与贡献，未含融资/借券成本分项）。
- 行业/市值分组、最差月逐股、腿聚类为**诊断**，非采纳判据；采纳仍按预注册 §7/§8（配对区块 CI/子期/边际优先）。
- 全量运行前须独立子智能体审查（预注册 §6：普通实验≥1 名未参与编写者；本脚本含风格归因/复杂账本分解，建议两路：时点 PIT 成交账本 + 统计归因）。审查通过后才跑全量，落盘后再派独立验收。