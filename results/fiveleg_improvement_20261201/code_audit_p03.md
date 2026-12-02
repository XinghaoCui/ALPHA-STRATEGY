# P0-3 代码审查包：完整总资本现金账本（code_audit_p03.md）

日期：2026-12-01　HEAD：7563246　状态：**只写代码+编译+玩具测试完成，未启动全量回测**（预注册§6顺序）。

## 1. 目的与预注册引用
- `PRE_REGISTRATION.md` §3 P0-3：未占用现金获 rf；多/空/期货保证金占用；融资费与现金利差；借券费与不可借处理；期货基差/展期/保证金利息；纯多空 P&L→总资本收益映射。此为杠杆/目标波动/市场覆盖层研究地基。
- §1 统一口径：rf 实现月（label+1）严格匹配；标准夏普=√12·mean(r−rf)/std(r−rf, ddof=1)；**禁止对已是绝对收益的 LS P&L 重复扣 rf**。
- §11 禁止：现金/融资/借券/股息成本重复入账。本层核心不变量即"每项入账一次"。
- 生产事实（任务书核实）：当前 combined_net 是纯多空 P&L（无现金 rf/保证金/融资/借券）；各腿 dollar-neutral LS、iv 权重和=1；核心 lev≤1.5 无融资费；rf 已核实正确（Ken French 2位小数 rounding）。

## 2. 新增文件清单（无任何生产文件修改）
| 文件 | 性质 |
|---|---|
| `results/fiveleg_improvement_20261201/p03_capital_ledger.py` | 新增入口（--dry-run / 全量） |
| `results/fiveleg_improvement_20261201/test_p03.py` | 新增合成单元测试（29例） |
| `results/fiveleg_improvement_20261201/code_audit_p03.md` | 本审查包 |
| `results/fiveleg_improvement_20261201/dryrun_p03/p03_{ledger_monthly,stats,reconciliation}.csv, p03_config.json` | dry-run 玩具产物（独立子目录，不触碰正式产物名） |

`git status --porcelain` 仅显示新增目录；`git diff --check` 干净。生产文件（holdings_ledger.py / exp_combo_methods.py / data_loader.py 等）**零改动**；p03 只读 import `holdings_ledger.combined_net` 与同目录 `p01_baseline`（rf 月复利/实现月对齐/指标块，避免重复实现）。

## 3. 资本结构模型与假设（审查重点）
每月、每 $1 期初权益 E=1；名义在形成日确定：L=多头名义、S=空头名义、F=|期货对冲名义|、N=L−S、G=L+S。

**资产负债表（Reg T 风格，proceeds 受限）**
- 多头买入 L，保证金贷款 B 融资，权益占用 L−B ≥ m_L·L。
- 短卖 proceeds S 作受限抵押（资产 S 与空头负债 S 相消）；另需空头保证金 m_S·S（受限现金）。
- 期货保证金 m_F·F（受限）。
- 借款 B = max(0, L + m_S·S + m_F·F − E)，上限 Reg T 贷款价值 (1−m_L)·L；超限默认 **raise**（可配 warn 截断）。
- 自由现金 C = E − L − m_S·S − m_F·F + B = **E − margin_actual**，margin_actual=(L−B)+m_S·S+m_F·F。
- 当借满贷款价值 B=(1−m_L)·L 时 margin_actual=margin_required=m_L·L+m_S·S+m_F·F，C=E−margin_required（任务书"现金=权益−占用保证金"）。一般地 C=E−margin_actual，margin_actual≥margin_required（未借满时多余权益留在多头持仓内）。
- 恒等式 E = L + m_S·S + m_F·F + C − B 逐月硬对账。

**可配置参数与默认值（CapitalConfig）**
| 参数 | 默认 | 性质 |
|---|---|---|
| margin_long / margin_short | 0.50 / 0.50 | Reg T，可配置（如组合保证金 0.15） |
| margin_futures | 0.10 | **ESTIMATE**，股指期货典型，需实测 |
| financing_spread_bp | 50/年 | **ESTIMATE**，PB 利差区间，需实测 |
| borrow_tiers_bp | 大50/中150/小350（年化） | 任务书给定阶梯；市值档边界需定义 |
| short_mix（大/中/小空头名义占比） | 0.4/0.3/0.3 | **ESTIMATE**，全量应从逐股市值档实测；本层不加载 CRSP，按配置常数或逐月列 mix_* 传入 |
| unborrowable_frac | 0.02 | **ESTIMATE**，需借券数据实测 |
| unborrowable_policy | penalty | penalty/raise/ignore 三策略 |
| unborrowable_penalty_bp | 200/年 | **ESTIMATE**，召回/强制回补成本假设 |
| futures_basis_roll_bp | 20/年（正=成本，可负=roll收益） | **ESTIMATE**，需基差/展期实测 |
| proceeds_earns_rf | True | 机构 rebate 惯例（rf−借券费）；借券费单独扣 |
| short_margin_earns_rf | **False** | **保守默认，需审查者裁决**（见§8） |
| futures_margin_earns_rf | True | FCM 抵押赚 rf |
| notional_basis | start | 期初名义，忽略月内漂移（假设） |

**需审查者裁决的关键假设**
1. **short_margin_earns_rf=False（默认保守）**：dollar-neutral 1/1、Reg T 50/50 时净 rf 基数 = E − m_S·S = 0.5，即只赚半个 rf。若空头保证金可放 T-bill（PB 惯例）应设 True → 净 rf 基数=E。此开关直接决定绝对收益产品 A 的 rf 收入水平，**必须裁决**。
2. **proceeds 受限且赚 rf**：等价短卖 rebate=rf−借券费。若零售口径 proceeds 零息，设 proceeds_earns_rf=False（更保守）。
3. **不可借处理**：本层在固定 LS P&L 之上无法 retroactively 剔除不可借空头（那会改变 P&L，需上游重建账本）。默认 penalty 对不可借比例收惩罚费（估计）；strict 研究应设 raise 强制上游处理。如实声明此为近似。
4. **期初名义、月内漂移忽略**：费用按形成日名义计，非月均名义。高波动月有偏差，需审查。
5. **short_mix/unborrowable_frac/基差/利差为估计常数**：全量模式默认值非实测，config JSON 中逐项 ESTIMATE 标注；实测前结果只能作"账本机制验证"，不能作可投资结论。

## 4. 收益语义与 rf 入账一次（核心不变量）
- ls_net = combined_net 输出 = **绝对**纯多空 P&L（含10bp交易费、carry 归下月）。股票价格+股息收益已全部在其中；本层**不再**对股票名义计 rf/股息，**不重复扣**10bp交易费。
- 映射：`total_net = ls_net + cash_interest + proceeds_interest + short_margin_interest + futures_margin_interest − financing_cost − borrow_fee − unborrowable_cost − futures_basis_roll_cost`。
- rf 各作用于**互不重叠的现金池**：自由现金 C、proceeds S、空头保证金 m_S·S、期货保证金 m_F·F；融资费中 rf 部分作用于借款 B。净 rf 基数 = C + S + m_S·S + m_F·F − B = **E − N**（全利息开关、无期货时）。dollar-neutral N=0 → 权益恰好赚一次 rf。测试定量验证 + 重复扣 rf 变异必抓。
- 所有现金/融资/借券分项与 ls_net 在**同一实现月**（label+1）accrue，rf 用 p01.rf_monthly 日度复利。利差/借券/基差年化 bp 月度简单 /12（与 rf 复利口径差异已声明）。

## 5. 各成本入账时点
| 分项 | 时点 | 基数 |
|---|---|---|
| 交易费10bp | 已含 ls_net（订单日），本层不重复 | — |
| cash_interest | 实现月 | 自由现金 C×rf |
| proceeds_interest | 实现月 | S×rf（可配） |
| short_margin_interest | 实现月 | m_S·S×rf（默认关） |
| futures_margin_interest | 实现月 | m_F·F×rf（可配） |
| financing_cost | 实现月 | B×(rf+利差/12) |
| borrow_fee | 实现月 | 可借名义 S(1−u)×Σ档费率/12×mix |
| unborrowable_cost | 实现月 | S×u×惩罚/12（penalty策略） |
| futures_basis_roll_cost | 实现月 | F×基差/12 |

## 6. 逐月对账（硬校验 <1e-10，失败 RuntimeError）
1. 总净值=分项和：resid_identity。
2. 现金=权益−占用保证金：resid_cash = C − (E − margin_actual)。
3. 资产负债表：resid_equity = E − (L + m_S·S + m_F·F + C − B)。
4. Reg T 贷款上限：超限计数，raise 策略下任何超限即失败。
信息项：resid_margin_req = margin_actual − margin_required ≥ 0（未借满贷款价值时>0）。
敞口提取 `exposure_from_books` 是**独立第二实现**（(clock,name) 字典净额化期初持仓，index_future 单列），ls_net 直接取 combined_net 避免分歧；跨腿同 session 净额化与生产一致。

## 7. 运行命令与资源
```bash
# 玩具（已跑，PASS，不加载CRSP）
py -3.14 -B results/fiveleg_improvement_20261201/test_p03.py        # 29/29 OK, exit 0
py -3.14 -B results/fiveleg_improvement_20261201/p03_capital_ledger.py --dry-run  # ALL PASS, exit 0
# 全量（审查通过后才允许；重任务，串行防OOM）
py -3.14 -B results/fiveleg_improvement_20261201/p03_capital_ledger.py [--mix-json 实测配置.json]
```
- 全量复用 p01 管线：build_legs(books=True) → rolling_alloc iv → exposure_from_books → rf 实现月 → build_ledger → 主窗实现月 2015-02..2025-12（131月）→ compare_calibers。内存/时间同 p01（峰值约6–10GB，20–60分钟，估计）。dry-run <200MB、<2秒。
- 输出：全量=本目录 p03_*；dry-run=dryrun_p03/。覆盖保护：已存在默认 FileExistsError，须 --force（预注册§9）。
- Windows GBK 控制台：print 字符串用 ASCII 连字符（U+2212 会 UnicodeEncodeError）；JSON/CSV 落盘 utf-8 不受影响。

## 8. 单元测试清单（29例，全部通过，退出码0）
手算3月全分项(12项×3月) / build_ledger vs 手算+实现月rf / 封闭常数三重核对(m1=.0115425,m2=−.0045,m3=.0094) / dollar-neutral 净rf基数=E−N / **重复扣rf变异必抓** / ls绝对收益不内部扣rf / 自由现金=权益−占用 / RegT贷款上限binding / 保证金超限raise / warn截断 / 借券档费×可借名义×mix / 默认50-150-350阶梯 / 不可借raise/ignore / 融资=(rf+利差)×B / 无借款零融资 / 总净值=分项和 / 映射恒等式total−ls=利息−成本 / NAV cumprod / **未来扰动不变过去(含NAV)** / rf缺失报错 / 期货基差+保证金利息 / F=0零分项 / 负roll收益 / 保守开关减少rf基数 / 敞口L/S/F提取+index_future分离 / 跨腿净额化 / ls_net==combined_net / 总资本夏普ddof=1手算。

已执行验证：py_compile 两文件通过；test_p03 29/29 OK（exit 0）；--dry-run ALL PASS（exit 0），产物落盘 dryrun_p03/ 并抽查数值（残差≤1e-16）。**未运行全量 build_legs。**

## 9. 相对生产实现的变化
- **零修改**：只读 import `holdings_ledger.combined_net`（轻量）与 `p01_baseline`（rf/指标/对齐）；`exp_combo_methods.{build_legs,rolling_alloc}` 仅全量分支延迟 import，dry-run 不触碰 CRSP/sklearn。
- 新增逻辑仅为：资本结构模型、单月映射纯函数、敞口独立提取、逐月硬对账、口径对比、落盘版本记录。
- 已知限制（如实声明）：short_mix/不可借/基差/利差为估计常数（需实测）；期初名义忽略月内漂移；不可借 penalty 为近似（严格需上游重建）；Compustat RESTATED 继承生产；2015+ 伪OOS。本层不处理股息/退市/拆股公司行动——这些已含在 CRSP 总收益与 ls_net 中（继承生产），本层不重复入账。

## 10. 提请审查者重点核查
1. **§3 假设1 short_margin_earns_rf 默认 False**：决定 dollar-neutral 赚 0.5rf 还是 1rf，须裁决（影响绝对收益产品 A 主指标）。
2. proceeds 受限+赚rf（机构 rebate）vs 零售零息口径选择。
3. 不可借 penalty 近似是否可接受，或应强制 raise 交上游重建。
4. 净 rf 基数=E−N 恒等式与"rf 入账一次"证明（§4）是否成立。
5. 期初名义假设、年化bp/12 简单月度化 vs rf 日复利的口径差。
6. 估计参数（short_mix/不可借/基差/利差/期货保证金）实测前结果定位是否恰当。