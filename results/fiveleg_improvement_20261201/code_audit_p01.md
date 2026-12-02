# P0-1 代码审查包：新口径生产基准复现 + 对账（code_audit_p01.md）

日期：2026-12-01　HEAD：7563246　状态：**只写代码+编译+玩具测试完成，未启动全量回测**（预注册§6顺序）。

## 1. 目的与预注册引用
- `PRE_REGISTRATION.md` §3 P0-1：复现当前五腿逐月收益，建立唯一基准版本号+配置；独立对账每腿/carry/费用/组合净值；输出旧→新口径映射表，禁混用。
- §1 统一口径：rf 用 `Data/ff_factors_daily.parquet` 日度 rf 按日复利到**收益实现月**严格匹配；标准夏普=√12·mean(r−rf)/std(r−rf, ddof=1)；禁止 mean/std 冒充标准夏普。
- §1 口径映射：标签月匹配 ~1.007 vs 实现月(label+1) ~0.987，本协议统一用实现月。
- §6 闸门：编译导入、手算玩具持仓、索引对齐、未来扰动不变过去、故意植入错误必抓、现金/费用逐项对账、不覆盖旧结果。

## 2. 新增文件清单（无任何生产文件修改）
| 文件 | 性质 |
|---|---|
| `results/fiveleg_improvement_20261201/p01_baseline.py` | 新增入口（--dry-run / 全量） |
| `results/fiveleg_improvement_20261201/test_p01.py` | 新增合成单元测试（16例） |
| `results/fiveleg_improvement_20261201/code_audit_p01.md` | 本审查包 |
| `results/fiveleg_improvement_20261201/dryrun/baseline_{monthly,stats}.csv, reconciliation.csv, caliber_mapping.csv, baseline_config.json` | dry-run 玩具产物（独立子目录，不触碰正式产物名） |

`git status --porcelain` 仅显示新增目录；`git diff --check` 干净。生产文件（exp_combo_methods.py / holdings_ledger.py / data_loader.py 等）**零改动**，p01 只读 import 调用。

## 3. 数据输入 / 输出收益语义
- 输入（全量模式）：`build_legs(books=True)` → (legs, cand, holdings)。legs 列=[core,small,wq40M,wq40Q,neissQ,ipca]，**自然月纯多空 P&L**（`_natural_book_series` net：含 flat 10bp 费、跨月边界 carry 归下月、**未含未占用现金 rf**）。IPCA 用历史发布版目标 `results/ipca_full_ols_holdings_20100101.csv`（K*=9，生产现状；fixed_nested 接回属 P0-2）。
- rf：`Data/ff_factors_daily.parquet`（6561行，1999-12-01..2025-12-31，date列+RangeIndex，rf 为日度小数收益），`rf_monthly=(1+rf).groupby(period M).prod()−1`，与 `results/market_outperformance_20261127/benchmark.py`、`portfolio_opt_20261126/growth_financing.py` 同一约定。
- **p01 口径 = 纯多空 P&L + 实现月 rf 超额（过渡口径）**。未占用现金获 rf、保证金、融资/借券费的**完整总资本现金账本属 P0-3**，本脚本不实现、不冒充。baseline_config.json 中显式写明 semantics。
- 输出（全量，写入本目录）：
  - `baseline_monthly.csv`：formation_date / realized_month(月末) / port_net / rf / excess；
  - `baseline_stats.csv`：n、总CAGR、rf CAGR、CAGR差、相对现金几何年化、算术超额、**标准rf超额夏普(实现月)**、旧mean/std夏普(标注DEPRECATED)、波动、MDD(含起始净值1)、CVaR95/99(历史尾部均值)、最差月、偏度、最长恢复期(含右删失标记)；
  - `baseline_config.json`：版本号 p01-baseline-v1、commit hash、ff 数据 sha256/行数/起止、参数、窗口、复现锚点校验、对账摘要；
  - `reconciliation.csv`：逐腿+组合逐项对账（§5）；
  - `caliber_mapping.csv`：旧11-26(1.707)/旧11-30(1.687) mean/std → 新实现月rf超额夏普(计算值) + 标签月参考值(计算值)，逐行标注 DEPRECATED / CURRENT / REFERENCE-ONLY。
- 覆盖保护：正式产物已存在时默认 `FileExistsError`，须 `--force` 显式覆盖（预注册§9"未核验不覆盖"）。

## 4. 信号→决策→成交→持有→结算时间线（全部继承生产，p01 不改）
1. 形成日 t（月末）收盘后信号定稿（含当日完整 close/high/volume）。
2. 次一交易日收盘成交（core/wq40Q/neissQ/ipca，`target_book` deferred next_close）；小盘腿次一交易日**开盘**成交（next_open）。
3. 旧仓在等待新目标成交期间继续 earning；月内费用在订单日扣现金。
4. 跨月边界 carry（最后收盘→次日开盘/次日收盘段）归**下一自然月**，`combined_net` 按 `carry/(1+上月组合net)` 归一后计入下月 gross。
5. 账本行标签=形成月 t；持有收益主要在 t+1 自然月实现 → **rf 匹配 t+1 月**（`align_realized`：`label.to_period("M")+1`，缺 rf 直接报错，禁止静默丢月）。
6. 动态配比 `rolling_alloc("iv", warmup=60, reest=6, vol_win=36)`：t 月权重只用 <t 的已实现自然月腿收益（行 k−1 在行 k 决策收盘时已完整，含前腿边界 carry，生产注释已确认），trailing 36mo σ 逆波动归一，每 6 月重估。
7. 末端完整性：账本最后形成月标签 2025-11（实现至 2025-12-31），无未完整期被年化成整月；主窗恰 131 实现月。

## 5. 对账设计（关键正确性说明，审查重点）
- **硬校验（<1e-10，失败即 RuntimeError，P0 闸门）**：
  1. 逐腿 natural net：用 Month 分量独立重构 `rc_prev + (gross−carry) − internal − cost·vol`，vs 单腿 `combined_net` vs `legs` 列（三方一致）。
  2. 逐腿 `book_series` 桥接：book_series 是"carry 含当月"旧约定，验证恒等式 `natural_t − bs_t = rc_{t−1} − carry_t + cost·(vol_bs − vol_nat)`（两套 previous 归一分母不同导致的订单量差也逐项核算）。
  3. 组合 net/cost/turnover：用 (clock,name) 字典独立实现订单簿（跨腿同 session 净额化、异 session 分离），重构 vs `combined_net(details=True)`。
- **信息项（不设阈值、如实报告）**：`naive_weighted_sum = Σ w_i·leg_natural_i` 与 combined_net 的差 `netting_carry_gap`。该差**真实非零**，来源：(a) 跨腿同 session 反向订单净额化省费；(b) carry 归一分母用组合 net 而非单腿 net。玩具净额化测试定量验证了机制（组合费 0 vs 逐腿费之和 0.001）。**不得**把"Σw·腿net == combined_net"当恒等式断言——那会掩盖净额化语义。
- 对账表逐月给出 gross/carry/internal_cost/boundary_charge/carry_in/turnover，满足"现金对冲融资借券费用逐项对账"中本口径涵盖的部分（融资/借券属 P0-3，未入账，已在 semantics 声明）。

## 6. 参数与窗口
- LEGS=["core","small","wq40Q","neissQ","ipca"]；variant=("equal",1000,0.60)（等权、小盘1001–3000、核心信号cap60%，生产默认，不调参）。
- l5 = legs[LEGS].loc["2010-01-01":].dropna()（预期191月）；W=rolling_alloc(l5,"iv",warmup=60,reest=6)（vol_win=36 默认）；port=combined_net(holdings,W,cost=0.001).dropna()（预期131月，形成标签2015-01..2025-11）。
- 主窗=**实现月 2015-02-01..2025-12-31（131月）**。月数≠131 打 WARN 不静默。
- 复现软校验锚点（11-30文档，同一收益路径）：CAGR 5.14%±0.2pp、旧mean/std夏普1.687±0.02、MDD −3.87%±0.2pp；结果写入 config（reproduction_pass）。标签月 rf 超额夏普另算，仅作映射参考（预期~1.007）。
- 无随机性（iv 配比确定性）；无样本内选参（本脚本只复现，不选参）。

## 7. 运行命令与资源
```bash
# 玩具（已跑，PASS，不加载CRSP）
py -3.14 -B results/fiveleg_improvement_20261201/test_p01.py
py -3.14 -B results/fiveleg_improvement_20261201/p01_baseline.py --dry-run
# 全量（审查通过后才允许；重任务，须串行，防OOM）
py -3.14 -B results/fiveleg_improvement_20261201/p01_baseline.py
```
- 内存估计（全量）：build_legs 加载 CRSP 全量面板（~6560日×~3000股 close/ret/mcap/dollarvol/adjopen 多面板）+ alpha3/alpha4 特征帧，峰值约 **6–10 GB**（估计值，依据生产脚本同路径历史运行）；dry-run <200MB。
- 运行时间估计：全量约 20–60 分钟（单进程）；dry-run <2 秒。
- 输出目录：全量=本目录；dry-run=`dryrun/` 子目录。不与其他任务共享输出文件。

## 8. 单元测试清单（16例，全部通过，退出码0）
1. 手算3月×2腿组合net（carry归一+internal费+边界订单费，纯Python封闭形式）vs combined_net（atol 1e-12）。
2. carry边界：t1 carry 按 (1+net1) 归一后出现在 t2，t1 自身不含。
3. 跨腿同session反向订单净额化：组合费=0，naive加权差=+0.001（机制定量验证）。
4. rf超额夏普公式手算（ddof=1），且 ≠ 旧mean/std。
5. ddof 变异：误用 ddof=0 必抓（n=4 放大 √(4/3)）。
6. 实现月对齐：形成月 t 匹配 t+1 月 rf（各月 rf 不同，标签月错配必抓）。
7. rf 覆盖缺失 → ValueError（禁止静默错配）。
8. rf 日复利到月（跨月边界不串月）。
9. MDD 含起始净值1：[−20%,0,+1%] → −20%（不是0）。
10. MDD 后续峰值回撤手算。
11. 最长恢复期：恢复/右删失两分支。
12. CVaR 历史尾部手算。
13. 未来扰动：改未来 rf/收益，过去 excess 逐行不变。
14. 未来日度 rf 追加，过去月复利不变。
15. 玩具对账硬校验全项 <1e-10。
16. **故意植入错误 carry（+0.01）→ 对账 RuntimeError 必抓**（变异测试）。

已执行验证：`py_compile` 两文件通过；test_p01.py 16/16 OK（退出码0）；`--dry-run` ALL PASS（退出码0），玩具产物落盘 dryrun/ 并抽查数值正确。**未运行全量 build_legs。**

## 9. 相对生产实现的变化
- **零修改**：只读 import `holdings_ledger.{Month,book_series,combined_net}`（顶层，轻量）与 `exp_combo_methods.{build_legs,rolling_alloc}`（仅全量分支内延迟 import，dry-run 不触碰 CRSP/sklearn 依赖链）。
- 新增逻辑仅为：rf 月复利/实现月对齐、新口径指标、独立对账重构、口径映射、落盘与版本记录。对账重构是**独立第二实现**（字典订单簿），不复用 combined_net 内部代码，避免"自己验自己"。
- 已知限制（如实声明）：Compustat RESTATED（IPCA 腿非严格 as-reported PIT，继承生产现状）；2015+ 为伪OOS；纯多空口径未含现金 rf/融资/借券（P0-3）；realized_month 落盘为月末时间戳（how="end"，与 benchmark.py 约定一致）。

## 10. 提请审查者重点核查
1. §5 对账恒等式与 naive gap 的语义解释是否成立（尤其 book_series 桥接公式）。
2. 实现月 +1 映射与主窗 2015-02..2025-12 是否与预注册§1一致。
3. 复现锚点容差（±0.2pp/±0.02）是否合适；全量跑后若 WARN 的处置流程。
4. dry-run 产物与正式产物隔离、--force 覆盖保护是否满足§9。