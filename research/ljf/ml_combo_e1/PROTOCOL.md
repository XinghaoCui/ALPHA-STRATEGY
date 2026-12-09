# E1 预登记协议：用机器学习合成可解释的经典股票特征（Gu-Kelly-Xiu 2020 风格）

登记日期：2026-11-26。本文件在验证期调参与检验期评估之前写定，sha256 记入
`PROTOCOL.sha256`。验证期选出的超参数和全部脚本的 sha256 另记入 `FREEZE.json`
（在看检验期结果之前生成）。检验期脚本 `run_test.sh` 读取检验期标签前会校验这两份记录。

## 1. 问题

把约 26 个有文献依据、有经济含义的已知特征，用三种模型合成为下月收益的截面预测，
检验两件事：
1. 合成后的多空组合在 2000–2025 年是否扣成本后仍有 FF6 alpha，以及在同学的动量组合
   `core_net` 之外是否还有增量；
2. 模型主要依赖哪些已知异象，重要性是否随年代漂移，能否用平实的话解释。

机器学习在这里只是“合成器”，不从原始数据里挖新公式。

## 2. 数据与股票池

- 数据：`class/work_full/Data`（CRSP 日频 1958–2025，Compustat 年报）。
- 股票池：直接调用同学的 `factors.prepare(top_univ=3000)`：每个月末，交易所代码属于
  NYSE/AMEX/NASDAQ（exchcd 1/2/3），原始收盘价绝对值不低于 5 美元，按 `mvel1`（前一日
  市值）取前 3000 只。
- 股票池规模（实测，年均）：1963 年约 1500 只，1960–70 年代约 1600–2200 只（只有 NYSE/AMEX），
  1983 年起逐步到 3000 只。本数据里 NASDAQ 在 1983 年前没有 `adjclose`，`prepare` 的
  `close.notna()` 条件把它们排除；这是沿用同学股票池的结果，不另作改动。因此训练期前 20
  年实际上是 NYSE/AMEX 大中盘股。
- 样本：建仓月末 t 从 1963-01 开始。
- 标签：下月收益 `fwd`，用同学的 `factor_eval.forward_returns`（t 到 t+1 的日度 tot_ret
  复利，含退市收益）。训练目标为 `fwd` 在当月股票池内的截面秩，线性映射到 [-1, 1]。
- 不使用开盘价、最高价、最低价（1963–1991 年开盘价缺失，NASDAQ 最高/最低价在 1980
  年代覆盖不全）。

## 3. 特征（26 个）及预处理

所有特征在月末 t 只用 t 当日及以前的数据。日窗口按交易日计。

| 特征 | 定义 | 文献 | 所属异象族 |
|---|---|---|---|
| mom12_1 | close[t-21]/close[t-252]-1（同学 `raw_momentum`） | Jegadeesh & Titman (1993) | 中期动量 |
| mom6_1 | close[t-21]/close[t-126]-1 | Jegadeesh & Titman (1993) | 中期动量 |
| mom12_7 | close[t-147]/close[t-252]-1 | Novy-Marx (2012) | 中期动量 |
| high52 | close[t]/过去 252 日最高收盘价（至少 120 个观测） | George & Hwang (2004) | 中期动量 |
| indmom | 股票所在两位 SIC 行业过去 6 个月的市值加权收益（至少 5 只） | Moskowitz & Grinblatt (1999) | 中期动量 |
| rev1 | close[t]/close[t-21]-1（同学 `short_term_reversal`） | Jegadeesh (1990) | 短期反转 |
| lt_rev | close[t-252]/close[t-756]-1，约第 t-36 到 t-13 月 | De Bondt & Thaler (1985) | 长期反转 |
| seas | 过去第 1–5 年同一日历月（即下月对应月份）月收益均值（至少 3 个） | Heston & Sadka (2008) | 季节性 |
| beta | 过去 252 日日度超额收益对市场超额收益的 CAPM beta（至少 120 个） | Fama & MacBeth (1973)；Frazzini & Pedersen (2014) | 风险与波动 |
| vol1m | 过去 21 日日收益标准差（至少 15 个） | Ang, Hodrick, Xing & Zhang (2006) | 风险与波动 |
| ivol | 过去 21 日对 FF3 日度因子回归的残差标准差（至少 15 个） | Ang, Hodrick, Xing & Zhang (2006) | 风险与波动 |
| maxret | 过去 21 日最大日收益 | Bali, Cakici & Whitelaw (2011) | 风险与波动 |
| skew12m | 过去 252 日日收益偏度（至少 120 个） | Harvey & Siddique (2000)；Boyer, Mitton & Vorkink (2010) | 风险与波动 |
| size | log(mvel1) | Banz (1981) | 规模与流动性 |
| turn | 过去 63 日平均日换手率 vol/shrout（至少 40 个） | Datar, Naik & Radcliffe (1998) | 规模与流动性 |
| std_turn | 过去 63 日日换手率标准差 | Chordia, Subrahmanyam & Anshuman (2001) | 规模与流动性 |
| amihud | 过去 252 日 abs(ret)/成交额（百万美元）均值（至少 120 个） | Amihud (2002) | 规模与流动性 |
| dolvol | log(过去 63 日平均日成交额) | Brennan, Chordia & Subrahmanyam (1998) | 规模与流动性 |
| zerotrade | 过去 252 日零成交量天数占比 | Liu (2006) | 规模与流动性 |
| bm | 账面权益/月末市值；BE = ceq(缺则 seq) + txditc - pstk，BE<=0 记缺失 | Rosenberg, Reid & Lanstein (1985)；Fama & French (1992) | 价值与杠杆 |
| ep | ib/月末市值 | Basu (1977) | 价值与杠杆 |
| lev | lt/at | Bhandari (1988) | 价值与杠杆 |
| gp | (sale - cogs)/at | Novy-Marx (2013) | 盈利 |
| ag | at/at_上一财年 - 1 | Cooper, Gulen & Schill (2008) | 投资与发行 |
| issue | 拆股调整后股本 (csho·ajex) 年增长率 | Pontiff & Woodgate (2008) | 投资与发行 |
| accr_bs | 资产负债表应计：[(Δact-Δche)-(Δlct-Δdlc-Δtxp)-dp]/at_上一财年；Δdlc、Δtxp 缺失记 0 | Sloan (1996) | 应计 |

说明：
- 成交量类（turn、std_turn、amihud、dolvol、zerotrade）对 NASDAQ 成交量做 Gao & Ritter
  (2010) 重复计数调整：2001-02 前除以 2，2001-02 至 2001-12 除以 1.8，2002–2003 除以 1.6。
  NASDAQ 在 1973–1982 年无成交量数据，但这些年 NASDAQ 本来就不在股票池里（见第 2 节），
  所以成交量缺失比例实测只有约 1%。
- 现金流应计 `(ni-oancf)/at` 在 1988 年前没有 `oancf`，在训练期几乎全缺，所以改用资产
  负债表应计。
- 基本面口径同同学 `characteristics.py`：年报在 datadate+6 个月后才可用，月末 as-of
  合并，报告期距 t 超过 549 天视为过期（`data_loader.merge_comp_crsp`）。基本面是重述后
  数据，不是真正的时点数据，这一点照实说明。
- 预处理：每月在股票池内把每个特征的非缺失值做秩变换，线性映射到 [-1, 1]；缺失值填 0，
  即当月截面中位数。
- 缺失指示（8 个）：7 个基本面特征各一个（`m_bm` 等）；成交量类合用一个 `m_volume`
  （按 turn 是否缺失）。模型输入共 26 + 8 = 34 列。

## 4. 时间切分（按建仓月 t）

| 阶段 | t 范围 | 用途 |
|---|---|---|
| 训练 | 1963-01 .. 1989-11 | 拟合 |
| 验证 | 1990-01 .. 1999-12 | 只用于选超参数和早停 |
| 检验 | 2000-01 .. 2025-11 | 只做一次最终评估 |

- 1989-12 这一个月不进训练，作为训练与验证之间的间隔（其标签 1990-01 的收益已在验证
  期）。
- 检验期逐年扩展窗口重训：预测 Y 年各月时，用 t 在 1963-01 .. (Y-1)-11 的全部样本重新
  拟合，保证所用标签在 Y-1 年底前都已实现。超参数、LightGBM 树棵数、网络训练轮数全部
  固定为验证期选定值，重训时不早停、不调参。
- 演练：在看检验期之前，用同一套逐年重训代码在 1990–1999 跑一遍完整评估链（只用验证期
  数据，标记为“演练”，不作为结果）。

## 5. 模型与超参数网格

三个模型的输入（34 列）和目标（下月收益截面秩）相同。

1. **Ridge**（sklearn `Ridge`，带截距）：alpha ∈ {1, 10, 100, 1e3, 1e4, 1e5, 1e6}。
2. **LightGBM 4.7.0**（`envs/alpha_class`）：objective=l2，learning_rate=0.05，
   bagging_fraction=0.8，bagging_freq=1，lambda_l2=1，max_bin=63，seed=0，deterministic；
   网格 num_leaves ∈ {7, 31, 127} × min_data_in_leaf ∈ {500, 5000} × feature_fraction ∈
   {0.5, 0.9}，共 12 组。每组最多 3000 棵，在验证集 l2 上早停（100 轮不改善即停），记下
   最佳棵数。
3. **NN3**（PyTorch CUDA，`envs/alpha_class_gpu`，RTX 5090）：34→32→16→8→1，每个隐层后接
   BatchNorm 和 ReLU；Adam，MSE + L1 权重惩罚，batch 10000，最多 100 轮，验证集 MSE 连续
   5 轮不改善即早停。网格 lr ∈ {1e-3, 1e-2} × L1 ∈ {1e-5, 1e-4, 1e-3}，共 6 组。每组 10 个
   随机种子（0–9），预测取 10 个种子的平均。检验期重训轮数固定为所选组 10 个种子最佳轮数
   的中位数。

**选择准则（三模型相同）**：验证期（1990–1999）每月预测值与下月收益的截面 Spearman
相关（RankIC）的均值，取最大者。选择只看这一个数，不看验证期组合收益。

## 6. 组合与评价

- 每月按预测值在股票池内分十组（`rank(method="first")` 后 `qcut`），做多第 10 组、做空
  第 1 组。等权与市值权（权重为 t 时的 mvel1）两个版本。
- 选股只用 t 时信息：不按下月收益是否存在筛股票，下月收益缺失记 0（对应同学的
  `pit_selection=True`）。
- 换手：`to = τL + τS`，每腿 τ = Σ|Δw|/2（目标权重差）。等权直接调用同学的
  `factor_eval._leg_to`；市值权用目标权重差。每月净收益 = 毛收益 - 2 × 10bp × to_t，与
  同学 `core_net` 同口径。检验期第一个月按从零建仓计算换手。
- 报告（2000–2025 与 2010+ 两个区间，按建仓月 t 计）：月均收益、年化收益、年化波动、
  夏普、最大回撤、平均换手、毛与净两种口径；RankIC 均值与 t 值；十分组平均收益。
- FF6 alpha：调用 `class/analysis/ff6_alpha.py` 的 `forward_monthly_factors` 和 `regress`
  （Mkt-RF、SMB、HML、RMW、CMA、UMD，因子在 (t, t+1] 内复利）。Newey-West 滞后 4 为主，
  滞后 3、5 作稳健性。
- 与同学策略的相关性：`work_legacy/results/new_baseline_components.csv` 中的
  core_net、smallcap_on_rev_net、wq40_net、ipca_olsmu_net、total_new。该文件从 2004-01
  开始，所以相关性和增量检验只在 2004-01..2025-11 与 2010+ 上做。
- 增量检验：ML 多空净收益对 FF6 + core_net 回归，看截距；另报 FF6 + total_new 作为补充。

**主要指标（事先指定，避免事后挑选）**：三个模型各自的**等权十分组多空净收益在
2000–2025 的 FF6 alpha 及 NW(4) t 值**。主要比较为 LightGBM、NN3 相对 Ridge。其余（市值权、
2010+、增量检验）为次要指标，全部照实报告。

**判断标准（事先写定）**：
- “有效”：主要指标 t > 2，且增量检验（FF6 + core_net，2004–2025，等权）截距 t > 2。
- “非线性有价值”：LightGBM 或 NN3 的主要指标 alpha 高于 Ridge，且检验期 RankIC 高于
  Ridge。否则结论为“线性合成已足够”。
- “可解释”：置换重要性前五的特征都属于第 3 节列出的已知异象族，偏依赖方向与文献一致或
  能说明不一致的原因。

## 7. 可解释性

- 置换重要性：每个检验年用当年模型、当年数据，在**每个月截面内**打乱某一特征（基本面
  特征连同它的缺失指示一起打乱），度量月均 RankIC 的下降，重复 2 次取平均。另按第 3 节的
  10 个异象族整族打乱。
- 偏依赖：每年从当年数据抽 5000 行，把某一特征依次设为 [-1, 1] 上 21 个点，取平均预测。
  画置换重要性前五特征，按检验期前、中、后三段分别画线。
- LightGBM 另算 SHAP（`predict(pred_contrib=True)`）的逐年 mean(abs(SHAP))。
- Ridge 报逐年系数。
- 重要性漂移：前后两半段平均重要性的秩相关、逐年重要性向量两两秩相关的均值、各段前五。

## 8. 执行与“只看一次”

1. `build_features.py` 生成特征与标签；2000 年以后的标签单独存 `labels_test.parquet`。
   特征自检只看覆盖率和 1999 年及以前的单特征 RankIC。
2. 写本协议并记哈希。
3. `fit_linear_gbm.py --phase val`、`fit_nn.py --phase val`：验证期选超参数。
4. `--phase pseudo` 和 `evaluate.py --phase pseudo`：在 1990–1999 演练整条链。
5. 生成 `FREEZE.json`（所选超参数、全部脚本与选择结果文件的 sha256）。
6. `run_test.sh` 一条命令跑完检验期（三个模型的逐年重训、预测、解释、评价、作图）。
7. 检验期结果只读不改。

**修 bug 的规则**：如果 `run_test.sh` 在写出任何检验期指标之前报错退出，可以修复报错
（不得改模型、特征、超参数、切分和评价定义）后重跑，并在报告中写明。一旦检验期指标文件
已经生成并被查看，任何改动都作为新实验（E1b 等）另行登记，原结果原样保留并如实报告。

## 9. 运行环境

- CPU：`envs/alpha_class`（Python 3.13，pandas 3.1.1，numpy 2.5.5，scikit-learn 1.9.1，
  LightGBM 4.7.0）。
- GPU：`envs/alpha_class_gpu`（PyTorch CUDA 12.8 版），本机 RTX 5090。
- 全部计算在本机完成，不用远程机器，数据不出本机。
