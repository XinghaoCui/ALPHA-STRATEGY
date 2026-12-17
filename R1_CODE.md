# AlphaLab｜四腿 R1 代码与复核说明

[下载组内源码包（ZIP，约 11 MB）](AlphaLab_R1_Code_20261217.zip) · [投资逻辑与答辩开场](results/r1_evidence_20261217/THESIS.md)

压缩包 SHA-256：`10195375e0a56e093c4107b3fa9f31e19412b7f2bfb0b243f30bf2eaadc34a04`。

**组内交接 · 2026-12-17 · four_iv_k6_r1**　主讲 **V10**，主动组合对照 **V0**。将整个压缩包解压到新目录，下文路径相对于与本说明同层的 `strategy_current.py`。只看结果直接打开 CSV；只查代码从第 2 节开始。

## 1　先看哪份文件

| 目的 | 文件 | 读法 |
|---|---|---|
| 对齐版本 | [正式月账](results/k6_repair_20261216/release/current_monthly.csv) · [正式汇总](results/k6_repair_20261216/release/current_summary.csv) | 2015-02 至 2025-11，130 个实现月。只引用 four_iv_k6_r1、fixed、full；单边 10 bp |
| 准备开场 | [投资假设与图](results/r1_evidence_20261217/THESIS.md) · [四腿完整规则](四腿交易策略完整说明.md) | V0 追求低市场暴露、低波动和正超额收益，仍有亏损风险；V10 每月配 90% V0 和 10% 市场总收益 |
| 解释四腿 | [经济机制与反例](results/r1_evidence_20261217/MECHANISMS.md) · [检验结果](results/r1_evidence_20261217/mech/summary.csv) | 区分信号预测、组合贡献和风险分散 |
| 回答为什么这样选 | [参数与反证](results/r1_evidence_20261217/PARAMETERS.md) · [早期选 K](results/k6_repair_20261216/out/gate.json) | 早期比较、沿用规则及风险预算分开讲。2015 年后仅作开发历史评价 |
| 核对贡献和表现 | [消融和收益归因](results/r1_evidence_20261217/README.md) · [净值图](results/k6_repair_20261216/release/wealth.png) · [FF6](results/k6_repair_20261216/release/ff6.csv) | 留现金与重配是两种反事实；回归表含 NW 3/4/5 阶 |
| 核对执行 | [R1 修复与复现顺序](results/k6_repair_20261216/README.md) · [独立复算](results/k6_repair_20261216/out/audit.json) · [20 bp 压力月账](results/k6_repair_20261216/release/stress_monthly.csv) | 查退市日、缺报价续持、跨月入账、净额交易，以及尚未核实的结算和数据限制 |

**版本指纹（直接摘自正式汇总）**：V0 复合年化 6.844%、超额夏普 1.5082；V10 复合年化 7.664%、超额夏普 1.8034。月账的 `v0`、`v10`、`mkt`、`rf` 均为小数收益。先用净总收益减当月 RF，再以月超额均值除以样本标准差、乘 √12。四个权重字段以 V0 为分母；V10 的对应本金比例再乘 0.9。

## 2　从信号追到月账

[正式入口](strategy_current.py) → [准备数据与训练](results/k6_repair_20261216/prepare.py) → [构造目标](results/k6_repair_20261216/orders.py) → [组合回放](results/k6_repair_20261216/run.py) → [独立复算](results/k6_repair_20261216/verify.py) → [发布](results/k6_repair_20261216/delivery/publish.py)。这是代码阅读顺序；已有月账无需重跑。

| 模块 | 重点代码 | 核对要点 |
|---|---|---|
| 股票池与时钟 | [data_loader](data_loader.py)、[factors.prepare](factors.py)、[事件处理](research/task01_task02/events.py)、[原始行情](research/task01_task02/raw_market.py) | 月末取符合条件的前 3,000 只，下一交易日收盘执行。按 PERMNO 对齐 |
| Core V2 | [原始信号](results/current_audit_20261216/signals.py)、[core_scores](fiveleg_current.py)、[评分设计](results/core_ablation_20261214/design.py)、[orders.core](results/k6_repair_20261216/orders.py) | I、H 打分，M 只筛资格。126 日估波，目标 12%，上限 1.5 倍；36 月 β 对冲仅用于 Core。正式构单要求 σ 正且 β 有限 |
| IBES6 | [快照](research_ibes_alpha.py)、[revision.load / _base](results/four_sleeves_20261214/revision.py)、[分位规则](research_ibes_fiveleg_ablation.py) | 上下修人数差除以分析师人数，近 6 月至少 3 期且当期有效，严格取上下 20% |
| 季度净发行 | [shares / issuance / targets](results/four_sleeves_20261214/universe.py)、[orders.quarter](results/k6_repair_20261216/orders.py) | 拆股调整股数的负对数变化，含首尾 252 交易日，季末双侧十分位，季中延续库存 |
| OLS18 + IPCA6 | [特征](characteristics.py)、[财报修正](results/ipca_channels_20261215/financial.py)、[train_set / fit_and_gate](results/k6_repair_20261216/prepare.py)、[风险与持仓](results/ipca_channels_20261215/model.py)、[组合求解](ipca_portfolio.py) | OLS 用 64 个满秩月估计相对收益；IPCA 用 65 个月估计共同风险。冻结模型，K=6；[训练逐月记录](results/k6_repair_20261216/out/training.csv) |
| 配权、交易与资金 | [sleeve_weights](strategy_current.py)、[rolling_alloc](exp_combo_methods.py)、[replay](results/k6_repair_20261216/run.py)、[成交](results/quote_settlement_20261215/execution.py)、[PB 账本](results/fiveleg_improvement_20261201/p03_capital_ledger.py) | 四腿各自净交易损益，预热 60 月、回看 36 月、半年重配。先合并各腿同证券订单再扣成本。V10 外层为固定市场配置 |

**如何辨认旧代码**：五腿命名的模块为历史共用实现；R1 没有 WQ40，IBES 用自己的风险史。旧脚本中的默认参数、示例以及旧版结果只用于追溯，最终以正式入口和 R1 回放的实际传参为准。

## 3　因子检验和选参代码

- **横截面检验**：[factor_eval.py](factor_eval.py) 提供远期收益、Rank IC、分组与换手工具；[mechanism.py](results/r1_evidence_20261217/mechanism.py) 是 R1 机制检验，重点看 stock_tests、issue_tests、summarize。前者的通用默认示例不能代替 R1 账户。
- **早期比较**：[七组 Core 和风险网格](results/core_ablation_20261214/run.py)、[Core 采纳记录](results/core_choice_20261215/REPORT.md)、[各信号候选](results/four_sleeves_20261214/study.py)、[候选排名](results/four_sleeves_20261214/out/selection.csv)、[K 值复核](results/k6_repair_20261216/check_early.py)。IBES6 和净发行 252 日是沿用规格，不能概括成所有参数均为训练第一。
- **组合检验**：[消融方案与贡献分摊](results/r1_evidence_20261217/run.py)、[独立复核](results/r1_evidence_20261217/verify.py)、[统计与图表](results/r1_evidence_20261217/publish.py)、[比较工具](compare_strategy.py)。[机制复算](results/r1_evidence_20261217/mech/audit.json) 与 [组合复算](results/r1_evidence_20261217/out/audit.json) 分别记录复核范围。

## 4　读取已有结果与完整重建

**直接读表**：无需 Python 或原始数据库。若已有研究环境，在解压根目录的 PowerShell 中运行以下只读命令，读取附带的发布表并核对签名与权重：

```powershell
py -3.14 -B -X utf8 -c "import strategy_current as s; x=s.monthly(); print(s.BASELINE, len(x), x.index[0], x.index[-1]); print(x[['v0','v10','rf','mkt']].head())"
```

预期首行：`four_iv_k6_r1 130 2015-02 2025-11`。另可调用 `monthly(stress=True)`、`risk_history()`、`evidence()`。直接运行 strategy_current.py 只定义接口。原环境为 Windows、Python 3.14.4；[依赖版本](results/r1_evidence_20261217/requirements.txt)记录主要直接依赖，供独立环境参考，未锁定所有传递依赖。

**完整重建**：组内需另备授权的 CRSP、Compustat、IBES、FF、原始退市事件、历史信号面板、旧模型缓存和冻结订单。具体文件与摘要见 [R1 输入](results/k6_repair_20261216/out/manifest.json)、[机制输入](results/r1_evidence_20261217/mech/manifest.json) 和 [组合输入](results/r1_evidence_20261217/out/manifest.json)。其中 `old_model_cache` 指系统临时目录的 `alpha-ipca6-exposure-20261215.npz`；机制和消融还需 `output/k6_repair_20261216/`。组内完整仓库的独立副本按 R1 报告末节操作，保留原签名与归档，单进程串行。正式入口已切换到 R1，发布前的历史入口留在 snapshot.py。

**包的范围**：原目录结构的源码、必要配置、已完成的汇总证据和图表；不含授权原始数据、逐证券缓存与未完成实验。历史材料中指向完整仓库的项目日志、部分二级链接需回原仓库查看。研究结果仍受财报历史版本、IBES 链接、结算和可借性限制。仓库参考提交 `82beda6b091c1aab85ce4392213b2bb3e99dea2f`，另含本地投资假设说明和配图。包内文件版本见压缩包中的 `SHA256SUMS.txt`。
