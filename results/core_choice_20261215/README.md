# Core V2｜五腿时期的版本记录，2026 年 12 月 15 日

> Core V2 继续使用。以下账户和五腿接口供复现。现行策略见[四腿说明](../../四腿交易策略完整说明.md)与[正式入口](../../strategy_current.py)。

[正式汇总](out/current_summary.csv) · [正式月账](out/current_monthly.csv) · [选择和解释](REPORT.md) · [本次决策口径](PROTOCOL.md) · [版本记录](out/decision.json) · [研究入口](../../fiveleg_current.py)

两份正式表仅含修正后的研究基准。月账中五腿预算使用 V0 资金作分母；V10 的五腿资金占总资本 90%。旧研究目录有多种对照，请按版本号区分。

## 怎么接入

- 新研究使用 `fiveleg_current.core_scores(z, component_pnl)`，返回 V2 分数和当月内部权重。输入原版截面标准分字典 `m/i/h`，三张表需有相同的月末形成日和证券列。M 仅用于可得性筛选。成分风险史传原[分量多空毛损益](../window_layer_20261204/window_layer_signal_component_returns.csv)，按**形成日**编号，收益下月实现。提供每个打分时点前至多 36 个月的完整滚动历史，每项至少 24 个有效月；当期标记的未来收益无需提供。评分入口用于预热完成后的月份。
- 复用原来的[股票目标与执行](../four_sleeves_20261214/universe.py)及[缩放和对冲](../four_sleeves_20261214/books.py)。按价格动量可得的原池、月末上下十分位、组内等权、次收盘执行。估波和对冲从新持仓重算。原研究全历史重建含预热时使用[双版本回放](../ibes_own_risk_20261214/backtest.py)的 `ih` 分支，原版为 `core`。
- 外层传 `fiveleg_current.sleeve_weights(realized_net)`：只接受 `ih, ibes, pit, neissQ, ipca`，单腿自然月净损益按**实现月**编号，从 2010-02 连续至决策月。复用 [36 月逆波动预算](../../fiveleg_ibes_allocation.py)。输出仍为五个标准资金槽位，`core` 对应 IH，`wq40Q` 对应时点版，IBES 使用自身风险。形成日和实现月两种时间标签不能混用。
- [已审计组合月账](../ibes_own_risk_20261214/out/monthly.csv)中 `ih_pit_ibes_10` 为当前研究默认，`core_pit_ibes_10` 为同口径对照。V0 指五腿 PB 总资本，V10 指 90% V0 加 10% 美国市场总收益。旧文档的“生产”和“挑战者”对应其登记日，旧入口继续供原研究复现。

## 复核

在项目根目录依次运行以下命令。复核依赖原月度账本和本地已授权的联合窗口标准分面板。逐证券数据不入库。原始回放与限制见[核心消融](../core_ablation_20261214/REVIEW.md)、[四腿复核](../four_sleeves_20261214/REPORT.md)和[五腿自身风险](../ibes_own_risk_20261214/REVIEW.md)。

```powershell
py -3.14 -B -X utf8 -m unittest results.core_choice_20261215.test_choice
py -3.14 -B -X utf8 -m results.core_choice_20261215.review
py -3.14 -B -X utf8 -m results.core_choice_20261215.audit
py -3.14 -B -X utf8 -m results.core_choice_20261215.plot
```

[汇总](out/summary.csv)中收益、成本、仓位均以小数计。gross_ls 含市场对冲和跨月等待；trading、borrow 记负贡献；other_pb 包括现金利息减 RF、融资、不可借与期货成本。五项之和等于年化算术超额。独立腿报告内部权重与缩放，组合汇总不将历史回放的外部占位乘数当作内部缩放。组合预算以组合总资本为分母。[重抽](out/pairs.csv)和[删年](out/years.csv)方向均为 new 减 old；year_difference 是该自然年覆盖月份的复利收益差，leave_year_ds 是去掉该年后的夏普差。
