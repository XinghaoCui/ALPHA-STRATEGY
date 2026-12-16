# K6 逐日股数与现金压力审计

入口为 `daily.run(out, d, dates, panel, budgets, tier, ordinary, terminal, events, valid)`。独立代码审查、合成测试及正式回放已完成。[逐日账](out/daily.csv)共 10,896 行，[独立复算](out/audit.json)和[逐月汇总](release/daily_monthly.csv)均已生成。这是未决权益一直挂账的压力场景，不能据此确认实际交割。

## CSV 约定

主键 `mode,version,date`。每账户从 1,000,000 美元现金、零仓位开始。金额为美元，费用按支出正列，空头、应付、借券基数取正值，股数允许小数。除明确写明期初、交易或损益的列外，余额均为当日收盘后。预期四组各 2,724 行，形成日从 2015-01-30 至 2025-10-31，实现日从 2015-02-02 至 2025-11-28。

|类别|字段|
|---|---|
|标识| `mode` 为 fixed / stress，`bps` 为 10 / 20，`version` 为 V0 / V10，`date,month,formation_date,execution` 为交易日、实现月、形成日、执行日标志 |
|权益| `nav_open,nav,pnl,ret,error,cash_open,cash,long,short,market,future` |
|日收益输入| `rf,market_return,hedge_return` |
|收入与净变动| `stock_gain,delist_gain,market_gain,hedge_gain,interest,distribution` |
|支出| `financing,borrow,post_delist_borrow,roll,trade_fee,market_fee,hedge_fee` |
|交易| `requested,unfilled,unsized,blocked_stock,traded,signed_trade,market_transfer,future_trade,blocked_market,blocked_future` |
|退市新增| `new_receivable,new_payable,new_retired_basis,new_retired_shares,new_events,exit_long,exit_short` |
|退市存量| `receivable,payable,retired_basis,retired_shares,pending_events,retired_loans,retired_annual_fee` |
|其中事件收益未知| `unknown_events,unknown_receivable,unknown_payable,unknown_retired_basis`，属于上述存量，不可重复相加 |
|缺价和不可成交| `stale_long,stale_short,stale_count,missing_return_value,nontradable_value,ba_value,missing_factor_value` |
|资金| `loan,free_cash,restricted,shortfall,short_collateral,short_margin,future_margin,H,Q` |
|期初计费| `loan_open,shortfall_open,short_large,short_mid,short_small,retired_basis_open,retired_annual_fee_open,market_open,future_open` |

## 独立勾稽

按账户和日期排序，首日以初始余额为准。其余日的期初接上一日收盘。下式中相同名称按当日列读取。

```text
net_carry = interest - financing - borrow - post_delist_borrow - roll
fees = trade_fee + market_fee + hedge_fee
pnl = stock_gain + delist_gain + market_gain + hedge_gain + net_carry - fees
nav = cash + long - short + market + receivable - payable
error = nav - nav_open - pnl
ret = nav / nav_open - 1
cash = cash_open + net_carry + hedge_gain + distribution - signed_trade - market_transfer - fees
market = market_open + market_gain + market_transfer
future = future_open + hedge_gain + future_trade
delist_gain = new_receivable - new_payable - exit_long + exit_short
long - short = 前日股票净市值 + stock_gain - distribution - exit_long + exit_short + signed_trade
```

`distribution` 是普通损益中转入现金的部分，只能在现金桥加一次。期货名义不进资产，盯市进现金。应收、应付、退市借券基数、股数和事件数均为上日余额加当日新增。输入未提供付款或解除凭证，全部留账。零对价也保留事件计数和空头借券义务。按月复利 `ret` 得到总收益，扣同月复利 `rf` 一次得到超额收益。

## 形成和成交

- 证券列按 `d.close.columns` 的 PERMNO 排列。四张全期矩阵必须与 `d.close` 同轴。仅用首个形成日至最终实现日的切片。普通收益 `ordinary` 与事件收益 `terminal` 均为小数，未知用 NaN。`events` 独立指示当日退出，`valid` 由上游按当日 TR、正量、正收盘、非事件及复牌限制计算。事件时点与数据可得时间由上游保证，不能从末次报价推断退市。价格层仅用 [data_loader](../../data_loader.py) 分批读清洗表的日期、证券号、原价、股数因子和价格标志。未取清洗表的收益或退市日期。
- `panel` 为 130×5×10664 的独立腿单位目标，最后一列是签名期货名义。`budgets` 为 130×5，WQ40 为零。上游须将季中净发行目标还原至形成日市值，不能传入次日漂移权重。本层不重复还原，也不重估风险参数。同券先加总。V0、V10 分别投本户形成日实际 NAV 的 100%、90% 于主动组合，市场目标为 0%、10%。市价变动、费用和未决权益都会影响本户下次定股，不能线性拼接两个账户。
- 股数按形成日原价绝对值预定。无有效形成价、缺有效股数调整因子或形成日退出时，不给非零目标补价，保留原股数，计入 `unsized`。零目标可预定全平，仍需下一交易日实际可成交。拆股倍率为上次有效 `cfacshr` 除以当日有效值，同时调整库存与预定股数。未知倍率时保持股数，待出现新因子再按已知比值调整。执行日缺有效因子也禁止成交。
- 次日先计旧仓涨跌和事件，再按 `valid` 且原价为正、TR、非事件的收盘成交。无成交不收费，不在月内补单。`requested,unfilled` 按事件处理后外部股数差及形成日拆股调整价计量，均含无法定股的目标金额。`traded,signed_trade` 用执行价，分别为绝对成交额与买入减卖出。`blocked_stock` 为执行价下因资金不足被缩减的增仓额，工具受限额也按执行日计算。

## 风险、缺价与退市

`unknown_*` 只包含上游最后仍无终值的事件；四笔采用 −30% 插补的事件计入一般事件与估值，另在[来源表](out/lifecycle.json)披露。两类都没有用凭证确认收付。

日账以昨日收盘总权益为分母。旧仓跨月首日的利润归新月，新仓从成交后才参与涨跌。按带符号股数计价，价格上涨对空头为负，反之为正。市场代理赚 `mkt`，期货按 `mktrf` 盯市并滚动名义。可用 `market_open × market_return` 与 `future_open × hedge_return` 独立核对。上游 [Core 风险路径](../current_audit_20261216/signals.py) 的单位毛损益用前一日单位净值作日分母，首日用月初单位本金；交易净历史与含 PB 的资金账户各用自身分母。此处只核对传入目标的资金递推，无法由聚合余额证明目标的形成时钟。

直接复用 [stock_mark](../../research/task01_task02/ledger.py)。有普通收益时普通损益等于前市值乘收益，否则取拆股后市值变化。有价时分配代理为前值加普通损益减新市值，含价差舍入；无价有收益时只改估值，二者皆缺时保留拆股调整后的旧估值。缺价不会触发清仓。BA 可估值，不能成交。`stale_*` 按无原价的期末库存统计，其余缺失和不可成交金额也按期末绝对市值汇总，各类有重叠。

事件先计普通收益，再按退出市值乘以一加事件收益转入应收或应付。未知事件收益沿用退出估值，纳入 `unknown_*`，不推定损失比例。事件按持仓证券日计数。空头冻结退出股数绝对值及退出价格作为借券基数，退出估值为零时按拆股调整后的前价计算。冻结退出时的借券费档，从下一日开始计退市借券。不得再把退市收益计入普通收益。没有真实付款、换股或解除时钟，报告期末仍可能有大额未决余额。

## PB 资金和费用

沿用[技术报告 L04](../../research/task01_task02/TECHNICAL_REPORT_CN.md)和[准入规则](../../research/task01_task02/admission.py)，适配两档交易费。下式 L、S、B、F、C、A、P、M 分别表示多头、空头绝对额、退市借券基数、签名期货、净现金、应收、应付、市场余额。

```text
short_collateral = S + B
restricted = 1.15 × (S + B) + 0.10 × |F|
loan = min(0.85 × L, max(0, restricted - C))
free_cash = C + loan - restricted
shortfall = max(0, -free_cash)
H = nav - M - A - 0.15 × (L + S + B) - 0.10 × |F|
Q = C + 0.85 × L - 1.15 × (S + B) - 0.10 × |F|
H - Q = B - P
interest = (cash_open + loan_open) × rf
financing = loan_open × (rf + 0.005/252) + shortfall_open × 0.005/252
borrow = (0.005 × short_large + 0.015 × short_mid + 0.035 × short_small) / 252
post_delist_borrow = retired_annual_fee_open / 252
roll = |future_open| × 0.002 / 252
```

四个现金池均按 RF 计息，受限款已在毛现金中，模型贷款在净现金中已抵销。普通借券按当月形成日 `tier` 的 0、1、2 三档全额计费。先按 H、Q 较小者限制市场划转，再处理期货，旧保证金只加回一次，反向时先扣平仓费。股票先减后增，增仓按剩余额度共同缩放。已有缺口允许减险。市场费为划转绝对额的 1bp，股票和期货费分别为 `traded` 和 `abs(future_trade)` 乘以 `bps/10000`。

## 审查后自检

`test()` 仅构造合成数组，覆盖预定股数、拆股、报价与禁入、分配、无价收益、跨月缺价留仓、未知退出、零对价空头持续计费、V10 再平衡、前缀截断、Q 限额和期货反向。正式调用检查输入轴、收益、事件互斥、成交准入、余额桥及每日 0.000001 美元误差。另一路可按上式逐户复算 CSV，并检查每户 130 个执行日。汇总表不能还原逐券成交。

四户串行共用两个双精度价格矩阵和一个标志矩阵，主体约 0.49 GB，按 10 万行分批读取。外部四张矩阵只取切片视图，不复制整段。此为内存设计估计，未实测峰值。
