# 附录 C · P03 与资本账本

冻结调用从 `exp_combo_methods.build_legs` 形成五腿账本，`rolling_alloc` 采用逆波动预算，暖机 60 月、每 6 月重估、波动历史 36 月。核心三信号为动量、日内动量和 52 周高点，单信号上限 60%，附 126 日目标波动及合成市场对冲。小盘隔夜反转覆盖市值秩 1001–3000。WQ40Q 为 Alpha40，NeissQ 为反向净发行，均按季调整。IPCA 冻结形成目标取自 `results/ipca_full_ols_holdings_20100101.csv`，重放只重新执行原价格资格筛选。

`holdings_ledger.target_book` 维持等待模型执行时钟期间的旧仓损益。小盘按次日开盘，其余四腿次日收盘。 `holdings_ledger.combined_net` 对同证券同执行场次取净头寸变动。 `p03_capital_ledger.build_ledger` 按冻结 PB 或 Reg T 资本参数计入四类利息、融资、借券、不可借成本及模型基差展期。按 `excess_total=total_net−ledger_rf` 计算超额收益，按 `NAV_t=NAV_(t−1)(1+total_net_t)` 累积总资本净值。 `standalone_trade_net_control` 使用不同分母和费率归属，适合做独立腿级诊断。正式回归只读取两条冻结组合超额收益。

