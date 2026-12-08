# Historical five-sleeve capital attribution

**PARTIAL PASS.** For each of the 131 realized months from February 2015 through December 2025, the simulation identifies funded sleeve trading and carry P&L and exact single-origin modeled trading costs. The remaining shared order cost and portfolio financing and income balances are explicit. PB and Reg T total return, net excess return and model NAV reconciled independently to the frozen series. Broker-grade attribution and unique sleeve capital charges remain unavailable.

## Monthly bridge

The unit is decimal share of beginning portfolio capital. Here annual percentage points are 12 times the arithmetic mean monthly contribution. Gross includes carry. Direct costs are shown as positive charges. Trade net below still precedes shared parent order costs and capital.

| Sleeve | Gross (annual pp) | Carry included (annual pp) | Direct costs (annual pp) | Trade net before shared costs (annual pp) | Mean formation allocation |
|---|---:|---:|---:|---:|---:|
| Core Momentum | 1.0960 | −0.0026 | 0.0046 | 1.0913 | 10.53% |
| Small Overnight Reversal | 0.4940 | −0.1924 | 0.1190 | 0.3749 | 8.39% |
| WQ40Q | 1.6234 | 0.0760 | 0.0243 | 1.5991 | 22.17% |
| NeissQ | 0.9382 | 0.0164 | 0.0022 | 0.9360 | 8.68% |
| IPCA sleeve | 1.6414 | 0.0325 | 0.0762 | 1.5652 | 50.22% |

The reconstruction covers 655 sleeve-months. Daily P&L captures stock positions and the Core synthetic market hedge, with old-book carry preserved by actual modeled clock. Target and marked positions already exist in the replay. The small sleeve trades at next open. The other four follow next close. The standalone natural trade-net control uses different denominators and fee/carry rules. Portfolio net excess subtracts RF once from portfolio total net. [Sleeve P&L](02_LEG_MONTHLY_PNL.csv) · [Capital usage](06_CAPITAL_USAGE_BY_LEG.csv) · [Source inventory](01_SOURCE_INVENTORY.csv)

The reconstructed children reconcile to all 418,093 nonzero modeled parent orders, including 227,611 single-origin and 190,482 shared. The annualized direct charge is 0.2264 pp and shared charge is 0.4984 pp. Internal offsetting avoided 0.1038 pp of annualized modeled charges compared with separate sleeve execution, already embedded in net spending. Portfolio net income after non-basis-roll charges averaged +1.0562 pp PB and +0.4961 pp Reg T. About 0.0060 pp per year in modeled basis/roll cost is associated with Core as sole future holder. The remaining account-level costs stay unallocated. [Direct costs](03_DIRECT_TRADING_COSTS.csv) · [Shared-order reconciliation](04_SHARED_ORDER_RECONCILIATION.csv) · [Portfolio costs](05_PORTFOLIO_COST_ATTRIBUTION.csv)

| Control | PB max absolute error | Reg T max absolute error |
|---|---:|---:|
| Monthly total net | 4.93e-16 | 4.82e-16 |
| Monthly net excess | 4.94e-16 | 5.25e-16 |
| Normalized NAV | 6.44e-15 | 4.00e-15 |

Ending normalized model NAV is 1.937208 PB and 1.822970 Reg T. Reconciliation subtracts the pooled shared trade charge and financing/capital costs, and adds modeled account income. It compares to booked series at each date and never needs a balancing plug. [Account bridge](07_PB_REGT_RECONCILIATION.csv) · [Residuals](08_UNALLOCATED_RESIDUAL_REGISTER.csv)

The IPCA sleeve's external characteristic-panel join matched 99.0519% of weighted exposure. This independent mapping diagnostic did not drive the portfolio marks or the monthly sleeve P&L and supplies no reason to reopen L18. Actual broker fills, daily capital accrual timestamps, actual borrow and sleeve collateral consumption remain missing. The frozen model reconciles even though the five fully capitalized sleeve net returns cannot be identified. [Limitations](09_ATTRIBUTION_LIMITATIONS.md)
