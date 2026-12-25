# AlphaLab | U.S. equity long–short research

How much does a stock selection model contribute when other signals already trade the same stocks? AlphaLab tests that question by combining four portfolios, netting their orders by security, and replaying the account with each portfolio removed in turn.

[Strategy definition](strategy_current.py) · [Monthly returns](results/k6_repair_20261216/release/current_monthly.csv) · [Ablation study](results/r1_evidence_20261217/README.md) · [中文策略说明](四腿交易策略完整说明.md)

## What the backtest found

The model portfolio used 18 characteristics to estimate returns and six latent factors to estimate risk. Removing it and reallocating its budget raised compound annual return from **7.66% to 9.82%**, but annual volatility more than doubled, from **3.02% to 6.33%**. Its main contribution in this experiment was diversification. The [full study](results/r1_evidence_20261217/README.md) also tests what happens when the unused capital stays in cash.

The table covers **130 months from February 2015 through November 2025**. Researchers reused this period during development. All results are simulated.

| Portfolio | Compound annual return | Annual volatility | Annualized Sharpe | Worst month-end drawdown |
|---|---:|---:|---:|---:|
| V10 at 10 bp per side | 7.66% | 3.02% | 1.80 | −1.51% |
| V10 at 20 bp per side | 7.18% | 3.03% | 1.65 | −1.67% |

V10 earned less than the U.S. equity market, which compounded at **13.97%** over the same months. Its estimated market beta was **0.08**. The [account metrics](results/k6_repair_20261216/release/metrics.csv) include financing and stock borrow estimates. Sharpe uses monthly returns above the risk-free rate. Month-end observations can miss losses within a month.

## From signals to trades

1. **Form positions.** Rank stocks on intraday momentum and proximity to the 52-week high, six months of analyst earnings revisions, and net share issuance. A fourth portfolio pairs ordinary least squares return forecasts with an instrumented principal component analysis (IPCA) risk model. [Signal definitions and counterexamples](results/r1_evidence_20261217/MECHANISMS.md)
2. **Allocate capital.** Every six months, weight the four portfolios by inverse volatility using the preceding 36 months of net trading results. This creates V0. Each month, V10 allocates 90% to V0 and 10% to the U.S. equity market. [Portfolio weights](strategy_current.py)
3. **Simulate execution.** Form targets at month-end and trade at the next session’s close. The simulator nets orders, carries positions through missing quotes, and accounts for delistings, cash and margin. [Order construction](results/k6_repair_20261216/orders.py) · [Execution](results/k6_repair_20261216/run.py) · [Independent checks](results/k6_repair_20261216/verify.py)

## Verify the published Sharpe ratio

Run this from the repository root with Python 3. It reads the published monthly returns using only the standard library.

```python
import csv
from math import sqrt
from statistics import mean, stdev

with open("results/k6_repair_20261216/release/current_monthly.csv", encoding="utf-8", newline="") as f:
    excess = [float(row["v10"]) - float(row["rf"]) for row in csv.DictReader(f)]

print(f"{len(excess)} months, Sharpe {sqrt(12) * mean(excess) / stdev(excess):.4f}")
# 130 months, Sharpe 1.8034
```

Rebuilding positions from scratch requires licensed CRSP, Compustat and I/B/E/S inputs. The [reproduction guide](R1_CODE.md) maps each step to its source files. Historical financial statement versions, securities lending and settlement remain sources of uncertainty.

In a [separate frozen-model replay](results/oos_2026_20261221/REPORT.md) from January through September 2026, V10 returned **6.25%** cumulatively and the market returned **11.69%**. Eight of those nine months used provisional I/B/E/S security links. This short window offers limited evidence about future performance.
