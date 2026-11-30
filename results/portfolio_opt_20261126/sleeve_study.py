"""Compare stock-level candidate sleeves with the published rolling-IV flagship."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from exp_combo_methods import LEGS, rolling_alloc
from exp_ff_exposure import realized_month
from holdings_ledger import combined_net

CANDIDATES = ("quiet_mom", "idio_vol", "pv_diverge")
COSTS_BP = (10, 20)
WEIGHTS = (.10, .05, .20)


def sharpe(values, axis=0):
    return np.sqrt(12) * np.mean(values, axis=axis) / np.std(values, axis=axis, ddof=1)


def interval(a, b, block=6, draws=5000):
    n = len(a)
    rng = np.random.default_rng(20261126)
    starts = rng.integers(0, n, size=(draws, int(np.ceil(n / block))))
    # A circular block does not underweight the stress dates at sample boundaries.
    ix = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    delta = sharpe(a[ix], axis=1) - sharpe(b[ix], axis=1)
    return np.quantile(delta, [.025, .975])


def run(legs, candidates, books):
    for name in CANDIDATES:
        if name not in candidates or name not in books:
            raise ValueError(f"Candidate holdings missing: {name}")
    legs = legs.loc["2010-01-01":, LEGS].dropna()
    weights = rolling_alloc(legs, "iv", warmup=60, reest=6).dropna()
    official = pd.read_csv(ROOT / "results/riskparity_baseline_series.csv",
                           index_col=0, parse_dates=True)["风险平价iv"].dropna()
    if not weights.index.equals(official.index) or len(official) != 131:
        raise ValueError("Unexpected flagship evaluation dates")
    # Flat-cost stress is exact at boundary executions only if no intramonth orders
    # were cached with their construction-time fee.
    for name in (*LEGS, *CANDIDATES):
        if any(abs(books[name][t].internal_turnover) > 1e-12 for t in weights.index):
            raise ValueError(f"{name} has intramonth turnover requiring stressed book rebuild")
    stats, series = [], []
    for bp in COSTS_BP:
        base = combined_net(books, weights, cost=bp/10000, details=True)
        if bp == 10:
            np.testing.assert_allclose(base.net, official, rtol=1e-10, atol=1e-12)
        base = realized_month(base)
        if not base.index.equals(pd.period_range("2015-02", "2025-12", freq="M")):
            raise ValueError("Unexpected realized dates")
        for candidate, share in [("flagship", 0)] + [(name, w) for name in CANDIDATES for w in WEIGHTS]:
            if share:
                alloc = weights * (1 - share)
                alloc[candidate] = share
                portfolio = realized_month(combined_net(books, alloc, cost=bp/10000, details=True))
            else:
                portfolio = base
            if not np.isfinite(portfolio.to_numpy()).all():
                raise ValueError(f"Invalid returns: {candidate}, {share}")
            series.append(portfolio.assign(candidate=candidate, share=share, fee_bp=bp))
            for label, sub in [("all", portfolio), ("through2020", portfolio.loc[:"2020-12"]),
                               ("from2021", portfolio.loc["2021-01":])]:
                a = sub.net.to_numpy()
                b = base.loc[sub.index, "net"].to_numpy()
                lo, hi = interval(a, b)
                wealth = np.cumprod(1 + a)
                dd = min(wealth / np.maximum.accumulate(np.r_[1., wealth])[1:] - 1)
                stats.append(dict(candidate=candidate, share=share, fee_bp=bp, window=label,
                                  n=len(a), first=str(sub.index[0]), last=str(sub.index[-1]),
                                  cagr=wealth[-1]**(12 / len(a)) - 1, sharpe=sharpe(a), mdd=dd,
                                  delta_sharpe=sharpe(a) - sharpe(b), ci_low=lo, ci_high=hi,
                                  mean_monthly_turnover=sub.turnover.mean(),
                                  annual_mean_fees=sub.cost.mean()*12))
    pd.concat(series).rename_axis("realized_month").to_csv(HERE / "sleeve_monthly.csv")
    table = pd.DataFrame(stats)
    table.to_csv(HERE / "sleeve_statistics.csv", index=False)
    print(table.loc[(table.fee_bp == 10) & table.share.isin([0., .10]) &
                    (table.window == "all")].to_string(index=False), flush=True)
    return table


if __name__ == "__main__":
    from exp_combo_methods import build_legs
    run(*build_legs(books=True))
