"""Fixed capital multiples on two published portfolios, with monthly financing."""
import argparse
import pickle
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from exp_combo_methods import LEGS, build_legs
from exp_ff_exposure import realized_month
from holdings_ledger import combined_net

BASE = "iv36_6m"
METHODS = (BASE, "bounded_minvar36")
CAL = pd.period_range("2015-02", "2025-12", freq="M")


def cagr(logs, axis=None):
    return np.expm1(np.mean(logs, axis=axis) * 12)


def bootstrap_indices(n):
    rng = np.random.default_rng(20261126)
    starts = rng.integers(0, n, size=(5000, (n + 5) // 6))
    return ((starts[:, :, None] + np.arange(6)) % n).reshape(len(starts), -1)[:, :n]


def run(books):
    legs = pd.read_csv(HERE / "alloc_weights.csv", parse_dates=["formation_date"])
    refs = pd.read_csv(HERE / "alloc_monthly.csv")
    refs["realized_month"] = pd.PeriodIndex(refs.realized_month, freq="M")
    daily = pd.read_parquet(ROOT / "Data/ff_factors_daily.parquet", columns=["date", "rf"])
    daily = daily.set_index("date").sort_index().rf
    if daily.index.has_duplicates or daily.isna().any():
        raise ValueError("Invalid daily risk-free rate")
    rf = (1 + daily).groupby(daily.index.to_period("M")).prod().sub(1).loc[CAL]
    if not rf.index.equals(CAL):
        raise ValueError("Risk-free rate coverage")
    expected = pd.read_csv(ROOT / "results/riskparity_baseline_series.csv", index_col=0,
                           parse_dates=True)["风险平价iv"].dropna()
    outputs, stats = [], []
    for method in METHODS:
        w = legs.loc[legs.method == method].set_index("formation_date")[LEGS]
        np.testing.assert_allclose(w.sum(axis=1), 1., atol=1e-8)
        if not w.index.equals(expected.index) or any(
                books[leg][t].internal_turnover != 0 for leg in LEGS for t in w.index):
            raise ValueError("Unexpected dates or intramonth turnover")
        for bp in (10, 20):
            target = refs[(refs.method == method) & (refs.fee_bp == bp)].set_index("realized_month").net
            base = refs[(refs.method == BASE) & (refs.fee_bp == bp)].set_index("realized_month").net
            assert base.index.equals(CAL) and target.index.equals(CAL)
            for leverage in (1., 1.25, 1.5):
                for spread in ((.01,) if leverage == 1. else (.01, .03)):
                    finance = (leverage - 1.) * (rf + spread / 12.)
                    def charge(t, orders):
                        return orders.abs().sum() * bp / 10000 + finance.loc[t.to_period("M") + 1]
                    ledger = realized_month(combined_net(books, w * leverage, cost=bp / 10000,
                                                        order_cost=charge, details=True))
                    if not ledger.index.equals(CAL) or not np.isfinite(ledger.to_numpy()).all():
                        raise ValueError("Invalid levered ledger")
                    if leverage == 1.:
                        np.testing.assert_allclose(ledger.net, target, rtol=1e-10, atol=1e-12)
                        if method == BASE and bp == 10:
                            np.testing.assert_allclose(ledger.net, expected, rtol=1e-10, atol=1e-12)
                    ledger["financing"] = finance
                    ledger["trade_cost"] = ledger.cost - finance
                    np.testing.assert_allclose(ledger.trade_cost, 2*ledger.turnover*bp/10000, atol=1e-12)
                    outputs.append(ledger.assign(method=method, leverage=leverage, spread=spread, fee_bp=bp, rf=rf))
                    for window, p in [("all", ledger), ("through2020", ledger.loc[:"2020-12"]),
                                      ("from2021", ledger.loc["2021-01":])]:
                        a = np.log1p(p.net.to_numpy())
                        b = np.log1p(base.loc[p.index].to_numpy())
                        own = np.log1p(target.loc[p.index].to_numpy())
                        ix = bootstrap_indices(len(a))
                        boot = cagr(a[ix], 1)
                        lo, hi = np.quantile(boot - cagr(b[ix], 1), [.025, .975])
                        lo_own, hi_own = np.quantile(boot - cagr(own[ix], 1), [.025, .975])
                        nav = np.exp(a.cumsum())
                        dd = (nav / np.maximum.accumulate(np.r_[1., nav])[1:] - 1).min()
                        stats.append(dict(method=method, leverage=leverage, spread=spread, fee_bp=bp,
                                          window=window, months=len(p), cagr=cagr(a), mdd=dd,
                                          sharpe=p.net.mean()/p.net.std()*np.sqrt(12),
                                          delta_iv=cagr(a)-cagr(b), ci_iv_low=lo, ci_iv_high=hi,
                                          delta_own=cagr(a)-cagr(own), ci_own_low=lo_own, ci_own_high=hi_own,
                                          annual_mean_financing=p.financing.mean()*12,
                                          annual_mean_trade_cost=p.trade_cost.mean()*12))
    pd.concat(outputs).rename_axis("realized_month").to_csv(HERE / "growth_financing_monthly.csv")
    pd.DataFrame(stats).to_csv(HERE / "growth_financing_stats.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, help="Trusted local build_legs cache")
    cache = parser.parse_args().cache
    if cache is None:
        run(build_legs(books=True)[2])
    else:
        with cache.open("rb") as source:
            run(pickle.load(source)[2])
