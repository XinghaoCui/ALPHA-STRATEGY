"""Compare four fixed trailing risk allocations using the official stock ledger."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(ROOT), str(HERE)]
from exp_combo_methods import LEGS, rolling_alloc
from exp_ff_exposure import realized_month
from holdings_ledger import combined_net
from sleeve_study import interval, sharpe

BASE = "iv36_6m"
METHODS = (BASE, "iv36_12m", "iv12_60", "downside36", "bounded_minvar36")


def inverse_risk(variance):
    x = variance.to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x <= 0).any():
        raise ValueError("Nonpositive or missing risk estimate")
    inv = 1 / np.sqrt(x)
    return inv / inv.sum()


def weights_for(legs, method):
    if method in (BASE, "iv36_12m"):
        return rolling_alloc(legs, "iv", warmup=60, reest=6 if method == BASE else 12).dropna()
    if method not in METHODS:
        raise ValueError(method)
    weights = pd.DataFrame(index=legs.index[60:], columns=legs.columns, dtype=float)
    for k in range(60, len(legs), 6):
        # At the first formation only 59 settled observations are available.
        history = legs.iloc[:k - int("small" in legs.columns)]
        recent = history.tail(36)
        if method == "iv12_60":
            w = inverse_risk((history.tail(12).var() + history.tail(60).var()) / 2)
        elif method == "downside36":
            w = inverse_risk(recent.clip(upper=0).pow(2).mean())
        else:
            iv = inverse_risk(recent.var())
            cov = recent.cov().to_numpy()
            cov = (cov + np.diag(np.diag(cov))) / 2
            cov /= np.mean(np.diag(cov))  # A positive scalar leaves the minimizer unchanged.
            lo, hi = .75 * iv, 1.25 * iv
            res = minimize(lambda x: x @ cov @ x, iv, jac=lambda x: 2 * cov @ x,
                           method="SLSQP", bounds=list(zip(lo, hi)),
                           constraints=[dict(type="eq", fun=lambda x: x.sum() - 1,
                                             jac=lambda x: np.ones_like(x))],
                           options=dict(ftol=1e-12, maxiter=500))
            w = res.x
            if (not res.success or not np.isfinite(w).all() or abs(w.sum() - 1) > 1e-8
                    or (w < lo - 1e-8).any() or (w > hi + 1e-8).any()
                    or w @ cov @ w > iv @ cov @ iv + 1e-9):
                raise ValueError(f"Infeasible allocation at {legs.index[k]}: {res.message}")
        weights.iloc[k-60:k-60+6] = w
    return weights


def run(legs, candidates, books):
    legs = legs.loc["2010-01-01":, LEGS].dropna()
    official = pd.read_csv(ROOT / "results/riskparity_baseline_series.csv",
                           index_col=0, parse_dates=True)["风险平价iv"].dropna()
    if not legs.index.to_period("M").equals(pd.period_range("2010-01", "2025-11", freq="M")):
        raise ValueError("Unexpected formation calendar")
    allocations = {name: weights_for(legs, name) for name in METHODS}
    stats, monthly, tail_rows, weight_rows = [], [], [], []
    for name, w in allocations.items():
        if not w.index.equals(official.index) or not np.isfinite(w.to_numpy()).all():
            raise ValueError(f"Unexpected dates or invalid weights in {name}")
        np.testing.assert_allclose(w.sum(axis=1), 1, rtol=0, atol=1e-8)
        weight_rows.append(w.assign(method=name))
    official_realized = realized_month(official)
    expected = pd.period_range("2015-02", "2025-12", freq="M")
    if not official_realized.index.equals(expected):
        raise ValueError("Unexpected official realized dates")
    for bp in (10, 20):
        base = None
        for method, weights in allocations.items():
            p = realized_month(combined_net(books, weights, cost=bp / 10000, details=True))
            if not p.index.equals(expected) or not np.isfinite(p.to_numpy()).all():
                raise ValueError(f"Unexpected ledger results in {method}")
            if method == BASE:
                base = p
                if bp == 10:
                    np.testing.assert_allclose(p.net, official_realized, rtol=1e-10, atol=1e-12)
            internal = pd.Series(
                [sum(abs(w[n]) * books[n][t].internal_cost for n in LEGS)
                 for t, w in weights.iterrows()], index=p.index)
            monthly.append(p.assign(method=method, fee_bp=bp, cached_internal_cost=internal,
                                    boundary_cost=p.cost - internal, delta_net=p.net - base.net))
            for label, sub in [("all", p), ("through2020", p.loc[:"2020-12"]),
                               ("from2021", p.loc["2021-01":])]:
                a = sub.net.to_numpy()
                b = base.loc[sub.index, "net"].to_numpy()
                low, high = interval(a, b)
                wealth = np.cumprod(1 + a)
                dd = wealth / np.maximum.accumulate(np.r_[1., wealth])[1:] - 1
                # Use the same 10bp official stress months for both fee scenarios.
                worst = official_realized.loc[sub.index].nsmallest(int(np.ceil(.1 * len(a)))).index
                tail = pd.DataFrame(dict(official_net=official_realized.loc[worst],
                                         base_net=base.net.loc[worst], net=p.net.loc[worst]))
                tail["delta_net"] = tail.net - tail.base_net
                tail_rows.append(tail.assign(method=method, fee_bp=bp, window=label))
                stats.append(dict(method=method, fee_bp=bp, window=label,
                                  first=str(sub.index[0]), last=str(sub.index[-1]), n=len(a),
                                  cagr=wealth[-1]**(12/len(a)) - 1, sharpe=sharpe(a),
                                  mdd=dd.min(), delta_sharpe=sharpe(a) - sharpe(b),
                                  ci_low=low, ci_high=high, mean_monthly_turnover=sub.turnover.mean(),
                                  annual_mean_fees=12*sub.cost.mean(),
                                  annual_mean_cached_internal_fees=12*internal.loc[sub.index].mean(),
                                  worst_count=len(worst), worst_mean_delta=tail.delta_net.mean(),
                                  worst_sum_delta=tail.delta_net.sum(),
                                  other_sum_delta=(a-b).sum()-tail.delta_net.sum()))
    pd.concat(weight_rows).rename_axis("formation_date").to_csv(HERE / "alloc_weights.csv")
    pd.concat(monthly).rename_axis("realized_month").to_csv(HERE / "alloc_monthly.csv")
    pd.concat(tail_rows).rename_axis("realized_month").to_csv(HERE / "alloc_worst_months.csv")
    table = pd.DataFrame(stats)
    table.to_csv(HERE / "alloc_statistics.csv", index=False)
    print(table.loc[(table.fee_bp == 10) & (table.window == "all")].to_string(index=False),
          flush=True)
    return table
