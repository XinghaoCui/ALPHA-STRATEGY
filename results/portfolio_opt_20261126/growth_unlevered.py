"""Fixed capital tilts to the historical prior with stock-level execution netting."""
import argparse
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from exp_combo_methods import LEGS
from exp_ff_exposure import realized_month
from holdings_ledger import combined_net
from sleeve_study import sharpe

PRIOR = dict(core=.448, small=.192, wq40M=.16, ipca=.2)
IV = "iv36_6m"
FAMILIES = (IV, "bounded_minvar36")


def cagr(a):
    return np.expm1(np.log1p(a).mean(axis=-1) * 12)


def interval(a, b):
    n = len(a)
    rng = np.random.default_rng(20261126)
    starts = rng.integers(0, n, size=(5000, int(np.ceil(n / 6))))
    ix = ((starts[:, :, None] + np.arange(6)) % n).reshape(5000, -1)[:, :n]
    return np.quantile(cagr(a[ix]) - cagr(b[ix]), [.025, .975])


def run(books):
    original = pd.read_csv(ROOT / "results/riskparity_baseline_series.csv",
                           index_col=0, parse_dates=True)
    prior_series = original["原先验配权_统一账本"].dropna()
    official = original["风险平价iv"].dropna()
    w = pd.read_csv(HERE / "alloc_weights.csv", parse_dates=["formation_date"])
    ref = pd.read_csv(HERE / "alloc_monthly.csv")
    ref["realized_month"] = pd.PeriodIndex(ref.realized_month, freq="M")
    stats, months, weights, cold = [], [], [], []
    expected = pd.period_range("2015-02", "2025-12", freq="M")
    cols = list(dict.fromkeys([*LEGS, *PRIOR]))
    for fee in (10, 20):
        references = ref.loc[ref.fee_bp.eq(fee)].pivot(index="realized_month", columns="method",
                                                       values="net").loc[expected]
        cache = {}
        for family in FAMILIES:
            dynamic = w.loc[w.method.eq(family)].set_index("formation_date")[LEGS]
            assert dynamic.index.equals(official.index)
            for share in (0, .25, .5, .75, 1):
                # Pre-window: the prior is live, and the remaining capital stays in cash.
                blend = pd.DataFrame(0., index=prior_series.index, columns=cols)
                for leg, fraction in PRIOR.items():
                    blend[leg] = share * fraction
                blend.loc[dynamic.index, LEGS] += (1 - share) * dynamic.to_numpy()
                np.testing.assert_allclose(blend.loc[dynamic.index].sum(axis=1), 1)
                if fee == 10:
                    weights.append(blend.loc[dynamic.index].assign(family=family, prior_share=share))
                key = ("prior" if share == 1 else family, share)
                if key not in cache:
                    live_weights = blend if share else blend.loc[dynamic.index]
                    p = combined_net(books, live_weights, cost=fee / 10000, details=True)
                    if fee == 10 and share == 1:
                        np.testing.assert_allclose(p.net, prior_series, atol=1e-12, rtol=1e-10)
                    p = realized_month(p.loc[dynamic.index])
                    if share == 0:
                        np.testing.assert_allclose(p.net, references[family], atol=1e-12, rtol=1e-10)
                        if family == IV and fee == 10:
                            np.testing.assert_allclose(p.net, official, atol=1e-12, rtol=1e-10)
                    q = realized_month(combined_net(books, blend.loc[dynamic.index],
                                       cost=fee / 10000, details=True)) if share else p
                    assert p.index.equals(expected) and q.index.equals(expected)
                    if not np.isfinite(p.to_numpy()).all() or not np.isfinite(q.to_numpy()).all():
                        raise ValueError("Non-finite portfolio ledger")
                    cache[key] = p, q
                p, q = cache[key]
                months.append(p.assign(family=family, prior_share=share, fee_bp=fee, cold_net=q.net))
                cold.append(dict(family=family, prior_share=share, fee_bp=fee,
                                 month1_live_minus_cold=p.net.iloc[0]-q.net.iloc[0],
                                 live_minus_cold_cagr=cagr(p.net.to_numpy())-cagr(q.net.to_numpy())))
                for label, sub in [("all", p), ("through2020", p.loc[:"2020-12"]),
                                   ("from2021", p.loc["2021-01":])]:
                    a = sub.net.to_numpy()
                    nav = np.r_[1., np.cumprod(1+a)]
                    row = dict(family=family, prior_share=share, fee_bp=fee, window=label,
                               n=len(a), first=str(sub.index[0]), last=str(sub.index[-1]),
                               cagr=cagr(a), sharpe=sharpe(a), vol=a.std(ddof=1)*np.sqrt(12),
                               mdd=np.min(nav/np.maximum.accumulate(nav)-1),
                               mean_monthly_turnover=sub.turnover.mean(), annual_fees=12*sub.cost.mean(),
                               cold_cagr=cagr(q.loc[sub.index,"net"].to_numpy()))
                    for tag, benchmark in [("family", family), ("iv", IV)]:
                        b = references.loc[sub.index, benchmark].to_numpy()
                        lo, hi = interval(a, b)
                        row.update({f"delta_cagr_vs_{tag}":cagr(a)-cagr(b),
                                    f"ci_lo_vs_{tag}":lo, f"ci_hi_vs_{tag}":hi})
                    stats.append(row)
    pd.concat(months).rename_axis("realized_month").to_csv(HERE / "growth_unlevered_monthly.csv")
    pd.concat(weights).rename_axis("formation_date").to_csv(HERE / "growth_unlevered_weights.csv")
    pd.DataFrame(cold).to_csv(HERE / "growth_unlevered_entry.csv",index=False)
    table = pd.DataFrame(stats)
    table.to_csv(HERE / "growth_unlevered_stats.csv",index=False)
    print(table.loc[(table.fee_bp == 10) & (table.window == "all")].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    with parser.parse_args().cache.open("rb") as stream:
        run(pickle.load(stream)[2])
