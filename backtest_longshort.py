"""Long-short portfolio backtest + market hedge (index-futures proxy).

Idea 1 (user 2026-11-14): US equities are shortable (Reg SHO locate + borrow), so a
long-short strategy is feasible. We backtest the momentum long-short (top vs bottom
decile) and a MARKET-HEDGED version. With no local futures/options prices, the hedge
is a SYNTHETIC index-futures short: hedged_t = LS_t - beta_{t-1} * mktrf_t, where beta
is estimated rolling on PAST months only (no look-ahead). This approximates shorting
S&P index futures against the LS market exposure; it is a proxy, not actual futures
(real derivatives hedging needs futures/option data -- see AGENT.md).

Outputs (committed, derived results only, no raw licensed data) -> results/:
    longshort_hedge.csv        monthly gross/net/hedged series + market + beta
    longshort_hedge_stats.csv  ann/sharpe/mdd/calmar per variant
    longshort_hedge.png        cumulative curves + drawdown
    RESULTS.md                 appended human-readable log (good AND bad)

Usage: py backtest_longshort.py [--univ 3000]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from factors import prepare, raw_momentum, _monthly_factors
from factor_eval import forward_returns, evaluate, COST

RESULTS = Path(__file__).resolve().parent / "results"


def perf(x: pd.Series) -> dict:
    x = x.dropna()
    c = (1 + x).cumprod()
    mdd = float((c / c.cummax() - 1).min())
    ann = x.mean() * 12
    sharpe = ann / (x.std() * np.sqrt(12)) if x.std() else np.nan
    return dict(ann=ann, sharpe=sharpe, mdd=mdd,
                calmar=ann / abs(mdd) if mdd else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--beta-win", type=int, default=36)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    d = prepare(top_univ=args.univ)
    fwd = forward_returns(d)
    mom = raw_momentum(d)
    res = evaluate(mom, d, fwd, "momentum_LS")
    ls = res["ls_series"]                      # gross monthly EW long-short (FORWARD window t->t+1)
    to = res["turnover"]
    # ALIGNMENT: _monthly_factors[k] is the market return DURING month k (t-1->t),
    # but ls[k] is the FORWARD return over (t->t+1). Shift market by -1 on the FULL
    # rebal index so mk[k] is realized over the SAME holding window as ls[k].
    mk_all = pd.Series(_monthly_factors(d)["mktrf"], index=d.rebal)
    mk = mk_all.shift(-1).reindex(ls.index)

    # rolling market beta on PAST months only -> shift(1) so hedge at t uses <= t-1.
    # cov/var pair contemporaneous forward windows (ls[k], mk[k]); shift(1) makes the
    # hedge SIZE at t depend only on info up to t-1 (no look-ahead). mk[k] itself is the
    # realized market over the holding period -- the outcome we hedge, not a signal.
    cov = ls.rolling(args.beta_win).cov(mk)
    var = mk.rolling(args.beta_win).var()
    beta = (cov / var).shift(1)
    hedged = ls - beta * mk                    # synthetic index-futures short
    cost = 2 * COST * to
    variants = {
        "LS_gross": ls,
        "LS_net": ls - cost,
        "LS_hedged_net": hedged - cost,
        "market(mktrf)": mk,
    }
    stats = pd.DataFrame({k: perf(v) for k, v in variants.items()}).T

    print("===== Long-short + market hedge (monthly, top%d, EW deciles) =====" % args.univ)
    print(stats.round(3).to_string())
    print(f"\nmean rolling beta={beta.mean():.2f}, cost/mo={cost:.4f}, turnover={to:.3f}")

    out = pd.DataFrame({"LS_gross": ls, "LS_net": ls - cost,
                        "LS_hedged_net": hedged - cost, "market": mk, "beta": beta})
    out.to_csv(RESULTS / "longshort_hedge.csv")
    stats.to_csv(RESULTS / "longshort_hedge_stats.csv")

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    for k in ["LS_net", "LS_hedged_net", "market(mktrf)"]:
        c = (1 + variants[k].dropna()).cumprod()
        ax[0].plot(c.index, c.values, label=k)
    ax[0].set_yscale("log"); ax[0].legend(); ax[0].set_title("Cumulative (log)")
    for k in ["LS_net", "LS_hedged_net"]:
        c = (1 + variants[k].dropna()).cumprod()
        dd = c / c.cummax() - 1
        ax[1].plot(dd.index, dd.values, label=k)
    ax[1].legend(); ax[1].set_title("Drawdown")
    fig.tight_layout(); fig.savefig(RESULTS / "longshort_hedge.png", dpi=110); plt.close(fig)

    with open(RESULTS / "RESULTS.md", "a", encoding="utf-8") as f:
        f.write(f"\n## Long-short + market hedge (top{args.univ}, EW, {pd.Timestamp.now():%Y-%m-%d})\n")
        f.write("Hedge = synthetic index-futures short (beta rolling %dm, past-only). "
                "Proxy, not real futures.\n" % args.beta_win)
        f.write(stats.round(3).to_markdown() + "\n")
    print(f"\nsaved to {RESULTS}")


if __name__ == "__main__":
    main()