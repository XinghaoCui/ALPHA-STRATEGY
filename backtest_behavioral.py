"""Behavioral "trading-day gap" / overnight-return factors (idea 2, user 2026-11-14).

User's recollection: when two trading days are separated by a LONG gap (weekend /
holiday), price behaviour differs. Verified literature (see AGENT.md references):
  - Weekend / holiday (the user's memory, but attenuated): French (1980 JFE);
    Ariel (1990 JF); Chong et al. (2005 JIMF, reversal/gone by 2003);
    Hood & Lesseig (2017 FRL, inattention around weekday holidays).
  - ROBUST cross-sectional core = overnight-return anomaly / reversal:
    Lou, Polk & Skouras (2019 JFE 134:192-213) "A tug of war";
    Bogousslavsky (2021 JFE 141:172-94); Akbas, Boehmer, Jiang & Koch (2022 JFE 145:850-875).
  - Sentiment / attention mechanism: Aboody et al. (2018 JFQA); Berkman et al. (2012 JFQA)
    (high overnight return -> reversal; costly open execution).

Factor (agent-recommended, REVERSAL orientation): cumulative overnight return
ON = sum w_i * (adjopen/prev_adjclose - 1) over past `win` days, weight w = calendar gap
days (weekend=3, holiday>3, else 1). Trade LONG low-ON / SHORT high-ON, i.e. factor = -ON
so that a POSITIVE IC / positive LS means the anomaly pays. Literature holds 1-5 days,
so we test BOTH monthly and weekly rebalance (monthly turnover is expected to kill it).

Variants: f_on (w=1), f_gapw (w=gap days, recommended), f_lg (gap>=3 overnights only),
f_it (intraday reversal control), f_oni (overnight-minus-intraday spread).
Descriptive sanity: market-wide mean overnight/intraday on long-gap vs normal days.

All signals use data <= t; forward returns t->t+1 via tot_ret (delisting-safe).
Outputs (derived only, no raw licensed data) -> results/. Good AND bad recorded.

Usage: py backtest_behavioral.py [--univ 3000] [--win 21]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_loader import load_crsp
from factors import prepare, MIN_PRICE, FactorData
from factor_eval import forward_returns, evaluate, COST

RESULTS = Path(__file__).resolve().parent / "results"


def _cum_on(close, open_, rebal, univ, win):
    """Raw cumulative overnight/intraday/gap-weighted/long-gap sums at each rebal t."""
    prev_close = close.shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ov = (open_ / prev_close - 1.0).values
        it = (close / open_ - 1.0).values
    gap_days = pd.Series(close.index, index=close.index).diff().dt.days.fillna(1).values
    lg_mask = (gap_days >= 3)[:, None]
    lg = np.where(lg_mask, ov, np.nan)
    ovw = ov * gap_days[:, None]                      # gap-weighted overnight
    out = {k: pd.DataFrame(np.nan, index=rebal, columns=close.columns)
           for k in ["ov", "it", "gapw", "lg"]}
    for ri, t in enumerate(rebal):
        i = close.index.get_loc(t)
        if i < win:
            continue
        sl = slice(i - win + 1, i + 1)                # past win days inclusive of t (<= t)
        u = univ.iloc[ri].values
        vals = {"ov": np.nansum(ov[sl], 0), "it": np.nansum(it[sl], 0),
                "gapw": np.nansum(ovw[sl], 0), "lg": np.nansum(lg[sl], 0)}
        for k, v in vals.items():
            out[k].iloc[ri] = np.where(u, v, np.nan)
    return out, ov, it, gap_days


def _univ_at(close, mcap, rebal, top_univ, min_price=MIN_PRICE):
    univ = pd.DataFrame(False, index=rebal, columns=close.columns)
    for t in rebal:
        c, m = close.loc[t], mcap.loc[t]
        elig = (c >= min_price) & c.notna() & m.notna()
        ranks = m.where(elig).rank(ascending=False, method="first")
        univ.loc[t] = elig & (ranks <= top_univ)
    return univ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--win", type=int, default=21)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("[1/5] prepare + load adjusted open ...", flush=True)
    d = prepare(top_univ=args.univ)
    op = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    op = op[op["permno"].isin(d.close.columns)]
    open_ = op.pivot(index="date", columns="permno", values="adjopen").sort_index()
    open_ = open_.reindex(index=d.close.index, columns=d.close.columns)
    del op

    print("[2/5] monthly signals (reversal orientation) ...", flush=True)
    raw, ov, it, gap_days = _cum_on(d.close, open_, d.rebal, d.univ, args.win)
    # factor = -ON so positive IC/LS = anomaly pays (long low-ON, short high-ON)
    fac_m = {"f_on": -raw["ov"], "f_gapw": -raw["gapw"], "f_lg": -raw["lg"],
             "f_it": -raw["it"], "f_oni": -(raw["ov"] - raw["it"])}

    long_gap = gap_days >= 3
    desc = pd.DataFrame({
        "mean_overnight_bp": [np.nanmean(ov[long_gap])*1e4, np.nanmean(ov[~long_gap])*1e4],
        "mean_intraday_bp": [np.nanmean(it[long_gap])*1e4, np.nanmean(it[~long_gap])*1e4]},
        index=["long_gap(>=3d)", "normal(1d)"])
    print("    market-wide mean by calendar gap (bp):\n" + desc.round(2).to_string(), flush=True)

    print("[3/5] weekly signals (literature 1-5d horizon) ...", flush=True)
    wk = pd.DatetimeIndex(pd.Series(d.close.index, index=d.close.index)
                          .groupby(d.close.index.to_period("W")).max().values)
    univ_w = _univ_at(d.close, d.mcap, wk, args.univ)
    dw = FactorData(d.close, d.ret, d.mcap, None, d.ff, wk, univ_w)
    raw_w, _, _, _ = _cum_on(d.close, open_, wk, univ_w, args.win)
    fac_w = {"f_on": -raw_w["ov"], "f_gapw": -raw_w["gapw"]}

    print("[4/5] evaluate monthly + weekly ...", flush=True)
    fwd_m = forward_returns(d)
    fwd_w = forward_returns(dw)
    rows, series = [], {}
    for name, sig in fac_m.items():
        r = evaluate(sig, d, fwd_m, name)
        series[name] = r
        rows.append(dict(factor=name, freq="M", months=r["n_months"],
                         IC=r["ic"]["mean"], IC_t=r["ic"]["tstat"], IC_neu=r["ic_neutral"]["mean"],
                         LS_ann=r["ls_ann"], LS_sharpe=r["ls_sharpe"],
                         net_ann=r["net_ann"], net_sharpe=r["net_sharpe"], turnover=r["turnover"]))
    for name, sig in fac_w.items():
        r = evaluate(sig, dw, fwd_w, name + "_wk", ppy=52)
        series[name + "_wk"] = r
        rows.append(dict(factor=name + "_wk", freq="W", months=r["n_months"],
                         IC=r["ic"]["mean"], IC_t=r["ic"]["tstat"], IC_neu=r["ic_neutral"]["mean"],
                         LS_ann=r["ls_ann"], LS_sharpe=r["ls_sharpe"],
                         net_ann=r["net_ann"], net_sharpe=r["net_sharpe"], turnover=r["turnover"]))
    summary = pd.DataFrame(rows).set_index("factor")
    summary.to_csv(RESULTS / "behavioral_gap_summary.csv")
    print("\n===== Behavioral overnight-reversal factors (top%d, win%d) =====" % (args.univ, args.win))
    print(summary.round(3).to_string())

    print("[5/5] plots + log ...", flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    for name in ["f_on", "f_gapw", "f_on_wk", "f_gapw_wk"]:
        c = (1 + series[name]["net_series"]).cumprod()
        ax[0].plot(c.index, c.values, label=name)
    ax[0].set_yscale("log"); ax[0].legend(fontsize=8); ax[0].set_title("Net LS cumulative (log)")
    for name in ["f_on", "f_gapw"]:
        icc = series[name]["ic_series"].cumsum()
        ax[1].plot(icc.index, icc.values, label=name + " cumIC")
    ax[1].legend(fontsize=8); ax[1].set_title("Cumulative RankIC (monthly)")
    fig.tight_layout(); fig.savefig(RESULTS / "behavioral_gap.png", dpi=110); plt.close(fig)

    desc.to_csv(RESULTS / "behavioral_gap_descriptive.csv")
    with open(RESULTS / "RESULTS.md", "a", encoding="utf-8") as f:
        f.write(f"\n## Behavioral overnight-reversal factors (top{args.univ}, win{args.win}, {pd.Timestamp.now():%Y-%m-%d})\n")
        f.write("Orientation: factor=-ON (long low-ON/short high-ON); positive IC/LS = anomaly pays. "
                "M=monthly, W=weekly rebalance. Market-wide mean by calendar gap (bp):\n")
        f.write(desc.round(2).to_markdown() + "\n\n")
        f.write(summary.round(3).to_markdown() + "\n")
    print(f"\nsaved to {RESULTS}")


if __name__ == "__main__":
    main()