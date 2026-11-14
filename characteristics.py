"""Point-in-time characteristic panel for IPCA (monthly, top-N universe).

Two data sources, both lagged so a signal at month-end t uses only data <= t:

  Price chars (CRSP, already in FactorData):
    size = log(mvel1)         lagged market equity ($M); universe-consistent
    mom  = 12-1 momentum      raw_momentum(d), skips most recent month
    rev  = 1-month reversal   short_term_reversal(d)

  Fundamental chars (Compustat annual, fixed-lag PIT via merge_comp_crsp):
    bm   = BE / ME            book-to-market (value); BE = ceq(+seq) + txditc - pstk
    gp   = (sale - cogs)/at   gross profitability (quality)
    ag   = at / at_lag - 1    asset growth (investment); at_lag = prior fiscal year
    accr = (ni - oancf)/at    accruals (earnings quality)
    lev  = lt / at            leverage

Pitfalls handled here (the reason this module exists):
  * Fundamentals are RESTATED, not true point-in-time (comp_pit unsubscribed).
    merge_comp_crsp uses a conservative fixed publication lag (annual +6mo) and
    drops stale reports, the standard mitigation. Mild look-ahead caveat remains.
  * Never join fundamentals to daily rows (~100x explosion). We as-of merge at
    MONTH-END only, then pivot to (rebal x permno).
  * Calendar month-end (crsp_monthend_me) != last trading day (FactorData.rebal).
    We align by year-month PERIOD, not exact timestamp, to avoid silent misalignment.
  * gvkey stays string (leading zeros); Compustat $millions matches ME $millions.

Each char is a (rebal x permno) DataFrame; NaN outside universe / where source
missing. build_panel stacks them into IPCA's long (obs x L) format.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_loader import load_comp, crsp_monthend_me, merge_comp_crsp
from factors import FactorData, raw_momentum, short_term_reversal

# annual Compustat fields needed for the fundamental chars (+ at for at_lag)
FUND_COLS = ["gvkey", "datadate", "ceq", "seq", "at", "sale", "cogs",
             "ni", "oancf", "lt", "pstk", "txditc"]

FUND_CHARS = ["bm", "gp", "ag", "accr", "lev"]
PRICE_CHARS = ["size", "mom", "rev"]


def _to_rebal_frame(piv: pd.DataFrame, d: FactorData) -> pd.DataFrame:
    """(calendar-month-end x permno) -> (d.rebal x d.close.columns), align by period."""
    piv = piv.copy()
    piv.index = piv.index.to_period("M")
    out = piv.reindex(d.rebal.to_period("M"))   # one row per rebal month
    out.index = d.rebal
    return out.reindex(columns=d.close.columns)


def fundamental_chars(d: FactorData) -> dict[str, pd.DataFrame]:
    """Book-to-market / profitability / investment / accruals / leverage, PIT."""
    fa = load_comp("a", columns=FUND_COLS)
    fa["gvkey"] = fa["gvkey"].astype(str)
    fa = fa.sort_values(["gvkey", "datadate"])
    fa["at_lag"] = fa.groupby("gvkey")["at"].shift(1)   # prior fiscal year assets

    me = crsp_monthend_me()
    m = merge_comp_crsp(fa, me, freq="a")               # one row per (permno, month-end)

    be = m["ceq"].fillna(m["seq"]) + m["txditc"].fillna(0) - m["pstk"].fillna(0)
    be = be.where(be > 0)                               # non-positive book equity -> NaN
    with np.errstate(divide="ignore", invalid="ignore"):
        m["bm"] = be / m["ME"]
        m["gp"] = (m["sale"] - m["cogs"]) / m["at"]
        m["ag"] = m["at"] / m["at_lag"] - 1.0
        m["accr"] = (m["ni"] - m["oancf"]) / m["at"]
        m["lev"] = m["lt"] / m["at"]

    out = {}
    for nm in FUND_CHARS:
        piv = m.pivot(index="date", columns="permno", values=nm)
        out[nm] = _to_rebal_frame(piv, d)
    return out


def price_chars(d: FactorData) -> dict[str, pd.DataFrame]:
    """Size / momentum / reversal from CRSP, masked to universe, no look-ahead."""
    mc = d.mcap.loc[d.rebal]                            # mvel1, lagged $M
    size = np.log(mc.where(mc > 0)).where(d.univ)
    return {"size": size, "mom": raw_momentum(d), "rev": short_term_reversal(d)}


def all_chars(d: FactorData) -> dict[str, pd.DataFrame]:
    return {**price_chars(d), **fundamental_chars(d)}


def build_panel(d: FactorData, fwd: pd.DataFrame, chars: dict[str, pd.DataFrame],
                impute_fund: bool = True):
    """Stack chars into long format restricted to universe, with forward return.

    Returns (panel, complete, names, coverage):
      panel    all universe stock-months (NaN where a char is missing)
      complete rows usable by IPCA (no NaN in ret or any char) -> IPCA input
      names    char column order
      coverage per-char non-NaN fraction within universe (before imputation)

    DATA-QUALITY (impute_fund): complete-case dropping biases the sample toward
    large/old firms because fundamental coverage is only ~0.65. We impute missing
    FUNDAMENTAL chars with the month-t cross-sectional median (GKX 2020 style),
    which becomes ~0 (neutral) after standardization and keeps the sample. Uses
    only the month-t cross-section -> no look-ahead. Price chars and ret are NOT
    imputed: a missing price signal means "no position", not a fake neutral one.
    """
    names = list(chars)
    frames = []
    for t in d.rebal[:-1]:                              # last month has no fwd return
        idx = d.close.columns[d.univ.loc[t].values]
        if len(idx) < 50:
            continue
        sub = pd.DataFrame({"permno": idx, "t": t})
        sub["ret"] = fwd.loc[t, idx].values
        for nm in names:
            sub[nm] = chars[nm].loc[t, idx].values
        frames.append(sub)
    panel = pd.concat(frames, ignore_index=True)

    coverage = {nm: float(panel[nm].notna().mean()) for nm in names}
    coverage["ret"] = float(panel["ret"].notna().mean())
    if impute_fund:
        for nm in names:
            if nm in FUND_CHARS:
                panel[nm] = panel[nm].fillna(panel.groupby("t")[nm].transform("median"))
    complete = panel.dropna(subset=["ret"] + names).reset_index(drop=True)
    return panel, complete, names, coverage


def standardize(complete: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Cross-sectional winsorize (1/99) + z-score per month per char.

    Uses only month-t cross-section -> no look-ahead. Removes scale/units so
    Gamma maps comparable instruments. KPS rank/z-normalize characteristics.
    """
    out = complete.copy()
    for nm in names:
        z = np.full(len(out), np.nan)
        for t, g in out.groupby("t", sort=False):
            x = g[nm].to_numpy()
            lo, hi = np.nanpercentile(x, [1, 99])
            xw = np.clip(x, lo, hi)
            mu, sd = np.nanmean(xw), np.nanstd(xw)
            z[g.index] = (xw - mu) / sd if sd > 0 else 0.0
        out[nm] = z
    return out