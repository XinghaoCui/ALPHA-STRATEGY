"""Utilities for pre-registered five-sleeve weighting and size-band variants.

The production experiment supplies only information observable at the formation
decision.  In particular ``size`` must be CRSP ``mvel1`` (the previous trading
day's market capitalisation).  Execution timing and P&L belong to the shared
holdings ledger.  Keeping target construction here makes it independently
testable without duplicating the ledger.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


SMALL_BAND_LO = (0, 500, 1000, 1500, 2000)
SMALL_BAND_HI = 3000


def decile_target(signal, eligible, columns, size=None, weighting="equal"):
    """Return dollar-neutral top-minus-bottom decile target weights.

    Each side has one dollar of notional.  ``cap`` weighting uses strictly
    positive lagged market capitalisation separately within the long and short
    sides.  Therefore large long stocks cannot mechanically shrink the short
    side, or vice versa.
    """
    signal = pd.Series(signal, index=columns, dtype=float)
    valid = pd.Series(eligible, index=columns).astype(bool) & np.isfinite(signal)
    if weighting == "cap":
        if size is None:
            raise ValueError("cap weighting requires lagged market capitalisation")
        size = pd.Series(size, index=columns, dtype=float)
        valid &= np.isfinite(size) & size.gt(0)
    elif weighting != "equal":
        raise ValueError(f"unknown stock weighting: {weighting}")
    score = signal[valid]
    if len(score) < 50:
        return pd.Series(dtype=float)
    group = pd.qcut(score.rank(method="first"), 10, labels=False)
    long_names = score.index[group == 9]
    short_names = score.index[group == 0]
    if weighting == "equal":
        long_weight = pd.Series(1.0 / len(long_names), index=long_names)
        short_weight = pd.Series(-1.0 / len(short_names), index=short_names)
    else:
        long_cap = size.loc[long_names]
        short_cap = size.loc[short_names]
        long_weight = long_cap / long_cap.sum()
        short_weight = -short_cap / short_cap.sum()
    return pd.concat([long_weight, short_weight])


def candidate_bands(lows=SMALL_BAND_LO, high=SMALL_BAND_HI):
    """Pre-registered bands ``(lo, high]`` with the smaller-stock end fixed."""
    lows = tuple(int(x) for x in lows)
    if any(x < 0 or x >= high for x in lows) or len(set(lows)) != len(lows):
        raise ValueError("band lower bounds must be unique and satisfy 0 <= lo < high")
    return {f"{lo + 1}-{high}": (lo, high) for lo in lows}


def select_band_chronologically(series, development_end="2009-12-31",
                                confirmation_start="2010-01-01",
                                confirmation_end="2014-12-31"):
    """Select on an early window and report confirmation without using it to rank.

    The caller should evaluate the returned choice from 2015 onward.  Existing
    project research has already viewed those years, so that result is a
    chronological pseudo-OOS comparison rather than a pristine holdout.
    """
    frame = pd.DataFrame(series).sort_index()
    dev = frame.loc[:development_end]
    confirm = frame.loc[confirmation_start:confirmation_end]
    score = dev.mean().div(dev.std()).mul(np.sqrt(12)).replace([np.inf, -np.inf], np.nan)
    if score.notna().sum() == 0:
        raise ValueError("no band has a valid development Sharpe")
    selected = str(score.idxmax())
    confirm_sharpe = confirm.mean().div(confirm.std()).mul(np.sqrt(12))
    diagnostics = pd.DataFrame({"开发段夏普": score, "确认段夏普": confirm_sharpe,
                                "开发段月数": dev.notna().sum(),
                                "确认段月数": confirm.notna().sum()})
    return selected, diagnostics


def concentration(target):
    """Return side-level maximum weights and effective name counts."""
    target = pd.Series(target, dtype=float)
    long = target[target > 0]
    short = -target[target < 0]

    def side(values):
        if values.empty:
            return np.nan, np.nan
        normalised = values / values.sum()
        return float(normalised.max()), float(1.0 / normalised.pow(2).sum())

    long_max, long_eff = side(long)
    short_max, short_eff = side(short)
    return {"多头最大权重": long_max, "空头最大权重": short_max,
            "多头有效名数": long_eff, "空头有效名数": short_eff}


def daily_returns_from_targets(targets, daily_returns, rebal, execution_lag=1):
    """Form a past-observable daily sleeve series from the same stock targets.

    A target decided at formation close ``t`` starts earning after its deferred
    close execution.  With the production ``execution_lag=1`` this means the
    target first earns the return on ``t+2`` and the old target earns through
    the next formation date's following close.  Missing held-name returns settle
    flat, matching the shared ledger convention.

    This series is intended for trailing target-vol estimation.  It applies the
    formation target to each daily cross-section and therefore preserves the
    exact equal- versus cap-weighting choice used by the stock book.
    """
    if execution_lag < 0:
        raise ValueError("execution_lag must be non-negative")
    days = daily_returns.index
    rebal = pd.DatetimeIndex(rebal)
    executions = {}
    for formation in rebal:
        location = days.get_loc(formation) + execution_lag
        if location >= len(days):
            continue
        target = pd.Series(targets.get(formation, pd.Series(dtype=float)), dtype=float)
        target = target[np.isfinite(target) & target.ne(0.0)]
        executions[days[location]] = target

    nav = 1.0
    positions = pd.Series(dtype=float)
    active = False
    values, dates = [], []
    for date, returns in daily_returns.iterrows():
        if active:
            realised = returns.reindex(positions.index).fillna(0.0)
            pnl = float(positions @ realised)
            values.append(pnl / nav)
            dates.append(date)
            nav += pnl
            if nav <= 0:
                raise ValueError(f"sleeve exhausted capital at {date}")
            positions = positions * (1.0 + realised)
        if date in executions:
            # The old inventory earns the execution day's close-to-close return.
            # The new target is established at that close and starts earning on
            # the following row. Fixed shares then drift until the next trade.
            positions = executions[date] * nav
            active = bool(len(positions))
    return pd.Series(values, index=pd.DatetimeIndex(dates), name="sleeve_daily")
