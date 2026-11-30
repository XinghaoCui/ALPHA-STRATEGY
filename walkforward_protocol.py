"""Reusable chronological research gates for monthly strategy experiments.

Every monthly observation is identified by both its formation decision and the
date on which its forward holding-period return is fully known.  Model fitting
and hyper-parameter choice must filter on ``realized_at <= decision``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


CAP_CANDIDATES = (0.34, 0.40, 0.50, 0.60, 0.75, 1.00)


def next_execution_dates(
    formations: pd.DatetimeIndex,
    trading_days: pd.DatetimeIndex,
    lag: int = 1,
) -> pd.Series:
    """Return each formation's next-session execution date.

    ``lag=1`` means that a signal finalized at formation close executes at the
    next trading session.  The last formation may still have an execution date
    when the daily calendar extends beyond the monthly formation calendar.
    """
    formations = pd.DatetimeIndex(formations)
    trading_days = pd.DatetimeIndex(trading_days)
    if lag < 1:
        raise ValueError("Execution lag must be at least one session")
    if not formations.is_monotonic_increasing or not formations.is_unique:
        raise ValueError("Formation dates must be strictly increasing")
    if not trading_days.is_monotonic_increasing or not trading_days.is_unique:
        raise ValueError("Trading dates must be strictly increasing")
    loc = trading_days.searchsorted(formations, side="right") + lag - 1
    values = np.full(len(formations), np.datetime64("NaT"), dtype="datetime64[ns]")
    ok = loc < len(trading_days)
    values[ok] = trading_days.values[loc[ok]]
    return pd.Series(pd.to_datetime(values), index=formations, name="executed_at")


def return_realization_dates(
    formations: pd.DatetimeIndex,
    trading_days: pd.DatetimeIndex,
    lag: int = 1,
) -> pd.Series:
    """Date when a formation month's forward return is fully observable.

    A target formed at month ``t`` is entered at the lagged execution session
    and exits at the execution session following the next formation.  Hence its
    outcome is unknown at the next formation close.
    """
    executed = next_execution_dates(formations, trading_days, lag)
    return executed.shift(-1).rename("realized_at")


def observed_before(
    returns: pd.DataFrame | pd.Series,
    realized_at: pd.Series,
    decision: pd.Timestamp,
) -> pd.DataFrame | pd.Series:
    """Select only outcomes fully realized by a decision timestamp."""
    if not returns.index.equals(realized_at.index):
        raise ValueError("Returns and realization timestamps must share an index")
    mask = realized_at.notna() & realized_at.le(pd.Timestamp(decision))
    return returns.loc[mask]


def annual_decisions(formations: pd.DatetimeIndex, start=None) -> pd.DatetimeIndex:
    """First available formation of each calendar year."""
    dates = pd.DatetimeIndex(formations)
    if start is not None:
        dates = dates[dates >= pd.Timestamp(start)]
    return pd.DatetimeIndex(dates.to_series().groupby(dates.year).min().values)


@dataclass(frozen=True)
class RefitWindow:
    decision: pd.Timestamp
    inner_train: pd.DatetimeIndex
    validation: pd.DatetimeIndex
    refit: pd.DatetimeIndex


def refit_window(
    formations: pd.DatetimeIndex,
    realized_at: pd.Series,
    decision: pd.Timestamp,
    history_months: int | None,
    validation_months: int,
    min_train_months: int = 36,
) -> RefitWindow | None:
    """Build a nested chronological annual refit window.

    The inner validation set chooses model hyper-parameters.  After selection,
    the chosen model is refit on ``refit`` and deployed from ``decision`` until
    the next annual decision.  ``history_months=None`` gives an expanding
    window.  Integer values give rolling windows such as 60 and 120 months.
    """
    formations = pd.DatetimeIndex(formations)
    decision = pd.Timestamp(decision)
    if validation_months < 12 or min_train_months < 24:
        raise ValueError("Validation/training windows are too short")
    eligible = formations[
        realized_at.reindex(formations).notna().to_numpy()
        & realized_at.reindex(formations).le(decision).to_numpy()
    ]
    if history_months is not None:
        if history_months <= validation_months:
            raise ValueError("Rolling history must exceed validation length")
        eligible = eligible[-history_months:]
    if len(eligible) < min_train_months + validation_months:
        return None
    validation = eligible[-validation_months:]
    inner_train = eligible[:-validation_months]
    return RefitWindow(decision, inner_train, validation, eligible)


def rolling_parameter_choice(
    candidate_returns: pd.DataFrame,
    realized_at: pd.Series,
    decisions: pd.DatetimeIndex,
    lookback: int = 60,
    min_obs: int = 36,
    reestimate_months: int = 12,
    tie_anchor: float = 0.60,
) -> pd.Series:
    """Past-only choice among pre-registered candidates using trailing Sharpe.

    The selected parameter is held between re-estimation dates.  Ties prefer
    the candidate closest to the original 0.60 prior, then the smaller value.
    """
    if lookback < min_obs or reestimate_months < 1:
        raise ValueError("Invalid lookback or re-estimation interval")
    if not candidate_returns.index.equals(realized_at.index):
        raise ValueError("Candidate returns and realization dates must align")
    decisions = pd.DatetimeIndex(decisions)
    chosen = pd.Series(np.nan, index=decisions, dtype=float, name="chosen_parameter")
    current = np.nan
    for k, decision in enumerate(decisions):
        if k % reestimate_months == 0:
            hist = observed_before(candidate_returns, realized_at, decision).tail(lookback)
            count = hist.notna().sum()
            sd = hist.std()
            score = hist.mean().div(sd).where((count >= min_obs) & sd.gt(0))
            valid = score.dropna()
            if not valid.empty:
                best = valid.max()
                tied = [float(x) for x in valid.index[np.isclose(valid, best, rtol=1e-12, atol=1e-14)]]
                current = sorted(tied, key=lambda x: (abs(x - tie_anchor), x))[0]
        chosen.iloc[k] = current
    return chosen


def capped_inverse_vol_asof(
    leg_returns: pd.DataFrame,
    realized_at: pd.Series,
    decisions: pd.DatetimeIndex,
    window: int = 36,
    min_obs: int = 24,
    cap: float = 0.60,
    warmup_equal: bool = True,
) -> pd.DataFrame:
    """Inverse-volatility signal weights using only fully realized leg returns.

    This replaces formation-label ``rolling().std().shift(1)``.  With a
    next-session entry/exit convention, the immediately preceding formation's
    return is still open at the current close and must be excluded.
    """
    from capped_weights import capped_inverse_vol

    decisions = pd.DatetimeIndex(decisions)
    sigma = pd.DataFrame(np.nan, index=decisions, columns=leg_returns.columns)
    for decision in decisions:
        hist = observed_before(leg_returns, realized_at, decision).tail(window)
        sd = hist.std()
        sigma.loc[decision] = sd.where(hist.notna().sum() >= min_obs)
    return capped_inverse_vol(sigma, cap, warmup_equal=warmup_equal)


def apply_chosen_returns(candidate_returns: pd.DataFrame, choice: pd.Series) -> pd.Series:
    """Apply a decision-date parameter choice to the corresponding OOS return."""
    out = pd.Series(np.nan, index=choice.index, dtype=float, name="net")
    for t, value in choice.dropna().items():
        if t in candidate_returns.index and value in candidate_returns.columns:
            out.loc[t] = candidate_returns.at[t, value]
    return out
