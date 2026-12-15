"""Current research baseline as of 2026-12-15. See results/core_choice_20261215."""
import numpy as np
import pandas as pd

from fiveleg_ibes_allocation import LEGS, own_risk_weights
from results.core_ablation_20261214 import design

CORE = "ih"
CONTROL = "mih"
SPEC = CORE + "_12_15"
SOURCES = (CORE, "ibes", "pit", "neissQ", "ipca")
BASELINE = "_".join((CORE, "pit", "ibes", "10"))


def core_scores(z, component_pnl):
    """Return V2 scores and lagged signal weights for month-end formation dates.

    z contains the original universe-masked M/I/H standard scores. component_pnl
    holds the original standalone gross series, indexed by *formation date*.
    Each row realizes the following month, so the last row need not exist.
    """
    dates, ids = z["m"].axes
    if (not isinstance(dates, pd.DatetimeIndex) or dates.empty or not dates.is_unique
            or not dates.is_monotonic_increasing or not ids.is_unique
            or not all(z[k].index.equals(dates) and z[k].columns.equals(ids) for k in CORE)):
        raise ValueError("Misaligned Core scores")
    h = component_pnl.loc[:, list(CORE)]
    if (not isinstance(h.index, pd.DatetimeIndex) or not h.index.is_unique
            or not h.index.is_monotonic_increasing or not h.columns.is_unique):
        raise ValueError("Invalid formation labels")
    h = h.loc[h.index < dates[-1]]
    if h.empty or not h.index.to_period("M").equals(pd.period_range(
            h.index[0].to_period("M"), dates[-1].to_period("M") - 1, freq="M")):
        raise ValueError("Missing component month")
    history = h.reindex(h.index.append(dates[-1:]))
    if not dates.isin(history.index).all():
        raise ValueError("Component history must cover all formation dates")
    sd = history.rolling(36, min_periods=24).std().shift(1).loc[dates]
    if not np.isfinite(sd.values).all() or (sd <= 0).any().any():
        raise ValueError("Supply at least 24 usable prior months per active component")
    weights = design.trailing_mix(history, CORE, "iv36", dates)
    return design.composite(z, weights, CORE, False), weights


def sleeve_weights(realized_net):
    """Actual sleeves only, labeled by *realization month*, before the V10 blend."""
    if not realized_net.columns.is_unique or set(realized_net) != set(SOURCES):
        raise ValueError(f"Require the active sleeve names {SOURCES}")
    selected = realized_net.loc[:, list(SOURCES)].set_axis(LEGS, axis=1)
    return own_risk_weights(selected)
