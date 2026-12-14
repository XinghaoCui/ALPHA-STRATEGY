"""Active five-sleeve budget. Rows are completed calendar months, never formation labels."""
import numpy as np
import pandas as pd

from exp_combo_methods import rolling_alloc


LEGS = ("core", "ibes", "wq40Q", "neissQ", "ipca")
START = pd.Period("2010-02", freq="M")
WARMUP, LOOKBACK, STEP = 60, 36, 6


def own_risk_weights(realized_net: pd.DataFrame) -> pd.DataFrame:
    """Return decision-month weights through the last fully realized input month.

    Supply individual sleeves' calendar net trading P&Ls on a monthly PeriodIndex
    starting in 2010-02. At each decision close a weight funds the *next* month.
    For V10 the budget here is before the 90% multiplier. No small-cap proxy.
    """
    if not realized_net.columns.is_unique or set(realized_net) != set(LEGS):
        raise ValueError("Expected only core, ibes, wq40Q, neissQ and ipca")
    ix = realized_net.index
    if (not isinstance(ix, pd.PeriodIndex) or len(ix) < WARMUP
            or not ix.equals(pd.period_range(START, periods=len(ix), freq="M"))):
        raise ValueError("Require uninterrupted realized months from 2010-02 and 60-month warmup")
    net = realized_net.loc[:, list(LEGS)].astype(float)
    if not np.isfinite(net.values).all() or (net.values <= -1).any():
        raise ValueError("Missing or invalid monthly sleeve return")
    # rolling_alloc reads rows strictly before k. The final blank row lets us
    # compute the latest decision without ever requiring a next-month return.
    rows = net.reindex(ix.append(pd.PeriodIndex([ix[-1] + 1], freq="M")))
    weights = rolling_alloc(rows, "iv", warmup=WARMUP, vol_win=LOOKBACK, reest=STEP)
    out = weights.iloc[WARMUP:].copy()
    out.index = (out.index - 1).rename("decision_month")
    if (not np.isfinite(out.values).all() or (out.values <= 0).any()
            or not np.allclose(out.sum(axis=1), 1., rtol=0., atol=1e-12)):
        raise ValueError("Degenerate sleeve volatility or invalid budget")
    return out
