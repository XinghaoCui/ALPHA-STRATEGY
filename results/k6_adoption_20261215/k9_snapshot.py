"""Official four-sleeve research baseline from 2026-12-15."""
from pathlib import Path

import numpy as np
import pandas as pd

from exp_combo_methods import rolling_alloc
from fiveleg_current import CORE, SPEC, core_scores
from fiveleg_ibes_allocation import START, WARMUP, LOOKBACK, STEP

BASELINE = "four_iv"
SOURCES = (CORE, "ibes", "neissQ", "ipca")
LEGS = ("core", "ibes", "neissQ", "ipca")
WEIGHTS = ("core_weight", "weight_ibes", "weight_neissQ", "weight_ipca")
DEFAULT_PORTFOLIO = "v10"
OUT = Path(__file__).resolve().parent / "results/four_iv_20261215/out"


def sleeve_weights(realized_net: pd.DataFrame) -> pd.DataFrame:
    """IV36 weights at decision close for next month, before the V10 market allocation."""
    ix = realized_net.index
    if not realized_net.columns.is_unique or set(realized_net) != set(SOURCES):
        raise ValueError(f"Expected only {SOURCES}")
    if (not isinstance(ix, pd.PeriodIndex) or len(ix) < WARMUP
            or not ix.equals(pd.period_range(START, periods=len(ix), freq="M"))):
        raise ValueError("Require continuous realized months from 2010-02 and a 60-month warmup")
    pnl = realized_net.loc[:, list(SOURCES)].astype(float).set_axis(LEGS, axis=1)
    if not np.isfinite(pnl.values).all() or (pnl.values <= -1).any():
        raise ValueError("Missing or invalid monthly sleeve return")
    # The allocator reads only rows before k. Include an empty row for the next month.
    history = pnl.reindex(pd.period_range(START, periods=len(ix)+1, freq="M"))
    w = rolling_alloc(history, "iv", warmup=WARMUP, vol_win=LOOKBACK, reest=STEP).iloc[WARMUP:].copy()
    w.index = ix[WARMUP-1:].rename("decision_month")
    if (not np.isfinite(w.values).all() or (w.values <= 0).any()
            or not np.allclose(w.sum(axis=1), 1., rtol=0., atol=1e-12)):
        raise ValueError("Invalid four-sleeve budget")
    return w


def monthly() -> pd.DataFrame:
    """Audited four_iv 10bp accounts, both V0 and V10, with V0 sleeve weights."""
    frame = pd.read_csv(OUT/"current_monthly.csv", float_precision="round_trip",
                        parse_dates=["formation_date"])
    frame.index = pd.PeriodIndex(frame.pop("month"), freq="M")
    if (not frame.index.equals(pd.period_range("2015-02", "2025-11", freq="M"))
            or not frame.spec.eq(BASELINE).all() or not frame["mode"].eq("fixed").all()
            or not (frame.formation_date.dt.to_period("M") + 1 == frame.index).all()
            or "weight_wq40Q" in frame or not (frame[list(WEIGHTS)] > 0).all().all()
            or not np.allclose(frame[list(WEIGHTS)].sum(axis=1), 1., atol=1e-12, rtol=0.)
            or not np.allclose(frame.v10, .9*frame.v0+.1*frame.mkt, atol=1e-12, rtol=0.)):
        raise ValueError("Invalid current account")
    return frame
