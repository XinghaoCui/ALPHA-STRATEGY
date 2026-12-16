"""Official four-sleeve research baseline. Frozen OLS18, local DATA01, IPCA6."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from exp_combo_methods import rolling_alloc
from fiveleg_current import CORE, SPEC, core_scores
from fiveleg_ibes_allocation import START, WARMUP, LOOKBACK, STEP

BASELINE = "four_iv_k6"
IPCA_K = 6
OLS_MONTHS = 65
IPCA_FEATURES = 18
IPCA_INPUTS = "DATA01_local_partial_S2"
SOURCES = (CORE, "ibes", "neissQ", "ipca")
LEGS = ("core", "ibes", "neissQ", "ipca")
WEIGHTS = ("core_weight", "weight_ibes", "weight_neissQ", "weight_ipca")
DEFAULT_PORTFOLIO = "v10"
OUT = Path(__file__).resolve().parent / "results/k6_adoption_20261215/out"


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


def _read(name):
    audit = json.loads((OUT.parent/"audit.json").read_bytes())
    decision = json.loads((OUT/"decision.json").read_bytes())
    if (audit["status"] != "PASS" or decision["spec"] != BASELINE
            or decision["ipca_k"] != IPCA_K or decision["source_arm"] != "selected"
            or decision["annual_inputs"] != IPCA_INPUTS
            or decision["ols_months"] != OLS_MONTHS or decision["features"] != IPCA_FEATURES
            or decision["cost_bp"] != 10 or decision["primary"] != DEFAULT_PORTFOLIO
            or tuple(decision["sources"]) != SOURCES
            or decision["gate_sha256"] != audit["evidence"]["gate.json"]
            or hashlib.sha256((OUT/"decision.json").read_bytes()).hexdigest()
                != audit["outputs"]["decision.json"]
            or hashlib.sha256((OUT/name).read_bytes()).hexdigest()
                != audit["outputs"][name] or decision["outputs"][name] != audit["outputs"][name]):
        raise ValueError("Unverified four-sleeve release")
    return pd.read_csv(OUT/name, float_precision="round_trip")


def risk_history() -> pd.DataFrame:
    """190 realized months of sleeve P&L. The ipca field is the selected K6 leg."""
    history = _read("risk_history.csv")
    history.index = pd.PeriodIndex(history.pop("month"), freq="M")
    if (not history.index.equals(pd.period_range(START, "2025-11", freq="M"))
            or tuple(history) != SOURCES or not np.isfinite(history.values).all()):
        raise ValueError("Invalid K6 risk history")
    return history


def monthly() -> pd.DataFrame:
    """Audited 10bp accounts, both V0 and V10, with V0 sleeve weights."""
    frame = _read("current_monthly.csv")
    frame["formation_date"] = pd.to_datetime(frame.formation_date)
    frame.index = pd.PeriodIndex(frame.pop("month"), freq="M")
    if (not frame.index.equals(pd.period_range("2015-02", "2025-11", freq="M"))
            or not frame.spec.eq(BASELINE).all() or not frame["mode"].eq("fixed").all()
            or not (frame.formation_date.dt.to_period("M") + 1 == frame.index).all()
            or "weight_wq40Q" in frame or not (frame[list(WEIGHTS)] > 0).all().all()
            or not np.allclose(frame[list(WEIGHTS)].sum(axis=1), 1., atol=1e-12, rtol=0.)
            or not np.allclose(frame.v10, .9*frame.v0+.1*frame.mkt, atol=1e-12, rtol=0.)):
        raise ValueError("Invalid current account")
    weights = sleeve_weights(risk_history().iloc[:-1])
    if (not (weights.index+1).equals(frame.index) or not np.allclose(
            frame[list(WEIGHTS)], weights, atol=1e-12, rtol=0.)):
        raise ValueError("Weights do not use the K6 sleeve history")
    return frame
