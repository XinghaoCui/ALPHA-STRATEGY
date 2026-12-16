"""Official four-sleeve research baseline. Frozen OLS18, 64 identified OLS cross sections, IPCA6; research only."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from exp_combo_methods import rolling_alloc
from fiveleg_current import CORE, SPEC, core_scores
from fiveleg_ibes_allocation import START, WARMUP, LOOKBACK, STEP

BASELINE = "four_iv_k6_r1"
RELEASE_HASH = "9e58f3630c370777d3f264adea42d2856039f61f05eb61069c0eface9172707a"
IPCA_MONTHS = 65
IPCA_K = 6
OLS_MONTHS = 64
IPCA_FEATURES = 18
IPCA_INPUTS = "DATA01_local_partial_S2"
SOURCES = (CORE, "ibes", "neissQ", "ipca")
LEGS = ("core", "ibes", "neissQ", "ipca")
WEIGHTS = ("core_weight", "weight_ibes", "weight_neissQ", "weight_ipca")
DEFAULT_PORTFOLIO = "v10"
OUT = Path(__file__).resolve().parent / "results/k6_repair_20261216/release"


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


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence():
    """Return the limitations of this signed research account. Never certify execution."""
    archive = OUT.parent / "out"
    if _sha(OUT/"decision.json") != RELEASE_HASH:
        raise ValueError("Wrong research release")
    doc = json.loads((OUT/"decision.json").read_bytes())
    stamp = json.loads((archive/"audit.json").read_bytes())
    if (doc["scope"] != "research_only" or stamp["status"] != "PASS"
            or doc["manifest"] != stamp["manifest_hash"] or doc["audit"] != _sha(archive/"audit.json")
            or doc["manifest"] != _sha(archive/"manifest.json")
            or doc["unresolved"] != stamp["unresolved"] or not stamp["early"]["eligible"]
            or doc["spec"] != BASELINE or tuple(doc["sources"]) != SOURCES
            or doc["features"] != IPCA_FEATURES or doc["ipca_k"] != IPCA_K
            or doc["ols_months"] != OLS_MONTHS or doc["ipca_months"] != IPCA_MONTHS
            or doc["annual_inputs"] != IPCA_INPUTS or doc["primary"] != DEFAULT_PORTFOLIO
            or doc["cost_bp"] != 10 or doc["stress_bp"] != 20):
        raise ValueError("Invalid K6 R1 research release")
    return doc


def _read(name):
    if _sha(OUT/name) != evidence()["outputs"][name]:
        raise ValueError("Unverified K6 release table")
    return pd.read_csv(OUT/name, float_precision="round_trip")


def risk_history() -> pd.DataFrame:
    """190 realized months of sleeve P&L. The ipca field is the selected K6 leg."""
    history = _read("risk_history.csv")
    history.index = pd.PeriodIndex(history.pop("month"), freq="M")
    if (not history.index.equals(pd.period_range(START, "2025-11", freq="M"))
            or tuple(history) != SOURCES or not np.isfinite(history.values).all()):
        raise ValueError("Invalid K6 risk history")
    return history


def monthly(*, stress=False) -> pd.DataFrame:
    """Audited 10bp (stress: 20bp) monthly research accounts, both V0 and V10, with V0 sleeve weights."""
    frame = _read("stress_monthly.csv" if stress else "current_monthly.csv")
    frame["formation_date"] = pd.to_datetime(frame.formation_date)
    frame.index = pd.PeriodIndex(frame.pop("month"), freq="M")
    if (not frame.index.equals(pd.period_range("2015-02", "2025-11", freq="M"))
            or not frame.spec.eq(BASELINE).all() or not frame["mode"].eq("stress" if stress else "fixed").all()
            or not (frame.formation_date.dt.to_period("M") + 1 == frame.index).all()
            or "weight_wq40Q" in frame or not (frame[list(WEIGHTS)] > 0).all().all()
            or not np.allclose(frame[list(WEIGHTS)].sum(axis=1), 1., atol=1e-12, rtol=0.)
            or not np.allclose(frame.v10, .9*frame.v0+.1*frame.mkt, atol=1e-12, rtol=0.)):
        raise ValueError("Invalid current account")
    weights = sleeve_weights(risk_history().iloc[:-1])
    if (not (weights.index+1).equals(frame.index) or not np.allclose(
            frame[list(WEIGHTS)], weights, atol=1e-12, rtol=0.)):
        raise ValueError("Weights do not use the K6 sleeve history")
    frame.attrs.update(scope="research_only", unresolved=evidence()["unresolved"])
    return frame
