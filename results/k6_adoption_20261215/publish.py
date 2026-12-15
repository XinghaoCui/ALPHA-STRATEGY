"""Materialize the exact selected arm from the audited four-sleeve replay."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from gate import HERE, PIN, SRC, need, source, sha, save

ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import strategy_current as current

NAME = "four_iv_k6"
OLD = HERE.parent/"four_iv_20261215/out"
AUDIT = "7ae43181e71a90c8ca6ec611402ddd2ba41b72f5c7110e03ca44eb71452c5a67"


def approved_source():
    folder = HERE/"evidence"
    gate = json.loads((folder/"gate.json").read_bytes())
    need(gate["eligible"] is True and gate["manifest_hash"] == PIN and
         gate["protocol"] == sha(HERE/"PROTOCOL.md") and gate["code"] == sha(HERE/"gate.py")
         and all(gate["checks"].values()) and gate["inputs"] == source("freeze.json"),
         "no confirmed pre-2015 choice")
    for name, digest in gate["outputs"].items():
        need(sha(folder/name) == digest, name)
    review = json.loads((SRC/"audit.json").read_bytes())
    need(sha(SRC/"audit.json") == AUDIT and review["status"] == "PASS" and
         review["manifest_hash"] == PIN and review["winner"] == review["converged_winner"] == "k06"
         and review["margin_violations"] == 0, "replay audit")
    return sha(folder/"gate.json")


def replay():
    gate_hash = approved_source()
    # The old ipca column is K9. For this release use the selected net trading P&L.
    history = source("legs.csv")
    history.index = pd.DatetimeIndex(history.pop("formation_date")).to_period("M")+1
    need(history.index.equals(pd.period_range("2010-02","2025-11",freq="M")), "190 months")
    history = history[["ih","ibes","neissQ","selected"]].rename(columns={"selected":"ipca"})
    unit = source("standalone.csv").query("spec == 'selected'")
    need(pd.PeriodIndex(unit.month, freq="M").equals(history.index), "standalone calendar")
    np.testing.assert_array_equal(unit.ls_net, history.ipca)
    weights = current.sleeve_weights(history.iloc[:-1])
    ledger = source("monthly.csv")
    original = pd.read_csv(OLD/"current_monthly.csv", float_precision="round_trip")
    prior = ledger.query("spec == 'four_iv' and mode == 'fixed'").drop(columns="weight_wq40Q")
    pd.testing.assert_frame_equal(original, prior.reset_index(drop=True), rtol=0., atol=1e-12)
    data = dict(risk_history=history.rename_axis("month").reset_index())
    for mode, label in (("fixed","current_monthly"), ("stress","stress_monthly")):
        x = ledger.loc[(ledger.spec == "selected") & (ledger["mode"] == mode)].copy()
        need(x.weight_wq40Q.eq(0).all() and
             pd.PeriodIndex(x.month, freq="M").equals(weights.index+1) and
             pd.DatetimeIndex(x.formation_date).to_period("M").equals(weights.index),
             "four-sleeve alignment")
        np.testing.assert_allclose(x[list(current.WEIGHTS)], weights, rtol=0, atol=1e-12)
        np.testing.assert_allclose(x.v10, .9*x.v0+.1*x.mkt, rtol=0, atol=1e-12)
        data[label] = x.drop(columns="weight_wq40Q").assign(spec=NAME)
    summary = source("summary.csv").query(
        "spec == 'selected' and mode == 'fixed' and period == 'full'").copy()
    need(summary.portfolio.tolist() == ["v0","v10"] and summary.n.eq(130).all(), "summary")
    data["current_summary"] = summary.assign(spec=NAME, portfolio=summary.portfolio.str.upper())
    info = dict(date="2026-12-15", spec=NAME, previous="four_iv", primary="v10",
                mode="fixed", cost_bp=10, stress_bp=20, sources=current.SOURCES,
                ipca_k=6, features=18, ols_months=65, annual_inputs="DATA01_local_partial_S2",
                s2_reproduction_verified=source("financial.json")["s2_reproduction_verified"],
                source_arm="selected", manifest_hash=PIN, source_audit=AUDIT,
                gate_sha256=gate_hash, source_run="results/ipca_channels_20261215/run.py",
                reason="按冻结 OLS 的单腿扣费后超额夏普选 K，2015 年前复核通过。仅用于研究。")
    save("out", data, "decision", info)
    print("Staged", NAME, "for independent verification")


if __name__ == "__main__":
    need(len(sys.argv) == 1, "usage: publish.py")
    replay()
