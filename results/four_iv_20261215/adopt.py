"""Publish the audited reallocated four-sleeve account. No fitting or CRSP replay."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import strategy_current as current

SOURCE = HERE.parent / "quote_settlement_20261215/out"
PIN = "b561436c22b2346685b74e7a02515244a4722718b9b1bf6db1d9edb218059a92"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tables():
    audit = json.loads((SOURCE/"audit.json").read_bytes())
    require(audit["status"] == "PASS" and audit["manifest_hash"] ==
            digest(SOURCE/"manifest.json") == PIN, "uncertified source")
    manifest = json.loads((SOURCE/"manifest.json").read_bytes())
    def read(name):
        require(digest(SOURCE/name) == manifest["outputs"][name], name)
        return pd.read_csv(SOURCE/name, float_precision="round_trip")

    legs = read("legs.csv")
    legs.index = pd.DatetimeIndex(legs.pop("formation_date")).to_period("M") + 1
    legs = legs[list(current.SOURCES)]
    require(legs.index.equals(pd.period_range("2010-02", "2025-11", freq="M")), "risk history")
    w = current.sleeve_weights(legs.iloc[:-1])
    monthly = read("monthly.csv").query("spec == 'four_iv' and mode == 'fixed'").copy()
    require(current.BASELINE == "four_iv" and monthly.weight_wq40Q.eq(0).all(), "WQ budget")
    monthly = monthly.drop(columns="weight_wq40Q")
    require(pd.PeriodIndex(monthly.month, freq="M").equals(w.index + 1) and
            pd.DatetimeIndex(monthly.formation_date).to_period("M").equals(w.index), "calendar")
    np.testing.assert_allclose(monthly[list(current.WEIGHTS)], w, atol=1e-12, rtol=0)
    np.testing.assert_allclose(monthly.v10, .9*monthly.v0+.1*monthly.mkt, atol=1e-12, rtol=0)
    stats = read("summary.csv").query("spec == 'four_iv' and mode == 'fixed' and period == 'full'").copy()
    require(stats.portfolio.tolist() == ["v0","v10"] and stats.n.eq(130).all(), "summary")
    stats["portfolio"] = stats.portfolio.str.upper()
    return {"current_monthly.csv": monthly, "current_summary.csv": stats,
            "risk_history.csv": legs.rename_axis("month").reset_index()}


def publish():
    data = tables()
    out = current.OUT
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        stage = Path(temp)/"release"
        stage.mkdir()
        for name, frame in data.items():
            frame.to_csv(stage/name, index=False, lineterminator="\n")
        record = dict(date="2026-12-15", spec=current.BASELINE, primary=current.DEFAULT_PORTFOLIO,
                      mode="fixed", cost_bp=10, sources=current.SOURCES, reason="interpretability",
                      manifest_hash=PIN, outputs={k:digest(stage/k) for k in data})
        (stage/"decision.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf8", newline="\n")
        if out.exists():
            for p in stage.iterdir():
                require(digest(p) == digest(out/p.name), "release mismatch: "+p.name)
        else:
            stage.rename(out)
    require(len(current.monthly()) == 130, "release length")
    print("Verified four_iv, 130 months, 4 sleeves, V0 + V10")


if __name__ == "__main__":
    publish()
