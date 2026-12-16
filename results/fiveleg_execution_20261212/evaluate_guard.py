"""Replay a single registered position guard with the adopted capital ledger."""
from __future__ import annotations

import numpy as np
import pandas as pd


SEED, REPS, BLOCK = 20261212, 2000, 12


def preflight(base):
    """Verify all frozen L18 inputs before loading them."""
    for name, expected in base.FROZEN_IPCA_SHA256.items():
        path = base.IPCA / name
        if name == "l18_core.py":
            path = base.ROOT / "research/ipca_alpha/source_snapshot/research/ipca_alpha/l18_core.py"
        if base._sha256(path) != expected:
            raise RuntimeError(f"Frozen L18 artifact changed: {name}")


def _replay(base, d, books, W, rf, cfg):
    exp, detail = base.p03.exposure_from_books(books, W, cost=base.COST, return_details=True)
    mix = base.c1.measured_short_mix(books, W, d.mcap, d.univ, dates=exp.index)
    exp = base.c1.attach_measured_mix(exp, mix)
    ledger, checks = base.p03.build_ledger(exp, rf, cfg)
    if not pd.DatetimeIndex(W.index).equals(ledger.index) or checks["n_margin_violations"] != 0:
        raise RuntimeError(f"IPCA guard P03 capital gate failed: {checks}")
    np.testing.assert_allclose(detail.net, ledger.ls_net, rtol=0, atol=1e-12)
    return ledger.join(detail[["turnover", "cost"]].rename(columns={"cost": "trade_cost"})).reset_index()


def evaluate(base, d, books, W, rf, cfg, got, output_dir):
    from ipca_inventory_guard import build_challenger

    art = base.ite.load_model_artifacts()
    fidelity = art["manifest"]["fidelity"]
    if set(fidelity) != {"5", "6"} or any(v["status"] != "PASS" for v in fidelity.values()):
        raise RuntimeError("Frozen full L18 fidelity gates did not pass")
    old_hold = base.ROOT / "results/ipca_full_ols_holdings_20100101.csv"
    targets, risk = build_challenger(d, books, W, art, base.ite.risk_inputs, old_hold)
    del art
    fs = pd.DatetimeIndex(W.index)
    if fs.tolist() != sorted(targets):
        raise RuntimeError("IPCA guard formation dates differ from H8")
    trade = base._trade_data(d, "2014-12-01", "2025-11-30")
    from decision_targets import raw_ipca_targets
    identity = base.ecm._target_sleeve(trade, raw_ipca_targets(old_hold), fs,
                                       trade.close, "next_close", cost=base.COST)
    zero = _replay(base, d, {**books, "ipca": identity}, W, rf, cfg)
    zero_gaps = {}
    for col in ("formation_date", "realized_month"):
        np.testing.assert_array_equal(zero[col].to_numpy(), got[col].to_numpy())
    for col in ("ls_net", "long_notional", "short_notional", "futures_notional", "trade_cost",
                "borrow_fee", "total_net", "turnover", "rf"):
        np.testing.assert_allclose(zero[col], got[col], rtol=0, atol=1e-12)
        zero_gaps[col] = float(np.max(np.abs(zero[col].to_numpy() - got[col].to_numpy())))
    del identity, zero
    changed = base.ecm._target_sleeve(trade, targets, fs, trade.close, "next_close", cost=base.COST)
    if list(changed) != list(fs) or any(m.execution_clock != "next_close" for m in changed.values()):
        raise RuntimeError("IPCA guard book does not share the adopted execution clock")
    candidate = _replay(base, d, {**books, "ipca": changed}, W, rf, cfg)
    for col in ("formation_date", "realized_month", "rf", "futures_notional"):
        np.testing.assert_array_equal(candidate[col].to_numpy(), got[col].to_numpy())
    a, b = candidate.total_net.to_numpy(), got.total_net.to_numpy()
    cash = got.rf.to_numpy()
    boot = base._paired_bootstrap(a - cash, b - cash, a, b, REPS, BLOCK, SEED)
    arms = {"adopted_v0": got, "inventory_guard": candidate}
    segments = []
    for name, frame in arms.items():
        for period, subgroup in (("full", frame), ("early", frame.iloc[:60]), ("late", frame.iloc[60:])):
            segments.append(base._stats(subgroup, name) | {"period": period})
    pd.concat([df.assign(arm=key) for key, df in arms.items()], ignore_index=True).to_csv(
        output_dir / "ipca_monthly.csv", index=False)
    pd.DataFrame(segments).to_csv(output_dir / "ipca_summary.csv", index=False)
    pd.DataFrame([boot | {"seed": SEED, "block": BLOCK, "reps": REPS}]).to_csv(
        output_dir / "ipca_bootstrap.csv", index=False)
    risk.to_csv(output_dir / "ipca_ex_ante.csv", index=False)
    pd.DataFrame([zero_gaps]).to_csv(output_dir / "ipca_zero_gate.csv", index=False)
    print(f"IPCA paired results: {boot}", flush=True)
