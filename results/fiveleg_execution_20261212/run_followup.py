"""One production reconstruction shared by the three follow-up diagnostics."""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent / "ipca_validation_sharpe_20261212"))
import ipca_validation_experiment as base
from production_orders import audit_borrow, audit_orders, capacity_orders


def summary(month: pd.DataFrame, cap: pd.DataFrame, borrow: pd.DataFrame) -> dict:
    excess = month.total_net - month.rf
    return dict(n_months=len(month), sharpe=float(np.sqrt(12) * excess.mean() / excess.std(ddof=1)),
                cagr=float(np.prod(1 + month.total_net) ** (12 / len(month)) - 1),
                months_with_crossing=int(month.crossed_symbols.gt(0).sum()),
                crossed_security_sessions=int(month.crossed_symbols.sum()),
                canceled_share_of_child=float(month.canceled_notional.sum() / month.child_notional.sum()),
                fee_saved_bp_annual=float(120000 * month.fee_savings.mean()),
                max_order_error=float(month.order_error.max()), max_fee_error=float(month.fee_error.max()),
                equity_orders=int(cap.order_count.sum()),
                max_order_adv=float(cap.participation_max.max()),
                above_adv_count=int(cap.above_adv_count.sum()),
                above_adv_notional_fraction=float(cap.above_adv_notional.sum() / cap.stock_notional.sum()),
                no_adv_notional_fraction=float(cap.missing_notional.sum() / cap.stock_notional.sum()),
                unfilled_1d_notional_fraction=float(cap.unfilled_1d.sum() / cap.stock_notional.sum()),
                unfilled_3d_notional_fraction=float(cap.unfilled_3d.sum() / cap.stock_notional.sum()),
                whole_month_tier_fallback=int(borrow.tier_cutoff_fallback.sum()),
                months_missing_short_cap=int(borrow.missing_cap_count.gt(0).sum()),
                missing_short_cap_notional_fraction=float(borrow.missing_cap_notional.sum() / borrow.total_short_notional.sum()))


def run(orders_only: bool) -> None:
    if not orders_only:
        from evaluate_guard import preflight
        preflight(base)
    print("[1] Rebuild adopted five legs on one shared CRSP panel", flush=True)
    d0 = base.prepare(None, None, top_univ=3000)
    active = d0.close.columns[d0.univ.any(axis=0).to_numpy()]
    d = base.FactorData(d0.close[active], d0.ret[active], d0.mcap[active], d0.dollarvol[active],
                        d0.ff, d0.rebal, d0.univ[active])
    del d0
    gc.collect()
    scores, ibes_targets, target_map, op, _ = base._score_signals(d)
    del scores
    gc.collect()
    books, weights = base._build_production_books(d, target_map, op)
    del op
    gc.collect()
    ids = pd.DatetimeIndex(weights.index)
    ibes_dates = d.rebal[(d.rebal >= "2010-01-01") & (d.rebal <= "2025-10-31")]
    ibes_book = base._pad_book(base.ecm._target_sleeve(
        d, ibes_targets, ibes_dates, d.close, "next_close", cost=base.COST), ibes_dates)
    gc.collect()
    rf = base.p01.rf_monthly(base.p01.load_rf_daily())
    cfg = base.c1.load_cap_configs()["PB"]
    got, reconciliation, recon = base._baseline_gate(books, weights, ibes_book, d, rf, cfg)
    if not pd.DatetimeIndex(got.formation_date).equals(ids):
        raise ValueError("Baseline date gate failed")
    from research_ibes_small_replacement_h8 import fixed_allocations

    W = fixed_allocations(weights)["replace_small_ibes6"]
    books["ibes"] = ibes_book
    print("[2] Audit combined next-close orders and capacity", flush=True)
    orders_month, orders, net_targets, borrow_targets, prod = audit_orders(books, W, base.COST)
    frozen = pd.read_csv(base.ADOPT / "adoption_monthly_ibes6.csv", parse_dates=["formation_date", "realized_month"])
    frozen = frozen.sort_values("formation_date").reset_index(drop=True)
    np.testing.assert_array_equal(frozen.formation_date.to_numpy("datetime64[ns]"), ids.to_numpy("datetime64[ns]"))
    for col, old in (("net", "ls_net"), ("cost", "trade_cost"), ("turnover", "turnover")):
        np.testing.assert_allclose(prod[col], got[old], rtol=0, atol=1e-12)
        np.testing.assert_allclose(prod[col], frozen[old], rtol=0, atol=1e-12)
        gap = float(np.max(np.abs(prod[col].to_numpy() - frozen[old].to_numpy())))
        reconciliation[f"max_abs_diff_{old}"] = reconciliation.reference.map({"adoption": gap})
    out = got[["formation_date", "realized_month", "total_net", "rf", "trade_cost", "turnover",
               "ls_net", "short_notional", "fallback_uniform"]].merge(
                   orders_month, on="formation_date", validate="one_to_one")
    cap, tail = capacity_orders(orders, d)
    borrow = audit_borrow(borrow_targets, d, base.c1.size_tiers)
    np.testing.assert_allclose(borrow.total_short_notional, out.short_notional, rtol=0, atol=1e-12)
    if borrow.fallback_flag.tolist() != out.fallback_uniform.tolist():
        raise ValueError("Borrow audit does not reproduce the baseline fallback flags")
    if len(out) != len(cap) or len(out) != len(borrow):
        raise ValueError("Incomplete diagnostic formation dates")
    out.to_csv(HERE / "orders_monthly.csv", index=False)
    cap.to_csv(HERE / "capacity_monthly.csv", index=False)
    tail.to_csv(HERE / "capacity_tail.csv", index=False)
    borrow.to_csv(HERE / "borrow_monthly.csv", index=False)
    reconciliation.to_csv(HERE / "baseline_gate.csv", index=False)
    first = summary(out, cap, borrow) | {"margin_violations": recon["n_margin_violations"]}
    (HERE / "execution_summary.json").write_text(json.dumps(first, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(first), flush=True)
    del orders, borrow_targets
    if orders_only:
        return
    print("[3] Match disclosed Insider buy events within adopted net shorts", flush=True)
    from decision_targets import intended_net_shorts, raw_ipca_targets
    from insider_netshort import diagnose

    old_ipca = raw_ipca_targets(ROOT / "results/ipca_full_ols_holdings_20100101.csv")
    intended = intended_net_shorts(d, books, W, target_map, ibes_targets, old_ipca)
    del target_map, ibes_targets, old_ipca, net_targets
    event_month, event_summary = diagnose(d, intended)
    event_month.to_csv(HERE / "insider_monthly.csv", index=False)
    event_summary.to_csv(HERE / "insider_summary.csv", index=False)

    print("[4] Replay one full-L18 risk guard around the production K9 targets", flush=True)
    from evaluate_guard import evaluate
    evaluate(base, d, books, W, rf, cfg, got, HERE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders-only", action="store_true")
    run(parser.parse_args().orders_only)
