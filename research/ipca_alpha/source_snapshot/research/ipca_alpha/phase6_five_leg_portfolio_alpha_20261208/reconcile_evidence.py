"""Stages 1–3: publish source map and independently reconcile frozen aggregates."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from preflight import BASE, CLOCK, OLD, ROOT, RUNS, read, save, sha, verify


SIGNALS = {
    "core": "raw_momentum + build_intra_mom + all_chars_alpha3[high52w]; iv3_weights",
    "small": "rank_band; negative 12-month cumulative overnight return",
    "wq40Q": "all_chars_alpha4[wq_alpha40]",
    "neissQ": "-all_chars_alpha3[net_equity_iss]",
    "ipca": "archived production target_weight by date and PERMNO",
}
TOL = 1e-10


def main(run):
    assert Path.cwd().resolve() == ROOT and run.parent == RUNS
    prior = read(run / "00_preflight_isolation.json")
    inputs = prior["frozen_hashes"]
    verify(inputs)

    def table(name, frame, **kwargs):
        with (run / name).open("x", encoding="utf-8", newline="") as handle:
            frame.to_csv(handle, **kwargs)

    entries = []
    for leg, signal in SIGNALS.items():
        entries.append(dict(leg_id=leg, leg_name=leg, signal_function=signal,
                            target_position_function="archived targets" if leg == "ipca" else "_targets / decile_target",
                            execution_function="_target_sleeve / target_book",
                            execution_clock="next_open" if leg == "small" else "next_close",
                            holding_update_function="target_book" + (" / scaled_core" if leg == "core" else ""),
                            pnl_function="target_book / combined_net / ledger_month",
                            cost_function="trade_size / combined_net / ledger_month",
                            source_file="exp_combo_methods.py", source_hash=sha(ROOT / "exp_combo_methods.py"),
                            execution_source="holdings_ledger.py", execution_hash=sha(ROOT / "holdings_ledger.py"),
                            capital_source="results/fiveleg_improvement_20261201/p03_capital_ledger.py",
                            capital_hash=sha(OLD / "p03_capital_ledger.py")))
    table("01_strategy_source_map.csv", pd.DataFrame(entries), index=False)
    status = pd.read_csv(CLOCK / "portfolio_ipca_exposure_coverage.csv")
    status["direct_filled_daily_recovered"] = False
    status["direct_marked_daily_recovered"] = False
    status["regenerated_daily"] = False
    status["replay_blocker"] = "Historical FF file mismatch; exact historical CRSP vintage unverified"
    table("04_holdings_recovery_audit.csv", status, index=False)

    def indexed(frame):
        return frame.set_index("formation_date", verify_integrity=True).sort_index()

    ledger = indexed(pd.read_csv(OLD / "p03_pb/p03_ledger_monthly.csv"))
    dates = ledger.index
    assert len(ledger) == 131
    p01 = pd.read_csv(OLD / "reconciliation.csv").rename(columns={"date": "formation_date"})
    combo = indexed(p01.query("level == 'combined'")).loc[dates]
    legs = p01[p01.level.eq("leg") & p01.leg.isin(SIGNALS) & p01.formation_date.isin(dates)].copy()
    p04 = pd.read_csv(OLD / "long_short_attr.csv").rename(columns={"date": "formation_date"})
    weights = pd.read_csv(ROOT / "results/ipca_portfolio_evaluation/frozen_mapping_20261208/p03_pb_sleeve_weights.csv")
    weights = weights.melt(id_vars="formation_date", var_name="leg", value_name="capital_weight")
    legs = (legs.merge(weights, on=["formation_date", "leg"], validate="one_to_one")
            .merge(p04.query("level == 'leg'")[["formation_date", "leg", "weight", "long_contrib",
                                              "short_contrib", "hedge_contrib", "weighted_gross"]],
                   on=["formation_date", "leg"], validate="one_to_one"))
    assert len(legs) == 655
    np.testing.assert_allclose(legs.capital_weight, legs.weight, rtol=0, atol=TOL)
    np.testing.assert_allclose(legs.gross * legs.capital_weight, legs.weighted_gross, rtol=0, atol=TOL)
    legs["weighted_natural_net"] = legs.natural_net * legs.capital_weight
    legs["weighted_carry_out"] = legs.carry * legs.capital_weight
    sums = legs.groupby("formation_date")[["weighted_gross", "weighted_carry_out", "weighted_natural_net"]].sum()
    monthly = ledger.join(sums).join(combo[["combined_cost", "carry_in", "boundary_charge", "internal_cost"]])
    monthly["p04_combined_net"] = indexed(p04.query("level == 'PORT'")).combined_net
    monthly["recomputed_ls_net"] = (monthly.weighted_gross - monthly.weighted_carry_out
                                    + monthly.carry_in - monthly.combined_cost)
    interests = ["cash_interest", "proceeds_interest", "short_margin_interest", "futures_margin_interest"]
    costs = ["financing_cost", "borrow_fee", "unborrowable_cost", "futures_basis_roll_cost"]
    monthly["recomputed_total_net"] = monthly.recomputed_ls_net + monthly[interests].sum(axis=1) - monthly[costs].sum(axis=1)
    monthly["net_residual"] = monthly.recomputed_total_net - monthly.total_net
    monthly["excess_residual"] = monthly.recomputed_total_net - monthly.rf - monthly.excess_total
    monthly["natural_month_aggregate_verified"] = (
        monthly[["net_residual", "excess_residual"]].abs().max(axis=1).le(TOL)
        & (monthly.p04_combined_net - monthly.ls_net).abs().le(TOL)
        & (combo.recon_net - monthly.ls_net).abs().le(TOL)
        & (monthly.combined_cost - monthly.internal_cost - monthly.boundary_charge).abs().le(TOL)
    )
    alignment = indexed(pd.read_csv(CLOCK / "clock_boundary_evidence.csv"))
    assert alignment.index.equals(dates)
    monthly["aligned_portfolio_window_verified"] = False
    missing = monthly.reset_index()[["formation_date", "realized_month", "natural_month_aggregate_verified"]]
    missing["issue"] = alignment.aligned_return_status.to_numpy()
    missing["missing_evidence"] = np.where(alignment.model_available,
        "Opening and closing boundary-session total NAV P&L; financing and simulated order timing",
        "Frozen model factor for this formation; boundary-session total NAV P&L also unavailable")
    table("07_monthly_pnl_bridge.csv", monthly)
    table("08_monthly_leg_returns.csv", legs[["formation_date", "leg", "capital_weight", "gross", "carry",
                                              "internal_cost", "natural_net", "book_series_net", "weighted_natural_net",
                                              "long_contrib", "short_contrib", "hedge_contrib"]], index=False)
    table("09_monthly_cost_financing_hedge.csv", monthly[
        ["realized_month", "combined_cost", "boundary_charge", "internal_cost", "free_cash", "borrowing",
         "futures_notional", "long_notional", "short_notional", *interests, *costs]])
    table("10_return_clock_alignment.csv", alignment)
    table("11_reconciliation_exceptions.csv", missing, index=False)

    phase3 = BASE / "phase3_replication_20261204/A-K5"
    models = {}
    for label in ("restricted", "unrestricted"):
        with np.load(phase3 / f"fit_K5_{label}.npz", allow_pickle=False) as model:
            models[label] = {"G": list(model["G"].shape), "F": list(model["F"].shape)}
    assert models == {"restricted": {"G": [19, 5], "F": [5, 292]},
                      "unrestricted": {"G": [19, 6], "F": [5, 292]}}
    persisted = {}
    for name, filename in (("phase4_1_kps_20261208", "bootstrap_statistics.parquet"),
                           ("phase4_2_block_20261208", "block_bootstrap_statistics.parquet")):
        persisted[name] = pq.ParquetFile(BASE / name / filename).schema_arrow.names
    save(run / "phase6_evidence_summary.json", {
        "natural_month_aggregate_verified": int(monthly.natural_month_aggregate_verified.sum()),
        "max_net_residual": float(monthly.net_residual.abs().max()),
        "max_excess_residual": float(monthly.excess_residual.abs().max()),
        "leg_month_records": len(legs), "aligned_months": 0, "months_with_frozen_factors": int(alignment.model_available.sum()),
        "replay_executed": False, "fixed_beta_executed": False, "dynamic_executed": False,
        "model_shapes": models, "bootstrap_statistics_columns": persisted,
    })
    verify(inputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run.resolve())
