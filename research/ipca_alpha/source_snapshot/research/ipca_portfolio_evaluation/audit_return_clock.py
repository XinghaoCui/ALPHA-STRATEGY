"""Reconcile frozen return records without running strategy or estimating alpha."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from audit_frozen_sources import BASE, LEGS, PH3, ROOT, STRATEGY, date_index, read_json, sha


PREVIOUS = ROOT / "results/ipca_portfolio_evaluation/frozen_mapping_20261208"
OUT = ROOT / "results/ipca_portfolio_evaluation/return_clock_20261208"
K48 = BASE / "k4k8_sensitivity_20261208"
PH5 = BASE / "phase5_missing_data_20261208_r02"
TOL = 1e-12


def csv_hashes(root, files):
    return {root / name: digest for name, digest in files.items()}


def check(hashes):
    for path, expected in hashes.items():
        if sha(path) != expected:
            raise RuntimeError(f"Frozen input changed: {path}")


def main():
    assert sys.dont_write_bytecode and OUT.parent.is_dir() and ROOT == Path.cwd().resolve()
    manifest = read_json(PREVIOUS / "mapping_manifest.json")
    replication = read_json(PH3 / "reproducibility_manifest.json")
    obs = read_json(K48 / "reproducibility_manifest.json")
    protection = read_json(PH5 / "phase5_config.json")
    assert manifest["gate_D_original_status"] == protection["gate_D"] == obs["gate_D_original_status"] == "FAIL"
    protected = {ROOT / p: h for p, h in protection["protected_files"].items()}
    frozen = {ROOT / p: h for p, h in manifest["sources_sha256"].items()}
    frozen.update(csv_hashes(PREVIOUS, manifest["derived_csv_sha256"]))
    frozen.update({PH3 / item["path"]: item["sha256"] for item in replication["files"]})
    frozen.update({K48 / item["path"]: item["sha256"] for item in obs["outputs"]})
    ff = next(ROOT / p for p in replication["inputs"] if p.endswith("CRSP\\ff_factors_daily.parquet"))
    frozen[ff] = replication["inputs"][str(ff)]
    record_paths = {
        "P01 reconciliation": STRATEGY / "reconciliation.csv",
        "P01 baseline": STRATEGY / "baseline_monthly.csv",
        "P04 long/short attribution": STRATEGY / "long_short_attr.csv",
        "P04 selected stock and leg contributions": STRATEGY / "worst_months.csv",
        "P02 fixed alternate sleeve target": STRATEGY / "ipca_fixed_targets.csv",
        "P02 fixed alternate sleeve return": STRATEGY / "ipca_fixed_returns.csv",
        "Daily rebalance experiment": ROOT / "results/daily_rebalance_series_u3000.csv",
        "Older flagship experiment": ROOT / "results/flagship_revisit_series_u3000.csv",
        "Market daily RF": ff,
    }
    frozen.update({p: sha(p) for p in record_paths.values() if p not in frozen})
    hashes = frozen | protected
    for path in frozen.keys() & protected.keys():
        assert frozen[path] == protected[path]
    check(hashes)

    ledger = date_index(pd.read_csv(PREVIOUS / "p03_pb_verified_ledger.csv"))
    alignment = date_index(pd.read_csv(PREVIOUS / "month_alignment.csv"))
    for column in ("execution_date", "realization_date"):
        alignment[column] = pd.to_datetime(alignment[column])
    ex = date_index(pd.read_csv(PREVIOUS / "p02_ex_ipca_return_control.csv"))
    assert ledger.index.equals(alignment.index) and len(ex) == 130 and len(ledger) == 131
    rec = pd.read_csv(record_paths["P01 reconciliation"]).rename(columns={"date": "formation_date"})
    combo = date_index(rec.query("level == 'combined'")).loc[ledger.index]
    base = date_index(pd.read_csv(record_paths["P01 baseline"])).loc[ledger.index]
    attr = pd.read_csv(record_paths["P04 long/short attribution"]).rename(columns={"date": "formation_date"})
    port = date_index(attr.query("level == 'PORT'")).loc[ledger.index]
    weights = date_index(pd.read_csv(PREVIOUS / "p03_pb_sleeve_weights.csv"))
    for candidate in (combo.combined_net, combo.recon_net, base.port_net, port.combined_net):
        np.testing.assert_allclose(candidate, ledger.ls_net, rtol=0, atol=TOL)
    np.testing.assert_allclose(combo.combined_cost, ledger.implied_model_transaction_cost, rtol=0, atol=TOL)
    worst = pd.read_csv(record_paths["P04 selected stock and leg contributions"])
    targets = pd.read_csv(PREVIOUS / "ipca_target_coverage_summary.csv").set_index("side")
    target_path = ROOT / "results/ipca_full_ols_holdings_20100101.csv"
    target_bytes = target_path.read_bytes()
    target_crlf_hash = hashlib.sha256(target_bytes.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()
    p02 = read_json(STRATEGY / "p02_config.json")
    historic_targets_hash16 = p02["data"]["published_holdings"]["sha256_16"]
    assert target_crlf_hash.startswith(historic_targets_hash16)
    rf = pd.read_parquet(ff, columns=["date", "rf"]).set_index("date")["rf"].sort_index()
    assert rf.index.is_unique and rf.notna().all()
    np.testing.assert_allclose((1 + rf).groupby(rf.index.to_period("M")).prod().sub(1).loc[
        pd.to_datetime(ledger.realized_month).dt.to_period("M")], ledger.rf, atol=TOL, rtol=0)
    for k in (4, 5, 6, 8):
        model = K48 / "A" if k in (4, 8) else PH3 / f"A-K{k}"
        with (
            np.load(model / f"fit_K{k}_restricted.npz", allow_pickle=False) as f,
            np.load(model / "moments.npz", allow_pickle=False) as m,
        ):
            assert f["F"].shape == (k, 292) and f["G"].shape == (19, k)
            assert np.isfinite(f["F"]).all() and len(set(m["dates"])) == 292
            assert set(alignment.index[alignment.model_available].to_numpy()) <= set(m["dates"])
            if k == 4:
                dates = m["dates"].copy()
            else:
                np.testing.assert_array_equal(dates, m["dates"])

    bridge = alignment.join(combo[["combined_cost", "carry_in", "boundary_charge", "internal_cost"]])
    first = pd.Series(rf.index, index=rf.index).groupby(rf.index.to_period("M")).min()
    last = pd.Series(rf.index, index=rf.index).groupby(rf.index.to_period("M")).max()
    period = pd.to_datetime(bridge.realized_month).dt.to_period("M")
    bridge["calendar_first_trading_day"] = period.map(first)
    bridge["calendar_last_trading_day"] = period.map(last)
    rows = bridge.model_available
    assert bridge.loc[rows, "calendar_first_trading_day"].equals(
        bridge.loc[rows, "execution_date"].rename("calendar_first_trading_day"))
    bridge.loc[rows, "rf_omitted_first_day"] = bridge.loc[rows, "execution_date"].map(rf)
    bridge.loc[rows, "rf_added_next_first_day"] = bridge.loc[rows, "realization_date"].map(rf)
    b = bridge.loc[rows]
    transformed = (1 + b.rf) / (1 + b.rf_omitted_first_day) * (1 + b.rf_added_next_first_day) - 1
    np.testing.assert_allclose(transformed, b.matched_rf_return, atol=TOL, rtol=0)
    bridge["full_first_session_nav_bridge_verified"] = False
    bridge["aligned_return_status"] = np.where(rows, "MISSING_COMPLETE_BOUNDARY_LEDGER", "MISSING_FROZEN_FACTOR")

    coverage = []
    for leg in LEGS:
        local = date_index(rec[(rec.level == "leg") & (rec.leg == leg)]).loc[ledger.index]
        attrib = date_index(attr[(attr.level == "leg") & (attr.leg == leg)]).loc[ledger.index]
        assert local.natural_net.notna().all() and local.carry.notna().all()
        np.testing.assert_allclose(attrib.weight, weights[leg], rtol=0, atol=TOL)
        coverage.append(dict(book=leg, evidence_basis="formation_target_only" if leg == "ipca" else "monthly_aggregate_only",
                             strategy_months=131, capital_weight_months=131, aggregate_pnl_months=len(local),
                             complete_actual_stock_book="unknown",
                             actual_holding_count_coverage=np.nan, actual_abs_weight_coverage=np.nan,
                             target_count_coverage=targets.loc["all", "count_coverage"] if leg == "ipca" else np.nan,
                             target_abs_weight_coverage=targets.loc["all", "weight_coverage"] if leg == "ipca" else np.nan))
    coverage.append(dict(book="five_leg", evidence_basis="monthly_netting_and_capital_ledger", strategy_months=131,
                         capital_weight_months=131, aggregate_pnl_months=131, complete_actual_stock_book="unknown"))
    coverage.append(dict(book="ex_ipca", evidence_basis="P02_c_strict4_monthly_return_only", strategy_months=131,
                         capital_weight_months=np.nan, aggregate_pnl_months=len(ex), complete_actual_stock_book="unknown"))
    for side in ("long", "short"):
        coverage.append(dict(book="ipca_" + side, evidence_basis="formation_target_only", strategy_months=131,
                             capital_weight_months=131, aggregate_pnl_months=131, complete_actual_stock_book="unknown",
                             target_count_coverage=targets.loc[side, "count_coverage"],
                             target_abs_weight_coverage=targets.loc[side, "weight_coverage"]))
    check(hashes)
    OUT.mkdir(exist_ok=True)
    bridge.to_csv(OUT / "clock_boundary_evidence.csv")
    pd.DataFrame(coverage).to_csv(OUT / "portfolio_ipca_exposure_coverage.csv", index=False)
    pd.DataFrame([{
        "date": date, "P03_ls_net": ledger.loc[date, "ls_net"],
        "P01_combined_net": combo.loc[date, "combined_net"],
        "P04_combined_net": port.loc[date, "combined_net"],
        "P01_order_cost": combo.loc[date, "combined_cost"],
        "model_transaction_cost_from_turnover": ledger.loc[date, "implied_model_transaction_cost"],
    } for date in ledger.index]).to_csv(OUT / "frozen_pnl_reconciliation.csv", index=False)
    audit = dict(
        historical_gate_D="FAIL", p03_months=131, rf_bridge_verified_months=int(rows.sum()),
        whole_portfolio_boundary_pnl_verified_months=0, exact_window_regression_months=0,
        p01_combined_carry_months=int(combo.carry_in.notna().sum()),
        p04_sampled_stock_months=int(worst.loc[worst.level == "stock", "formation_date"].nunique()),
        p04_sampled_stock_rows=int(worst.level.eq("stock").sum()), ex_ipca_p02_months=len(ex),
        production_ipca_target_historical_hash16=historic_targets_hash16,
        production_ipca_target_sha256=frozen[target_path],
        production_ipca_target_sha256_crlf_equivalent=target_crlf_hash,
        historic_ff_hash16=p02["data"]["ff"]["sha256_16"],
        production_loader_local_paths_exist={name: (ROOT / "Data" / name).exists()
                                             for name in ("crsp_clean_daily.parquet", "ff_factors_daily.parquet")},
        p01_order_cost_vs_turnover_max_abs=float((combo.combined_cost-ledger.implied_model_transaction_cost).abs().max()),
        protected_files_verified_before_and_after=len(hashes),
        source_hashes={str(p): h for p, h in frozen.items()},
        phase5_protection_inventory_sha256=sha(PH5 / "phase5_config.json"),
    )
    (OUT / "clock_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
