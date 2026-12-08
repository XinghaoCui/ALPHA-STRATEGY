"""Read-only reconciliation of frozen P03 artifacts and Panel A clock metadata."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
STRATEGY = ROOT / "results/fiveleg_improvement_20261201"
BASE = ROOT / "results/independent_ipca_alpha"
PH3 = BASE / "phase3_replication_20261204"
OUT = ROOT / "results/ipca_portfolio_evaluation/frozen_mapping_20261208"
LEGS = ["core", "small", "wq40Q", "neissQ", "ipca"]
TOL = 1e-12


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def date_index(frame):
    return frame.assign(formation_date=pd.to_datetime(frame.formation_date)).set_index(
        "formation_date", verify_integrity=True).sort_index()


def main():
    assert Path.cwd().resolve() == ROOT
    release_path = PH3 / "conditional_research_release.json"
    release = read_json(release_path)
    assert release["gate_d_original_status"] == "FAIL" and release["conditional_research_release"]
    panel_path = Path(release["panels"]["A"]["path"])
    p03 = STRATEGY / "p03_pb/p03_ledger_monthly.csv"
    a2 = STRATEGY / "a2_monthly.csv"
    wpath = STRATEGY / "a2_weights.csv"
    p02 = STRATEGY / "p02_variant_returns.csv"
    target_path = ROOT / "results/ipca_full_ols_holdings_20100101.csv"
    phase5 = BASE / "phase5_missing_data_20261208_r02/phase5_config.json"
    model_files = [PH3 / "A-K5" / name for name in
                   ("moments.npz", "fit_K5_restricted.npz", "fit_K5_unrestricted.npz")]
    ph3_manifest = PH3 / "reproducibility_manifest.json"
    expected = {item["path"].replace("\\", "/"): item["sha256"]
                for item in read_json(ph3_manifest)["files"]}
    explicit_paths = [
        p03, STRATEGY / "p03_pb/p03_config.json", STRATEGY / "p03_pb/p03_reconciliation.csv",
        STRATEGY / "p03_regt/p03_ledger_monthly.csv", a2, wpath, p02, target_path, panel_path,
        release_path, ph3_manifest, phase5, ROOT / "exp_combo_methods.py", ROOT / "holdings_ledger.py",
        *(STRATEGY / name for name in ("a2_minvar.py", "p03_capital_ledger.py", "p04_attribution.py",
                                      "p02_ipca_reconnect.py", "p01_baseline.py", "p02_config.json",
                                      "p02_variant_summary.csv", "leave_one_out.csv")),
        *model_files,
    ]
    explicit = {path: sha(path) for path in explicit_paths}
    assert explicit[panel_path] == release["panels"]["A"]["sha256"]
    for path in model_files:
        assert explicit[path] == expected[path.relative_to(PH3).as_posix()]
    protected = {Path(path): digest for path, digest in read_json(phase5)["protected_files"].items()}
    for path, digest in protected.items():
        assert explicit.get(path, None) in (None, digest)

    def verify_inputs():
        for path, digest in (explicit | protected).items():
            if sha(path) != digest:
                raise RuntimeError(f"Frozen SHA256 mismatch: {path}")

    verify_inputs()
    ledger = date_index(pd.read_csv(p03))
    assert ledger.realized_month.str[:7].tolist() == pd.period_range(
        "2015-02", "2025-12", freq="M").astype(str).tolist()
    control = date_index(pd.read_csv(a2).query("cell_id == 'IV_ROLL'"))
    w = date_index(pd.read_csv(wpath).query("cell_id == 'IV_ROLL'"))
    assert ledger.index.equals(control.index) and ledger.index.isin(w.index).all()
    w = w.loc[ledger.index, LEGS]
    for col in ledger:
        if pd.api.types.is_float_dtype(ledger[col]):
            np.testing.assert_allclose(ledger[col], control[col], atol=TOL, rtol=0)
        else:
            pd.testing.assert_series_equal(ledger[col], control[col])
    np.testing.assert_allclose(w, control[["w_" + c for c in LEGS]], atol=TOL, rtol=0)
    np.testing.assert_allclose(w.sum(axis=1), 1, atol=TOL, rtol=0)
    assert (w >= 0).all().all()
    np.testing.assert_allclose(ledger.total_net - ledger.rf, ledger.excess_total, atol=TOL, rtol=0)
    interests = ["cash_interest", "proceeds_interest", "short_margin_interest", "futures_margin_interest"]
    costs = ["financing_cost", "borrow_fee", "unborrowable_cost", "futures_basis_roll_cost"]
    recalculated = ledger.ls_net + ledger[interests].sum(axis=1) - ledger[costs].sum(axis=1)
    np.testing.assert_allclose(recalculated, ledger.total_net, atol=TOL, rtol=0)
    p02_returns = pd.read_csv(p02)
    p02_window = ledger.loc[ledger.realized_month.str[:7].between("2015-02", "2025-11")]
    assert len(p02_returns) == len(p02_window)
    np.testing.assert_allclose(p02_returns.a_hist_ipca5, p02_window.total_net, atol=TOL, rtol=0)
    # Historical P02 output omitted its index. Attach only after baseline equality and review of its shared-index writer.
    ex_ipca = p02_window[["realized_month", "rf"]].copy()
    ex_ipca["total_net"] = p02_returns.c_strict4.to_numpy()
    ex_ipca["excess_total"] = ex_ipca.total_net - ex_ipca.rf

    panel = pd.read_parquet(panel_path, columns=[
        "permno", "formation_date", "execution_date", "realization_date", "matched_rf_return", "label_available",
    ])
    assert len(panel) == 784100 and panel.label_available.sum() == 783228
    assert not panel.duplicated(["formation_date", "permno"]).any()
    tm = panel.groupby("formation_date")
    track = ["execution_date", "realization_date", "matched_rf_return"]
    assert (tm[track].nunique() == 1).all().all()
    clocks = tm[track].first()
    with np.load(model_files[0], allow_pickle=False) as m:
        np.testing.assert_array_equal(m["dates"], clocks.index.to_numpy())
    alignment = ledger[["realized_month", "rf"]].join(clocks)
    alignment["model_available"] = alignment.execution_date.notna()
    month = pd.to_datetime(alignment.realized_month).dt.to_period("M")
    alignment["execution_in_ledger_month"] = alignment.execution_date.dt.to_period("M").eq(month)
    alignment["model_exit_after_ledger_month"] = alignment.realization_date.dt.to_period("M").gt(month)
    alignment["panel_rf_minus_p03_rf"] = alignment.matched_rf_return - alignment.rf
    # The production source directly reads these targets. Its historical end_weight is not used by the P03 book.
    targets = pd.read_csv(target_path, usecols=["date", "permno", "target_weight"], parse_dates=["date"])
    targets = targets.rename(columns={"date": "formation_date"})
    assert not targets.duplicated(["formation_date", "permno"]).any()
    targets = targets[targets.formation_date.isin(ledger.index) & targets.target_weight.ne(0)]
    target_join = targets.merge(panel, on=["formation_date", "permno"], how="left", validate="one_to_one",
                                indicator=True)
    target_join["formation_matched"] = target_join["_merge"].eq("both")
    target_join["labeled_matched"] = target_join.label_available.eq(True)
    target_join["abs_weight"] = target_join.target_weight.abs()
    target_join["side"] = np.where(target_join.target_weight.gt(0), "long", "short")
    target_join["matched_weight"] = target_join.abs_weight.where(target_join.formation_matched, 0)
    target_join["labeled_weight"] = target_join.abs_weight.where(target_join.labeled_matched, 0)
    columns = dict(target_count=("permno", "size"), matched_count=("formation_matched", "sum"),
                   labeled_count=("labeled_matched", "sum"), target_abs_weight=("abs_weight", "sum"),
                   matched_abs_weight=("matched_weight", "sum"), labeled_abs_weight=("labeled_weight", "sum"))
    coverage = target_join.groupby(["formation_date", "side"]).agg(**columns)
    totals = target_join.groupby("side").agg(**columns)
    totals.loc["all"] = totals.sum()
    for table in (coverage, totals):
        table["count_coverage"] = table.matched_count / table.target_count
        table["weight_coverage"] = table.matched_abs_weight / table.target_abs_weight
        table["unmatched_abs_weight"] = table.target_abs_weight - table.matched_abs_weight
        table["labeled_weight_coverage"] = table.labeled_abs_weight / table.target_abs_weight
    verify_inputs()
    # combined_net and target_book apply 10 bp to traded notional, including the
    # internal trades. A2 turn-over is one half of that same traded notional.
    transaction_cost = 2 * 0.001 * control.turnover
    assert transaction_cost.notna().all() and transaction_cost.ge(0).all()
    OUT.mkdir(parents=True, exist_ok=True)
    ledger.assign(recalculated_total_net=recalculated,
                  implied_model_transaction_cost=transaction_cost).to_csv(OUT / "p03_pb_verified_ledger.csv")
    w.to_csv(OUT / "p03_pb_sleeve_weights.csv")
    ex_ipca.to_csv(OUT / "p02_ex_ipca_return_control.csv")
    alignment.to_csv(OUT / "month_alignment.csv")
    coverage.to_csv(OUT / "ipca_target_coverage_monthly.csv")
    totals.to_csv(OUT / "ipca_target_coverage_summary.csv")
    verify_inputs()
    output = {name.name: sha(name) for name in sorted(OUT.glob("*.csv"))}
    summary = {
        "research_only": True,
        "gate_D_original_status": "FAIL",
        "writes": [str(Path(__file__).parent), str(OUT)],
        "p03_realization_months": len(ledger),
        "a2_ledger_fields_reconciled": len(ledger.columns),
        "capitalized_ledger_identity_max_abs": float((recalculated - ledger.total_net).abs().max()),
        "ex_ipca_monthly_return_count": len(ex_ipca),
        "ex_ipca_index_anchor_max_abs": float(np.max(np.abs(p02_returns.a_hist_ipca5 - p02_window.total_net.to_numpy()))),
        "exact_formation_months_available": int(alignment.model_available.sum()),
        "model_exit_after_ledger_month": int(alignment.model_exit_after_ledger_month.sum()),
        "rf_max_abs_difference": float(alignment.panel_rf_minus_p03_rf.abs().max()),
        "rf_difference_gt_1e_12_months": int(alignment.panel_rf_minus_p03_rf.abs().gt(TOL).sum()),
        "futures_notional_abs_min": float(ledger.futures_notional.min()),
        "futures_notional_abs_max": float(ledger.futures_notional.max()),
        "futures_notional_abs_mean": float(ledger.futures_notional.abs().mean()),
        "production_protection_inventory": len(protected),
        "tracked_inputs_unchanged": len(explicit | protected),
        "sources_sha256": {str(path): digest for path, digest in explicit.items()},
        "runner_sha256": sha(Path(__file__)),
        "derived_csv_sha256": output,
    }
    (OUT / "mapping_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
