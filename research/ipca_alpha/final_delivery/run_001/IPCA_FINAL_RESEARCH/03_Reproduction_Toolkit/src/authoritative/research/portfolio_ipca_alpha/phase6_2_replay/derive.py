"""Audit realized component-book positions and quarantine uncertified NAV windows."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from replay import BASE, LEGS, ROOT, RUNS, load, save, sha, verify


NAMES = ("constant size mom rev bm gp ag accr lev ep roe roa cfo_at ato pm capx_at issuance accr_bs rd_at").split()


def main(out):
    assert Path.cwd().resolve() == ROOT and out.parent == RUNS
    assert (out / "monthly_replay_status.json").is_file()
    assert not (out / "derived_status.json").exists()
    obs = load(out / "monthly_replay_status.json")
    panel = Path(load(BASE / "phase3_replication_20261204/conditional_research_release.json")["panels"]["A"]["path"])
    assert sha(panel) == "bf198bdb246b8a612fb1955889f7f606e6b52f20f64954376ad2926da4c04302"
    raw = pd.read_parquet(panel, columns=["formation_date","permno","execution_date","realization_date",*NAMES])
    ref = raw.set_index(["formation_date","permno"], verify_integrity=True).sort_index()
    del raw
    with np.load(BASE / "phase3_replication_20261204/A-K5/fit_K5_unrestricted.npz", allow_pickle=False) as f:
        assert f["G"].shape == (19, 6)
        gamma_alpha = f["G"][:, -1]
    with np.load(BASE / "phase3_replication_20261204/A-K5/fit_K5_restricted.npz", allow_pickle=False) as f:
        assert f["G"].shape == (19, 5)
        gamma_beta = f["G"]
    beta_columns = [f"individual_beta_R_{i}" for i in range(1, 6)]
    weights = pd.read_csv(out / "replayed_capital_weights.csv", index_col=0, parse_dates=True)
    scaling = pd.read_csv(out / "core_scaling_and_hedge.csv", index_col=0, parse_dates=True)
    fills = pd.read_parquet(out / "04_executed_positions.parquet", columns=[
        "leg","permno","execution_date","signal_formation_date","traded_dollars","after_dollars",
    ])
    placed = fills.loc[fills.traded_dollars.ne(0), [
        "leg","permno","execution_date","signal_formation_date",
    ]].sort_values("execution_date")
    marks = pq.ParquetFile(out / "marked_positions_component_books.parquet")
    daily_rows, monthly_rows, rejected_rows, stock_keys, exposures = [], [], [], [], []
    with pq.ParquetWriter(out / "08_ipca_holdings_mapping.parquet", pa.schema([
        ("leg", pa.string()), ("formation_date", pa.timestamp("ns")), ("holding_date", pa.timestamp("ns")),
        ("permno", pa.int64()), ("book_capital_weight", pa.float64()),
        ("stock_signed_weight", pa.float64()), ("panel_execution_date", pa.timestamp("ns")),
        ("execution_date", pa.timestamp("ns")), ("signal_formation_date", pa.timestamp("ns")),
        ("matched", pa.bool_()), ("individual_alpha_U", pa.float64()), ("timing_status", pa.string()),
        *((name, pa.float64()) for name in beta_columns),
    ])) as writer:
        for batch in marks.iter_batches(batch_size=180000):
            f = batch.to_pandas()
            f = f[f.book_formation_date.isin(weights.index) & f.opening_dollars.ne(0)].copy()
            if f.empty:
                continue
            f["book_capital_weight"] = np.nan
            for leg in LEGS:
                rows = f.leg.eq(leg)
                f.loc[rows,"book_capital_weight"] = f.loc[rows,"book_formation_date"].map(weights[leg])
            f["scale"] = f.book_capital_weight
            core = f.leg.eq("core")
            f.loc[core, "scale"] *= f.loc[core, "book_formation_date"].map(scaling.leverage)
            assert f["scale"].notna().all()
            f["stock_signed_weight"] = f.opening_dollars * f["scale"]
            f["intraday"] = (f.close_mark_dollars-f.opening_dollars) * f["scale"]
            f["next_session_component"] = (f.end_mark_dollars-f.close_mark_dollars) * f["scale"]
            f["position_rows"] = 1
            for date, part, kind in ((f.session_start, f.intraday, "session_start_to_close"),
                                      (f.session_end, f.next_session_component, "close_to_next_session")):
                if kind == "close_to_next_session":
                    # Close-clock legs realize full next close-to-close P&L in this field.
                    component = np.where(f.clock.eq("next_close"), "close_to_close", "overnight_to_open")
                else:
                    component = kind
                a = f.assign(value_date=date, raw_stock_pnl=part, component=component)
                daily_rows.append(a.groupby(["book_formation_date","value_date","leg","component"])[
                    ["raw_stock_pnl","source_return_missing","position_rows"]].sum())
            keys = pd.MultiIndex.from_arrays([f.book_formation_date, f.permno], names=ref.index.names)
            z = ref.reindex(keys)
            linked = z.constant.notna().to_numpy()
            f["matched"] = linked
            f["panel_execution_date"] = z.execution_date.to_numpy()
            f["holding_date"] = f.session_start
            f["formation_date"] = f.book_formation_date
            z_values = z[NAMES].to_numpy()
            f["individual_alpha_U"] = z_values @ gamma_alpha
            f[beta_columns] = z_values @ gamma_beta
            compatible = ((f.holding_date >= f.panel_execution_date) &
                          (f.holding_date <= z.realization_date.to_numpy()))
            f["timing_status"] = np.select([~f.matched, f.clock.eq("next_open"), compatible],
                                            ["NO_PANEL_KEY","OPEN_CLOCK_REQUIRES_RECONCILIATION","DATE_COVERED"],
                                            default="OUTSIDE_FROZEN_DATES")
            observed_dates = pd.merge_asof(f.sort_values("holding_date"), placed,
                                            left_on="holding_date", right_on="execution_date",
                                            by=["leg","permno"], direction="backward")
            writer.write_table(pa.Table.from_pandas(observed_dates[list(writer.schema.names)], preserve_index=False,
                                                    schema=writer.schema))
            f["abs_weight"] = f.stock_signed_weight.abs()
            f["matched_abs"] = f.abs_weight.where(linked, 0)
            f["matched_signed"] = f.stock_signed_weight.where(linked, 0)
            f["side"] = np.where(f.stock_signed_weight.gt(0),"long","short")
            c = ["position_rows","matched","abs_weight","matched_abs","stock_signed_weight","matched_signed"]
            monthly_rows.append(f.groupby(["formation_date","leg","side"])[c].sum())
            stock_keys.append(f[["formation_date","leg","side","permno","matched"]].drop_duplicates())
            asof = f.loc[linked, ["formation_date","holding_date","leg","side"]].copy()
            asof[NAMES] = z.loc[linked,NAMES].to_numpy() * f.loc[linked,"stock_signed_weight"].to_numpy()[:,None]
            exposures.append(asof.groupby(["formation_date","holding_date","leg","side"])[NAMES].sum())
            bad = f.loc[~linked, ["formation_date","holding_date","leg","permno","stock_signed_weight","timing_status"]]
            rejected_rows.append(bad)
    daily = pd.concat(daily_rows).groupby(level=[0,1,2,3]).sum().reset_index()
    daily["ledger_scope"] = "REPLAYED_COMPONENT_STOCK_ONLY_UNNORMALIZED_CARRY"
    daily["capital_nav_status"] = "UNAVAILABLE"
    daily.to_parquet(out / "05_daily_portfolio_ledger.parquet", index=False)
    gross = daily.groupby(["book_formation_date","leg"]).raw_stock_pnl.sum().rename("captured_stock_gross").reset_index()
    gross["formation_date"] = gross.book_formation_date
    active_core = gross.leg.eq("core")
    dates = gross.loc[active_core, "formation_date"]
    gross["modeled_hedge_gross"] = 0.
    gross.loc[active_core,"modeled_hedge_gross"] = (
        -dates.map(scaling.leverage) * dates.map(scaling.beta) * dates.map(scaling.market) * dates.map(weights.core)
    )
    anchor = pd.read_csv(out / "06_monthly_reconciliation.csv", parse_dates=["formation_date"])
    expected = anchor[(anchor.source == "P04") & (anchor.metric == "weighted_gross")]
    gross = gross.merge(expected[["formation_date","affected_leg","expected","reconstructed"]],
                        left_on=["formation_date","leg"], right_on=["formation_date","affected_leg"],
                        how="inner", validate="one_to_one")
    gross["capture_gross"] = gross.captured_stock_gross + gross.modeled_hedge_gross
    gross["vs_replay_gross"] = gross.capture_gross - gross.reconstructed
    gross["vs_frozen_P04"] = gross.capture_gross - gross.expected
    gross.to_csv(out / "daily_capture_monthly_gross_validation.csv", index=False)
    coverage = pd.concat(monthly_rows).groupby(level=[0,1,2]).sum()
    coverage["holding_record_coverage"] = coverage.matched / coverage.position_rows
    coverage["absolute_coverage"] = coverage.matched_abs / coverage.abs_weight
    coverage["net_ratio_if_stable"] = (coverage.matched_signed / coverage.stock_signed_weight.where(
        coverage.stock_signed_weight.abs().gt(coverage.abs_weight*1e-12)))
    unique_stock_keys = pd.concat(stock_keys, ignore_index=True).drop_duplicates()
    securities = unique_stock_keys.groupby(
        ["formation_date","leg","side"]).matched.agg(["size","sum"]).rename(
            columns={"size":"unique_permnos","sum":"matched_unique_permnos"})
    coverage = coverage.join(securities)
    coverage["security_count_coverage"] = coverage.matched_unique_permnos / coverage.unique_permnos
    coverage.to_csv(out / "mapping_coverage.csv")
    pd.concat(exposures).groupby(level=[0,1,2,3]).sum().reset_index().to_parquet(
        out / "mapped_only_characteristic_exposure.parquet", index=False)
    pd.concat(rejected_rows,ignore_index=True).to_parquet(out / "unmatched_holding_dates.parquet", index=False)
    clock = pd.read_csv(ROOT / "results/ipca_portfolio_evaluation/return_clock_20261208/clock_boundary_evidence.csv")
    windows = pd.DataFrame(dict(month=clock.realized_month.str[:7], start_date=pd.to_datetime(clock.execution_date),
                                end_date=pd.to_datetime(clock.realization_date), rf=clock.matched_rf_return,
                                factor_version="L18 A-K5 Restricted",
                                source_version="Phase 6.1 historical candidate CRSP + certified FF",
                                window_validity=False, reason=np.where(clock.model_available,
                                "NO_AUTHORIZED_SESSION_TIMING_FOR_PB_CAPITAL_ACCRUAL", "NO_FROZEN_FACTOR")))
    per_month = anchor.groupby("formation_date")["pass"].all()
    windows["natural_month_replayed_anchors_pass"] = pd.to_datetime(clock.formation_date).map(per_month)
    for field in ("start_nav","end_nav","gross_return","transaction_cost","financing_cost","hedge_pnl",
                  "carry_pnl","net_return","excess_return"):
        windows[field] = np.nan
    windows.to_parquet(out / "07_common_window_returns.parquet", index=False)
    save(out / "derived_status.json", {"mapped_rows": int(coverage.matched.sum()),
         "eligible_candidate_rows": int(coverage.position_rows.sum()), "matched_abs_weight": float(coverage.matched_abs.sum()),
         "candidate_abs_weight": float(coverage.abs_weight.sum()), "daily_component_rows": len(daily),
         "unique_permnos": int(unique_stock_keys.permno.nunique()),
         "ever_mapped_permnos": int(unique_stock_keys.loc[unique_stock_keys.matched,"permno"].nunique()),
         "gross_capture_checks": len(gross),
         "gross_capture_max_abs_error": float(gross.vs_replay_gross.abs().max()),
         "accepted_common_windows": 0, "monthly_replay_failed": obs["failed"]})
    verify(load(out / "protected_inputs.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out.resolve())
