# -*- coding: utf-8 -*-
"""Independent replay of saved monthly IPCA validation/replacement outputs.

Reads only saved CSV outputs and frozen reference monthly files; it does not load CRSP.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
ADOPT = ROOT / "results" / "ibes6_baseline_20261209" / "adoption_monthly_ibes6.csv"
H8 = ROOT / "results" / "new_data_alpha_20261208" / "h8_replacement_monthly.csv"
SEED, REPS, BLOCK = 20261209, 2000, 12


def sharpe(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("invalid Sharpe series")
    s = np.std(x, ddof=1)
    return float(np.sqrt(12) * np.mean(x) / s) if s > 0 else float("nan")


def cagr(x):
    x = np.asarray(x, dtype=float)
    if not len(x) or not np.isfinite(x).all() or np.any(1 + x <= 0):
        raise ValueError("invalid CAGR series")
    return float(np.prod(1 + x) ** (12 / len(x)) - 1)


def mdd(x):
    x = np.asarray(x, dtype=float)
    nav = np.r_[1.0, np.cumprod(1 + x)]
    peak = np.maximum.accumulate(nav)
    return float(np.min(nav[1:] / peak[:-1] - 1))


def calc_summary(g, label):
    r = g.total_net.to_numpy(float)
    rf = g.rf.to_numpy(float)
    ex = r - rf
    return {
        "variant": label, "n_months": len(r),
        "sharpe_rf_excess": sharpe(ex), "net_cagr": cagr(r),
        "rf_cagr": cagr(rf), "cagr_minus_rf_pp": cagr(r) - cagr(rf),
        "excess_arith_ann": 12 * float(ex.mean()),
        "net_vol_ann": float(np.std(r, ddof=1) * np.sqrt(12)), "mdd": mdd(r),
        "avg_turnover": float(g.turnover.mean()),
        "avg_trade_cost": float(g.trade_cost.mean()),
        "sum_borrow_fee": float(g.borrow_fee.sum()),
        "avg_borrow_fee": float(g.borrow_fee.mean()),
        "margin_violations": int(g.margin_violation.sum()),
        "max_ledger_identity_resid": float(g.resid_identity.abs().max()),
        "max_ledger_equity_resid": float(g.resid_equity.abs().max()),
    }


def paired_bootstrap(ea, eb, ra, rb):
    ea, eb, ra, rb = [np.asarray(x, float) for x in (ea, eb, ra, rb)]
    if not (ea.shape == eb.shape == ra.shape == rb.shape) or len(ea) != 130:
        raise AssertionError("paired series are not identical 130-month vectors")
    rng = np.random.default_rng(SEED)
    nblocks = int(np.ceil(len(ea) / BLOCK))
    offsets = np.arange(BLOCK)[None, :]
    ds, dc = np.empty(REPS), np.empty(REPS)
    for j in range(REPS):
        starts = rng.integers(0, len(ea), size=nblocks)
        ix = ((starts[:, None] + offsets) % len(ea)).ravel()[:len(ea)]
        ds[j] = sharpe(ea[ix]) - sharpe(eb[ix])
        cagr_a, cagr_b = np.r_[ra[ix]], np.r_[rb[ix]]
        valid_a = np.isfinite(cagr_a).all() and np.all(1.0 + cagr_a > 0)
        valid_b = np.isfinite(cagr_b).all() and np.all(1.0 + cagr_b > 0)
        if valid_a and valid_b:
            dc[j] = cagr(cagr_a) - cagr(cagr_b)
        else:
            dc[j] = np.nan
    ds, dc = ds[np.isfinite(ds)], dc[np.isfinite(dc)]
    if not len(ds) or not len(dc):
        raise AssertionError("paired bootstrap has no valid draws")
    return {"d_sharpe": sharpe(ea) - sharpe(eb),
            "d_sharpe_ci_lo": float(np.percentile(ds, 2.5)),
            "d_sharpe_ci_hi": float(np.percentile(ds, 97.5)),
            "d_cagr": cagr(ra) - cagr(rb),
            "d_cagr_ci_lo": float(np.percentile(dc, 2.5)),
            "d_cagr_ci_hi": float(np.percentile(dc, 97.5)),
            "valid_sharpe_draws": int(len(ds)), "valid_cagr_draws": int(len(dc))}


def exact_int(value, label):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise AssertionError(f"{label} is not an integer: {value!r}") from exc
    if not np.isfinite(number) or not number.is_integer():
        raise AssertionError(f"{label} is not an exact finite integer: {value!r}")
    return int(number)


def close(a, b, tol, label):
    if not np.isfinite([a, b]).all() or abs(float(a) - float(b)) > tol:
        raise AssertionError(f"{label}: {a} vs {b}; tolerance {tol}")


def main():
    monthly = pd.read_csv(HERE / "five_leg_monthly.csv", parse_dates=["formation_date", "realized_month"])
    summary = pd.read_csv(HERE / "five_leg_summary.csv").set_index("variant")
    validation_monthly = pd.read_csv(HERE / "validation_monthly.csv",
                                     parse_dates=["formation_date", "realized_month"])
    validation_grid = pd.read_csv(HERE / "validation_grid.csv")
    selected_targets = pd.read_csv(HERE / "selected_targets.csv", parse_dates=["formation_date"])
    boot_table = pd.read_csv(HERE / "paired_bootstrap.csv")
    if len(boot_table) != 1:
        raise AssertionError(f"paired bootstrap should have one row, got {len(boot_table)}")
    boot = boot_table.iloc[0]
    if (boot["comparison"] != "selected_IPCA_vs_current_IBES6_baseline"
            or int(boot["n_months"]) != 130 or int(boot["bootstrap_reps"]) != REPS
            or int(boot["block_months"]) != BLOCK or int(boot["seed"]) != SEED):
        raise AssertionError("paired bootstrap metadata differs from the preregistration")
    manifest = json.loads((HERE / "run_manifest.json").read_text(encoding="utf-8"))
    if exact_int(manifest["selection"]["all_12_grid_rows"], "manifest grid row count") != 12:
        raise AssertionError("saved manifest does not identify all 12 validation trials")
    providers = ("ols_fm", "four_equal", "core", "ibes6", "wq40Q", "neissQ")
    expected_pairs = {(k, provider) for k in (5, 6) for provider in providers}
    if len(validation_grid) != 12 or validation_grid.duplicated(["K", "mu_provider"]).any():
        raise AssertionError("validation grid does not contain 12 unique K/provider rows")
    got_pairs = {(exact_int(r.K, "validation K"), r.mu_provider)
                 for r in validation_grid.itertuples(index=False)}
    if got_pairs != expected_pairs:
        raise AssertionError("validation grid K/provider combinations differ from preregistration")
    val_real_periods = pd.period_range("2010-02", "2015-01", freq="M")
    val_form_periods = pd.period_range("2010-01", "2014-12", freq="M")
    availability_rows = manifest.get("ibes_signal_availability", [])
    if len(availability_rows) != 190:
        raise AssertionError(f"expected 190 IBES availability rows, got {len(availability_rows)}")
    availability = pd.DataFrame(availability_rows)
    availability["formation_date"] = pd.to_datetime(availability["formation_date"])
    availability["period"] = pd.PeriodIndex(availability.formation_date, freq="M")
    if (availability.duplicated("period").any()
            or not pd.PeriodIndex(availability.period).equals(pd.period_range("2010-01", "2025-10", freq="M"))):
        raise AssertionError("IBES availability manifest has missing, duplicate, or out-of-window months")
    source_n = pd.to_numeric(availability.universe_source_n, errors="raise")
    if not np.isfinite(source_n.to_numpy(float)).all() or (source_n < 0).any() or not np.equal(source_n, np.floor(source_n)).all():
        raise AssertionError("IBES source counts are invalid")
    source_missing = source_n.eq(0).to_numpy()
    score_available = availability.score_available.astype(bool).to_numpy()
    cash_exception = availability.cash_exception.astype(bool).to_numpy()
    if np.any(source_missing & score_available) or np.any(~source_missing & ~score_available):
        raise AssertionError("IBES raw-source and standardized-score availability disagree")
    if not np.array_equal(source_missing, cash_exception):
        raise AssertionError("IBES cash exception is not limited to a truly empty raw source row")

    validation_replay = []
    for (k, provider), g in validation_monthly.groupby(["K", "mu_provider"], sort=False):
        k = exact_int(k, "validation monthly K")
        g = g.sort_values("realized_month").reset_index(drop=True)
        formed = pd.PeriodIndex(g.formation_date, freq="M")
        realized = pd.PeriodIndex(g.realized_month, freq="M")
        if len(g) != 60 or not formed.equals(val_form_periods) or not realized.equals(val_real_periods):
            raise AssertionError(f"validation {k}/{provider}: wrong 60-month formation or realization window")
        validation_numeric = ["total_net", "rf", "turnover", "trade_cost", "borrow_fee",
                              "long_notional", "short_notional", "resid_identity", "resid_cash",
                              "resid_equity", "resid_margin_req"]
        if not np.isfinite(g[validation_numeric].to_numpy(float)).all():
            raise AssertionError(f"validation {k}/{provider}: non-finite monthly ledger")
        if (g.margin_violation.isna().any()
                or not g.margin_violation.isin([False, True, 0, 1]).all()
                or int(g.margin_violation.astype(bool).sum()) != 0):
            raise AssertionError(f"validation {k}/{provider}: invalid margin flag or PB margin violation")
        validation_residuals = {
            "max_resid_identity": float(g.resid_identity.abs().max()),
            "max_resid_cash": float(g.resid_cash.abs().max()),
            "max_resid_equity": float(g.resid_equity.abs().max()),
        }
        if any(not np.isfinite(v) or v >= 1e-10 for v in validation_residuals.values()):
            raise AssertionError(f"validation {k}/{provider}: P03 residual failed: {validation_residuals}")
        min_margin_resid = float(g.resid_margin_req.min())
        if min_margin_resid < -1e-10:
            raise AssertionError(f"validation {k}/{provider}: negative margin requirement residual {min_margin_resid}")
        manifest_slice = availability.set_index("period").loc[formed]
        if (not np.array_equal(g.ibes_source_n.to_numpy(int), manifest_slice.universe_source_n.to_numpy(int))
                or not np.array_equal(g.ibes_score_available.astype(bool).to_numpy(), manifest_slice.score_available.to_numpy(bool))
                or not np.array_equal(g.ibes_cash_exception.astype(bool).to_numpy(), manifest_slice.cash_exception.to_numpy(bool))):
            raise AssertionError(f"validation {k}/{provider}: IBES availability metadata differs")
        if provider == "ibes6":
            cash = g.ibes_cash_exception.to_numpy(bool)
            if cash.any():
                close(float(np.max(np.abs(g.loc[cash, ["long_notional", "short_notional"]].to_numpy(float)))),
                      0.0, 1e-12, "IBES cash-month exposure")
                close(float(np.max(np.abs((g.loc[cash, "total_net"] - g.loc[cash, "rf"]).to_numpy(float)))),
                      0.0, 1e-12, "IBES cash-month excess return")
        grid_row = validation_grid.loc[(validation_grid.K == k) & validation_grid.mu_provider.eq(provider)]
        if len(grid_row) != 1:
            raise AssertionError(f"missing validation summary row for {k}/{provider}")
        recalculated = sharpe(g.total_net.to_numpy(float) - g.rf.to_numpy(float))
        close(recalculated, grid_row.iloc[0].validation_excess_sharpe, 1e-12,
              f"validation Sharpe {k}/{provider}")
        close(60, grid_row.iloc[0].n_months, 0, f"validation month count {k}/{provider}")
        close(validation_residuals["max_resid_identity"], grid_row.iloc[0].max_resid_identity,
              1e-12, f"validation P03 identity residual {k}/{provider}")
        close(int(g.margin_violation.astype(bool).sum()), grid_row.iloc[0].margin_violations,
              0, f"validation margin violations {k}/{provider}")
        validation_replay.append({"K": k, "mu_provider": provider,
                                  "validation_excess_sharpe": recalculated,
                                  **validation_residuals,
                                  "min_resid_margin_req": min_margin_resid,
                                  "margin_violations": int(g.margin_violation.astype(bool).sum())})
    if len(validation_replay) != 12:
        raise AssertionError(f"validation monthly file contains {len(validation_replay)} grids, expected 12")
    validation_grid["expected_tie_priority"] = validation_grid.mu_provider.map(
        {name: i for i, name in enumerate(providers)})
    if validation_grid.expected_tie_priority.isna().any():
        raise AssertionError("validation grid has an unknown provider tie priority")
    observed_priority = np.array([exact_int(v, "validation tie priority")
                                  for v in validation_grid.tie_priority], dtype=int)
    if not np.array_equal(observed_priority,
                          validation_grid.expected_tie_priority.to_numpy(int)):
        raise AssertionError("validation provider tie priorities differ from preregistration")
    replay_grid = pd.DataFrame(validation_replay)
    replay_grid["tie_priority"] = replay_grid.mu_provider.map(
        {name: i for i, name in enumerate(providers)})
    best = float(replay_grid.validation_excess_sharpe.max())
    tied = replay_grid.loc[replay_grid.validation_excess_sharpe.ge(best - 1e-12)]
    winner = tied.sort_values(["K", "tie_priority"], kind="stable").iloc[0]
    selection = manifest["selection"]
    grid_winner = validation_grid.loc[
        (validation_grid.K == winner.K) & validation_grid.mu_provider.eq(winner.mu_provider)]
    if len(grid_winner) != 1:
        raise AssertionError("independent validation winner is missing from stored grid")
    if (exact_int(selection["selected_K"], "selected K") != exact_int(winner.K, "winner K")
            or selection["selected_mu_provider"] != winner.mu_provider):
        raise AssertionError("selected model does not match independently replayed validation winner")
    close(best, selection["selected_validation_excess_sharpe"], 1e-10,
          "selected validation Sharpe in manifest")

    expected_periods = pd.period_range("2015-02", "2025-11", freq="M")
    frames = {}
    independently = []
    for label in ("ibes6_current_ipca_baseline", "selected_ipca_replacement"):
        g = monthly.loc[monthly.variant.eq(label)].sort_values("realized_month").reset_index(drop=True)
        periods = pd.PeriodIndex(g.realized_month, freq="M")
        formations = pd.PeriodIndex(g.formation_date, freq="M")
        if len(g) != 130 or not periods.equals(expected_periods):
            raise AssertionError(f"{label}: incorrect 130-month realized window")
        if not formations.equals(expected_periods - 1):
            raise AssertionError(f"{label}: formation months are not the prior month")
        if not formations.equals(periods - 1):
            raise AssertionError(f"{label}: formation/realization mapping is not +1 month")
        numeric = ["total_net", "rf", "turnover", "trade_cost", "borrow_fee",
                   "long_notional", "short_notional", "resid_identity", "resid_cash",
                   "resid_equity", "resid_margin_req"]
        if not np.isfinite(g[numeric].to_numpy(float)).all():
            raise AssertionError(f"{label}: non-finite monthly ledger values")
        if g.margin_violation.isna().any() or not g.margin_violation.isin([False, True, 0, 1]).all():
            raise AssertionError(f"{label}: invalid margin-violation values")
        if int(g.margin_violation.astype(bool).sum()) != 0:
            raise AssertionError(f"{label}: margin violation")
        if (float(g.resid_identity.abs().max()) >= 1e-10
                or float(g.resid_cash.abs().max()) >= 1e-10
                or float(g.resid_equity.abs().max()) >= 1e-10):
            raise AssertionError(f"{label}: P03 ledger identity/cash/equity reconciliation failed")
        if float(g.resid_margin_req.min()) < -1e-10:
            raise AssertionError(f"{label}: margin collateral residual is negative")
        row = calc_summary(g, label)
        stored = summary.loc[label]
        for key, value in row.items():
            if key == "variant":
                continue
            close(value, stored[key], 1e-10, f"saved summary {label}.{key}")
        frames[label] = g
        independently.append(row)

    base = frames["ibes6_current_ipca_baseline"]
    ref = pd.read_csv(ADOPT, parse_dates=["formation_date", "realized_month"])
    ref = ref.loc[ref.variant.eq("replace_small_ibes6")].sort_values("realized_month").reset_index(drop=True)
    if len(ref) != 130:
        raise AssertionError("IBES6 adoption reference is not 130 months")
    ref_fields = ["net", "rf", "borrow_fee", "long_notional", "short_notional"]
    if not np.isfinite(ref[ref_fields].to_numpy(float)).all():
        raise AssertionError("IBES6 adoption reference contains missing/non-finite values")
    for date_col in ("formation_date", "realized_month"):
        if not np.array_equal(base[date_col].to_numpy("datetime64[ns]"),
                              ref[date_col].to_numpy("datetime64[ns]")):
            raise AssertionError(f"saved baseline {date_col} does not match adoption reference")
    for col_a, col_b, tol in (("total_net", "net", 1e-10), ("rf", "rf", 1e-12),
                              ("borrow_fee", "borrow_fee", 1e-10),
                              ("long_notional", "long_notional", 1e-10),
                              ("short_notional", "short_notional", 1e-10)):
        diff = float(np.max(np.abs(base[col_a].to_numpy(float) - ref[col_b].to_numpy(float))))
        if not np.isfinite(diff) or diff > tol:
            raise AssertionError(f"saved baseline {col_a} differs from reference by {diff}")

    challenger = frames["selected_ipca_replacement"]
    same_rf = np.array_equal(base.rf.to_numpy(float), challenger.rf.to_numpy(float))
    if (not same_rf
            or not np.array_equal(base.formation_date.to_numpy("datetime64[ns]"),
                                  challenger.formation_date.to_numpy("datetime64[ns]"))
            or not np.array_equal(base.realized_month.to_numpy("datetime64[ns]"),
                                  challenger.realized_month.to_numpy("datetime64[ns]"))):
        raise AssertionError("paired challenger and baseline formation/realization dates or rf differ")
    boot_replay = paired_bootstrap(challenger.total_net.to_numpy(float) - challenger.rf.to_numpy(float),
                                   base.total_net.to_numpy(float) - base.rf.to_numpy(float),
                                   challenger.total_net.to_numpy(float), base.total_net.to_numpy(float))
    for key, value in boot_replay.items():
        close(value, boot[key], 1e-10, f"bootstrap replay {key}")
    for key, expected in (("n_months", 130), ("bootstrap_reps", REPS),
                          ("block_months", BLOCK), ("seed", SEED),
                          ("valid_sharpe_draws", boot_replay["valid_sharpe_draws"]),
                          ("valid_cagr_draws", boot_replay["valid_cagr_draws"])):
        if exact_int(boot[key], f"bootstrap {key}") != expected:
            raise AssertionError(f"bootstrap {key} differs from replay/preregistration")

    targets = selected_targets.assign(
        period=pd.PeriodIndex(selected_targets.formation_date, freq="M")
    ).groupby("period").target_weight.apply(
        lambda x: float(np.abs(x.to_numpy(float)).sum()))
    selected_provider = selection["selected_mu_provider"]
    formal_forms = pd.period_range("2015-01", "2025-10", freq="M")
    formal_availability = availability.set_index("period").loc[formal_forms]
    target_exception = (formal_availability.cash_exception.to_numpy(bool)
                        if selected_provider == "ibes6" else np.zeros(len(formal_forms), dtype=bool))
    expected_gross = np.where(target_exception, 0.0, 1.0)
    target_gross = targets.reindex(formal_forms, fill_value=0.0).to_numpy(float)
    if not np.isfinite(target_gross).all() or not np.allclose(target_gross, expected_gross, rtol=0, atol=1e-8):
        raise AssertionError("selected formal targets do not have gross 1 except verified IBES cash months")
    challenger = monthly.loc[monthly.variant.eq("selected_ipca_replacement")].sort_values("realized_month")
    if (not np.array_equal(challenger.ibes_source_n.to_numpy(int), formal_availability.universe_source_n.to_numpy(int))
            or not np.array_equal(challenger.ibes_score_available.astype(bool).to_numpy(), formal_availability.score_available.to_numpy(bool))
            or not np.array_equal(challenger.ibes_cash_exception.astype(bool).to_numpy(), formal_availability.cash_exception.to_numpy(bool))):
        raise AssertionError("formal monthly IBES availability differs from frozen manifest")

    h8 = pd.read_csv(H8, parse_dates=["formation_date", "realized_month"])
    h8 = h8.loc[h8.variant.eq("replace_small_ibes6")].sort_values("realized_month").reset_index(drop=True)
    if len(h8) != 130:
        raise AssertionError("H8 reference is not 130 months")
    h8_fields = ["net", "rf", "borrow_fee", "long_notional", "short_notional"]
    if not np.isfinite(h8[h8_fields].to_numpy(float)).all():
        raise AssertionError("H8 reference contains missing/non-finite values")
    for date_col in ("formation_date", "realized_month"):
        if not np.array_equal(base[date_col].to_numpy("datetime64[ns]"),
                              h8[date_col].to_numpy("datetime64[ns]")):
            raise AssertionError(f"saved baseline {date_col} differs from H8 reference")
    h8_diffs = {"net": float(np.max(np.abs(base.total_net.to_numpy(float) - h8.net.to_numpy(float)))),
                "rf": float(np.max(np.abs(base.rf.to_numpy(float) - h8.rf.to_numpy(float)))),
                "borrow_fee": float(np.max(np.abs(base.borrow_fee.to_numpy(float) - h8.borrow_fee.to_numpy(float)))),
                "long_notional": float(np.max(np.abs(base.long_notional.to_numpy(float) - h8.long_notional.to_numpy(float)))),
                "short_notional": float(np.max(np.abs(base.short_notional.to_numpy(float) - h8.short_notional.to_numpy(float))))}
    if any(not np.isfinite(v) or v > (1e-12 if key == "rf" else 1e-10)
           for key, v in h8_diffs.items()):
        raise AssertionError(f"saved baseline differs from H8 monthly output: {h8_diffs}")
    audit_path = HERE / "saved_output_audit.json"
    if audit_path.exists():
        raise FileExistsError(f"Refusing to overwrite {audit_path}")

    result = {"status": "PASS", "n_months_each": 130,
              "validation_grid_replay": validation_replay,
              "validation_selected": {"K": exact_int(winner.K, "winner K"),
                                      "mu_provider": winner.mu_provider,
                                      "validation_excess_sharpe": best},
              "baseline_max_abs_diff_adoption_net": float(np.max(np.abs(base.total_net.to_numpy(float) - ref.net.to_numpy(float)))),
              "baseline_diffs_h8": h8_diffs,
              "bootstrap_replay": boot_replay,
              "summary_replay": independently}
    (HERE / "saved_output_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
