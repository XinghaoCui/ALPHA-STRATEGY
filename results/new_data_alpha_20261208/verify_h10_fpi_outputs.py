"""Independent read-only verification of H10 aggregate outputs.

This verifier intentionally imports no strategy or ledger code. It reconstructs
portfolio metrics and paired bootstrap results solely from saved monthly rows.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
FIVE = ROOT / "results" / "fiveleg_improvement_20261201"
VARIANTS = ["base5", "remove_small_cash", "replace_small_ibes6",
            "ann_fpi1", "ann_fpi2", "qtr_fpi6", "qtr_fpi7"]
CANDIDATES = VARIANTS[3:]
COMPARATORS = VARIANTS[:3]
BOOT_REPS, BLOCK, SEED = 2_000, 12, 20261202


def sharpe(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1)
    return float(np.sqrt(12.0) * x.mean() / sd) if sd > 0 else np.nan


def cagr(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.prod(1.0 + x) ** (12.0 / len(x)) - 1.0)


def drawdown(x: np.ndarray) -> float:
    nav = np.r_[1.0, np.cumprod(1.0 + np.asarray(x, dtype=float))]
    return float(np.min(nav / np.maximum.accumulate(nav) - 1.0))


def nw_t(x: np.ndarray, lags: int = 6) -> float:
    y = np.asarray(x, dtype=float)
    y = y[np.isfinite(y)]
    n = len(y)
    if n <= lags + 1:
        return np.nan
    u = y - y.mean()
    var = float(u @ u / n)
    for k in range(1, min(lags, n - 1) + 1):
        var += 2.0 * (1.0 - k / (lags + 1.0)) * float(u[k:] @ u[:-k] / n)
    return float(y.mean() / np.sqrt(var / n)) if var > 0 else np.nan


def circular_indices(n: int, rng: np.random.Generator) -> np.ndarray:
    starts = rng.integers(0, n, size=int(np.ceil(n / BLOCK)))
    return ((starts[:, None] + np.arange(BLOCK)[None, :]) % n).ravel()[:n]


def bootstrap_interval(a: np.ndarray, b: np.ndarray, kind: str) -> tuple[float, float, float]:
    point = (sharpe(a) - sharpe(b)) if kind == "sharpe" else (cagr(a) - cagr(b))
    rng = np.random.default_rng(SEED)
    draws = np.empty(BOOT_REPS, dtype=float)
    for r in range(BOOT_REPS):
        ix = circular_indices(len(a), rng)
        draws[r] = ((sharpe(a[ix]) - sharpe(b[ix])) if kind == "sharpe"
                    else (cagr(a[ix]) - cagr(b[ix])))
    lo, hi = np.percentile(draws[np.isfinite(draws)], [2.5, 97.5])
    return float(point), float(lo), float(hi)


def bootstrap_p(a: np.ndarray, b: np.ndarray) -> float:
    rng = np.random.default_rng(SEED)
    draws = np.empty(BOOT_REPS, dtype=float)
    for r in range(BOOT_REPS):
        ix = circular_indices(len(a), rng)
        draws[r] = sharpe(a[ix]) - sharpe(b[ix])
    return float(min(1.0, 2.0 * min(np.mean(draws <= 0.0), np.mean(draws >= 0.0))))


def holm(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    ranked = values[order]
    adjusted_ranked = np.maximum.accumulate((len(values) - np.arange(len(values))) * ranked)
    adjusted = np.empty(len(values), dtype=float)
    adjusted[order] = np.clip(adjusted_ranked, 0.0, 1.0)
    return adjusted


def main() -> None:
    monthly = pd.read_csv(OUT / "h10_fpi_monthly.csv",
                          parse_dates=["formation_date", "realized_month"])
    if monthly.duplicated(["variant", "formation_date"]).any():
        raise AssertionError("duplicate H10 variant/formation month")
    if set(monthly.variant.unique()) != set(VARIANTS):
        raise AssertionError("unexpected H10 variant set")
    month_counts = monthly.groupby("variant").size()
    if not month_counts.eq(130).all():
        raise AssertionError(f"incomplete H10 monthly paths: {month_counts.to_dict()}")
    keyed = {name: g.set_index("formation_date").sort_index()
             for name, g in monthly.groupby("variant", sort=False)}
    reference = keyed["base5"]
    for name, x in keyed.items():
        if not x.index.equals(reference.index):
            raise AssertionError(f"formation dates differ: {name}")
        for col in ("realized_month", "rf", "mkt"):
            if not np.array_equal(x[col].to_numpy(), reference[col].to_numpy()):
                raise AssertionError(f"{col} differs across paths: {name}")
    if not np.isfinite(monthly[["net", "rf", "mkt", "ls_net"]].to_numpy()).all():
        raise AssertionError("non-finite monthly return or benchmark field")

    summary_rows = []
    for label, mask in (("all", np.ones(len(reference), dtype=bool)),
                        ("early", reference.index < pd.Timestamp("2020-01-01")),
                        ("late", reference.index >= pd.Timestamp("2020-01-01"))):
        base = reference.loc[mask]
        for name, x0 in keyed.items():
            x = x0.loc[mask]
            r, rf, m = (x[c].to_numpy(dtype=float) for c in ("net", "rf", "mkt"))
            delta = x.net.to_numpy(dtype=float) - base.net.to_numpy(dtype=float)
            beta = float(np.cov(r - rf, m - rf, ddof=1)[0, 1] / np.var(m - rf, ddof=1))
            summary_rows.append({
                "period": label, "variant": name, "months": len(x),
                "net_cagr": cagr(r), "rf_cagr": cagr(rf), "market_cagr": cagr(m),
                "sharpe_rf": sharpe(r - rf), "excess_ann": 12.0 * float((r - rf).mean()),
                "active_ann": 12.0 * float(delta.mean()), "active_NW6_t": nw_t(delta),
                "active_IR": float(np.sqrt(12.0) * delta.mean() / delta.std(ddof=1))
                              if delta.std(ddof=1) > 0 else np.nan,
                "market_beta_excess": beta, "same_beta_market_cagr_expost": np.nan,
                "cagr_gap_same_beta_expost": np.nan, "mdd": drawdown(r),
                "turnover": float(x.turnover.mean()), "trade_cost": float(x.trade_cost.mean()),
                "borrow_fee": float(x.borrow_fee.mean()), "trade_cost_proxy": np.nan,
                "candidate_ls_trade_months": int((x.n_long.gt(0) & x.n_short.gt(0)).sum()),
            })
    independent_summary = pd.DataFrame(summary_rows)
    saved_summary = pd.read_csv(OUT / "h10_fpi_summary.csv")
    expected_summary_keys = {(period, name) for period in ("all", "early", "late")
                             for name in VARIANTS}
    summary_keys = set(zip(saved_summary.period, saved_summary.variant))
    independent_summary_keys = set(zip(independent_summary.period, independent_summary.variant))
    if (len(saved_summary) != 21 or summary_keys != expected_summary_keys
            or independent_summary_keys != expected_summary_keys):
        raise AssertionError("summary period/variant keys are missing or unexpected")
    summary_cols = ["net_cagr", "rf_cagr", "market_cagr", "sharpe_rf", "excess_ann",
                    "active_ann", "active_NW6_t", "active_IR", "market_beta_excess",
                    "same_beta_market_cagr_expost", "cagr_gap_same_beta_expost", "mdd",
                    "turnover", "trade_cost", "borrow_fee", "trade_cost_proxy"]
    summary_check = independent_summary.merge(saved_summary, on=["period", "variant"],
                                                suffixes=("_ind", "_saved"), validate="one_to_one")
    summary_errors = []
    for col in summary_cols:
        a = summary_check[f"{col}_ind"].to_numpy(dtype=float)
        b = summary_check[f"{col}_saved"].to_numpy(dtype=float)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            raise AssertionError(f"summary null pattern differs: {col}")
        ok = np.isnan(a) | np.isclose(a, b, rtol=0.0, atol=2e-11)
        if not ok.all():
            raise AssertionError(f"summary reconstruction differs: {col}, max={np.nanmax(np.abs(a-b))}")
        summary_errors.append(float(np.nanmax(np.abs(a-b))) if np.isfinite(a-b).any() else 0.0)
    count_check = summary_check["months_ind"].to_numpy() == summary_check["months_saved"].to_numpy()
    if not count_check.all():
        raise AssertionError("summary month counts differ")
    if not np.array_equal(independent_summary.candidate_ls_trade_months.to_numpy(),
                          saved_summary.candidate_ls_trade_months.to_numpy()):
        raise AssertionError("active long-short month counts differ")

    comparisons = []
    for candidate in CANDIDATES:
        for comparator in COMPARATORS:
            arow, brow = keyed[candidate], keyed[comparator]
            ea = arow.net.to_numpy(dtype=float) - arow.rf.to_numpy(dtype=float)
            eb = brow.net.to_numpy(dtype=float) - brow.rf.to_numpy(dtype=float)
            ds = bootstrap_interval(ea, eb, "sharpe")
            dc = bootstrap_interval(arow.net.to_numpy(dtype=float),
                                    brow.net.to_numpy(dtype=float), "cagr")
            comparisons.append({"variant": candidate, "comparator": comparator, "n": len(ea),
                                "d_sharpe": ds[0], "d_sharpe_lo": ds[1], "d_sharpe_hi": ds[2],
                                "sig_sharpe": bool(ds[1] > 0 or ds[2] < 0),
                                "d_cagr": dc[0], "d_cagr_lo": dc[1], "d_cagr_hi": dc[2],
                                "p_sharpe_bootstrap_raw": bootstrap_p(ea, eb)})
    independent_boot = pd.DataFrame(comparisons)
    independent_boot["p_sharpe_bootstrap_holm"] = holm(
        independent_boot.p_sharpe_bootstrap_raw.to_numpy())
    independent_boot["holm_family_size"] = len(independent_boot)
    independent_boot["holm_reject_05"] = independent_boot.p_sharpe_bootstrap_holm.le(0.05)
    saved_boot = pd.read_csv(OUT / "h10_fpi_bootstrap.csv")
    expected_boot_keys = {(candidate, comparator) for candidate in CANDIDATES
                          for comparator in COMPARATORS}
    saved_boot_keys = set(zip(saved_boot.variant, saved_boot.comparator))
    independent_boot_keys = set(zip(independent_boot.variant, independent_boot.comparator))
    if (len(saved_boot) != 12 or len(independent_boot) != 12
            or saved_boot_keys != expected_boot_keys
            or independent_boot_keys != expected_boot_keys):
        raise AssertionError("paired-bootstrap candidate/comparator keys are missing or unexpected")
    boot_check = independent_boot.merge(saved_boot, on=["variant", "comparator"],
                                         suffixes=("_ind", "_saved"), validate="one_to_one")
    boot_cols = ["d_sharpe", "d_sharpe_lo", "d_sharpe_hi", "d_cagr", "d_cagr_lo",
                 "d_cagr_hi", "p_sharpe_bootstrap_raw", "p_sharpe_bootstrap_holm"]
    boot_errors = []
    for col in boot_cols:
        a = boot_check[f"{col}_ind"].to_numpy(dtype=float)
        b = boot_check[f"{col}_saved"].to_numpy(dtype=float)
        err = float(np.max(np.abs(a-b)))
        if not np.allclose(a, b, rtol=0.0, atol=2e-12):
            raise AssertionError(f"bootstrap reconstruction differs: {col}, max={err}")
        boot_errors.append(err)
    for col in ("sig_sharpe", "holm_reject_05", "n", "holm_family_size"):
        if not np.array_equal(boot_check[f"{col}_ind"].to_numpy(),
                              boot_check[f"{col}_saved"].to_numpy()):
            raise AssertionError(f"bootstrap classification differs: {col}")

    year_rows = []
    remove_cash = keyed["remove_small_cash"]
    for name, x in keyed.items():
        base = keyed["base5"]
        for year, sub in x.groupby(x.realized_month.dt.year):
            ix = sub.index
            year_rows.append({"variant": name, "realized_year": int(year), "months": len(sub),
                              "total_net_compound": float(np.prod(1.0 + sub.net) - 1.0),
                              "rf_compound": float(np.prod(1.0 + sub.rf) - 1.0),
                              "active_sum_vs_base5": float((sub.net - base.loc[ix, "net"]).sum()),
                              "active_sum_vs_remove_small_cash": float(
                                  (sub.net - remove_cash.loc[ix, "net"]).sum())})
    independent_yearly = pd.DataFrame(year_rows).sort_values(
        ["variant", "realized_year"]).reset_index(drop=True)
    saved_yearly = pd.read_csv(OUT / "h10_fpi_yearly.csv")
    year_cols = ["total_net_compound", "rf_compound", "active_sum_vs_base5",
                 "active_sum_vs_remove_small_cash"]
    year_keys = ["variant", "realized_year", "months"]
    independent_year_keys = set(map(tuple, independent_yearly[year_keys].to_numpy()))
    saved_year_keys = set(map(tuple, saved_yearly[year_keys].to_numpy()))
    if len(saved_yearly) != len(independent_yearly) or saved_year_keys != independent_year_keys:
        raise AssertionError("yearly variant/year/month keys are missing or unexpected")
    year_check = independent_yearly.merge(saved_yearly, on=year_keys,
                                          suffixes=("_ind", "_saved"), validate="one_to_one")
    year_errors = []
    for col in year_cols:
        a = year_check[f"{col}_ind"].to_numpy(dtype=float)
        b = year_check[f"{col}_saved"].to_numpy(dtype=float)
        err = float(np.max(np.abs(a-b)))
        if not np.allclose(a, b, rtol=0.0, atol=2e-12):
            raise AssertionError(f"yearly reconstruction differs: {col}, max={err}")
        year_errors.append(err)

    counts = pd.read_csv(OUT / "h10_fpi_counts.csv", parse_dates=["formation_date"])
    if counts.duplicated(["formation_date", "signal"]).any():
        raise AssertionError("duplicate formation/signal count row")
    count_sizes = counts.groupby("signal").size()
    if set(count_sizes.index) != set(CANDIDATES + ["replace_small_ibes6"]) or not count_sizes.eq(190).all():
        raise AssertionError(f"incomplete 2010-2025 coverage counts: {count_sizes.to_dict()}")
    h7 = pd.read_csv(OUT / "h7_target_counts.csv", parse_dates=["formation_date"])
    h7_ibes6 = h7.loc[h7.signal.eq("ibes6"),
                      ["formation_date", "n_long", "n_short"]].sort_values("formation_date")
    if len(h7_ibes6) != 190 or h7_ibes6.formation_date.duplicated().any():
        raise AssertionError("frozen H7/H8 IBES6 count calendar is incomplete")
    expected_dates = pd.DatetimeIndex(h7_ibes6.formation_date)
    for signal, group in counts.groupby("signal", sort=False):
        observed_dates = pd.DatetimeIndex(group.sort_values("formation_date").formation_date)
        if not observed_dates.equals(expected_dates):
            raise AssertionError(f"target-count calendar differs from frozen H7 calendar: {signal}")
    frozen_control = (counts.loc[counts.signal.eq("replace_small_ibes6")]
                      .sort_values("formation_date"))
    if (not frozen_control.formation_date.reset_index(drop=True).equals(
            h7_ibes6.formation_date.reset_index(drop=True))
            or not np.array_equal(frozen_control[["n_long", "n_short"]].to_numpy(),
                                  h7_ibes6[["n_long", "n_short"]].to_numpy())):
        raise AssertionError("replace_small_ibes6 counts differ from frozen H7 target counts")
    test_dates = expected_dates[(expected_dates >= "2015-01-01")
                                & (expected_dates <= "2025-10-31")]
    period_counts = counts.loc[counts.formation_date.between("2015-01-01", "2025-10-31")]
    if (len(test_dates) != 130 or not period_counts.groupby("signal").size().eq(130).all()
            or any(not pd.DatetimeIndex(g.sort_values("formation_date").formation_date).equals(test_dates)
                   for _, g in period_counts.groupby("signal", sort=False))):
        raise AssertionError("test-window target-count dates or rows are incomplete")

    recon = pd.read_csv(OUT / "h10_fpi_reconciliation.csv")
    if (len(recon) != len(VARIANTS) or recon.variant.duplicated().any()
            or set(recon.variant) != set(VARIANTS)):
        raise AssertionError("PB reconciliation variant rows are missing, duplicated, or unexpected")
    if not recon.n_months.eq(130).all() or recon.n_margin_violations.ne(0).any():
        raise AssertionError("PB ledger months or margin gate failed")
    residuals = recon[["max_resid_identity", "max_resid_cash", "max_resid_equity"]].to_numpy(dtype=float)
    if not np.isfinite(residuals).all() or np.abs(residuals).max() > 1e-10:
        raise AssertionError("PB capital identity residual is non-finite or exceeds tolerance")
    scan = pd.read_csv(OUT / "h10_fpi_scan_audit.csv").set_index("metric").value
    if int(scan["out_of_universe_securities"]) != 0 or int(scan["source_rows"]) <= 0:
        raise AssertionError("IBES bounded-scan audit failed")

    # Frozen-path checks are independently repeated from existing monthly files.
    h8 = pd.read_csv(OUT / "h8_replacement_monthly.csv",
                     parse_dates=["formation_date", "realized_month"])
    h8 = h8.loc[h8.variant.isin(COMPARATORS)]
    h10_fixed = monthly.loc[monthly.variant.isin(COMPARATORS)]
    fixed = h8.merge(h10_fixed, on=["formation_date", "realized_month", "variant"],
                     suffixes=("_h8", "_h10"), validate="one_to_one")
    if len(fixed) != 3 * 130:
        raise AssertionError("H8 fixed controls are not fully aligned")
    for col in ("net", "rf", "mkt"):
        if not np.allclose(fixed[f"{col}_h8"], fixed[f"{col}_h10"], rtol=0, atol=1e-10):
            raise AssertionError(f"H8 path failed independent reconciliation: {col}")
    c1 = pd.read_csv(FIVE / "c1_monthly.csv", parse_dates=["formation_date"])
    c1 = c1.loc[c1.subset.eq("base5") & c1.mix_mode.eq("measured")
                & c1.cap_tag.eq("PB")].set_index("formation_date")
    if not np.allclose(keyed["base5"].net.to_numpy(),
                       c1.reindex(reference.index).total_net.to_numpy(), rtol=0, atol=1e-10):
        raise AssertionError("base5 does not independently reconcile to frozen C1 PB")

    # Preregistered omission diagnostic; no CRSP or IBES raw data are loaded.
    keep = ~reference.realized_month.dt.year.isin([2021, 2024])
    omission = []
    for name, x0 in keyed.items():
        x = x0.loc[keep]
        r, rf = x.net.to_numpy(dtype=float), x.rf.to_numpy(dtype=float)
        omission.append({"variant": name, "months_retained": len(x),
                         "excluded_realized_years": "2021;2024",
                         "net_cagr_compressed_months": cagr(r),
                         "sharpe_rf": sharpe(r-rf),
                         "excess_ann": 12.0 * float((r-rf).mean()),
                         "active_ann_vs_base5": 12.0 * float(
                             (r-keyed["base5"].loc[x.index, "net"].to_numpy()).mean())})
    omission = pd.DataFrame(omission)
    omission.to_csv(OUT / "h10_fpi_exyear_diagnostic.csv", index=False)

    audit = pd.DataFrame([
        {"check": "monthly_variants_130_months", "passed": True,
         "detail": f"{len(VARIANTS)} variants; 130 aligned months each"},
        {"check": "summary_independent_recalculation", "passed": True,
         "detail": f"max_abs_error={max(summary_errors):.3g}; 21 period/variant rows"},
        {"check": "paired_bootstrap_and_holm_recalculation", "passed": True,
         "detail": f"max_abs_error={max(boot_errors):.3g}; {len(independent_boot)} comparisons"},
        {"check": "yearly_recalculation", "passed": True,
         "detail": f"max_abs_error={max(year_errors):.3g}; {len(independent_yearly)} rows"},
        {"check": "target_count_calendar", "passed": True,
         "detail": f"{len(counts)} rows; exact 190-month H7 calendar; frozen IBES6 counts match"},
        {"check": "PB_identity_and_margin", "passed": True,
         "detail": f"max_residual={np.abs(residuals).max():.3g}; finite; no margin violations"},
        {"check": "frozen_H8_C1_reconciliation", "passed": True,
         "detail": "H8 three fixed paths and C1 PB base5 match from saved monthly outputs"},
        {"check": "exclude_2021_2024_diagnostic", "passed": True,
         "detail": f"{int(keep.sum())} retained months per path; saved H10-only diagnostic"},
    ])
    audit.to_csv(OUT / "h10_fpi_independent_audit.csv", index=False)
    print(audit.to_string(index=False))
    print("\nIndependent 2021/2024 omission diagnostic:")
    print(omission[["variant", "months_retained", "net_cagr_compressed_months",
                    "sharpe_rf", "active_ann_vs_base5"]].to_string(index=False))


if __name__ == "__main__":
    main()
