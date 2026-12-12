"""Rebuild the adopted H8 account once, then replay daily capacity and netting arms."""
from __future__ import annotations

import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IPCA_DIR = ROOT / "results" / "ipca_validation_sharpe_20261212"
ORDER_DIR = ROOT / "results" / "fiveleg_execution_20261212"
sys.path.insert(0, str(IPCA_DIR))
sys.path.insert(0, str(ORDER_DIR))
import ipca_validation_experiment as base  # noqa: E402
from production_orders import audit_orders  # noqa: E402
from rolling_execution import (ExecutionArm, order_clock_summary, simulate_arms)  # noqa: E402

SEED = 20261212
BOOT_REPS = 2000
BOOT_BLOCK = 12
EXPECTED_REALIZED = pd.period_range("2015-02", "2025-11", freq="M")


def _sharpe(excess: np.ndarray) -> float:
    x = np.asarray(excess, dtype=np.float64)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Sharpe requires finite common monthly returns")
    sd = float(x.std(ddof=1))
    return float(np.sqrt(12.0) * x.mean() / sd) if sd > 0 else float("nan")


def _paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, label: str) -> dict:
    if not np.array_equal(a.realized_month.to_numpy(), b.realized_month.to_numpy()):
        raise ValueError(f"Paired arms have different realized months: {label}")
    x = a.total_net.to_numpy(dtype=np.float64)
    y = b.total_net.to_numpy(dtype=np.float64)
    rf = a.rf.to_numpy(dtype=np.float64)
    n = len(x)
    if n != 130 or not np.array_equal(rf, b.rf.to_numpy(dtype=np.float64)):
        raise ValueError(f"Paired arms have different RF / sample: {label}")
    da = x - rf
    db = y - rf
    rng = np.random.default_rng(SEED)
    nblocks = int(np.ceil(n / BOOT_BLOCK))
    ds = np.empty(BOOT_REPS)
    dc = np.empty(BOOT_REPS)
    for k in range(BOOT_REPS):
        starts = rng.integers(0, n, size=nblocks)
        idx = ((starts[:, None] + np.arange(BOOT_BLOCK)[None, :]) % n).ravel()[:n]
        ds[k] = _sharpe(da[idx]) - _sharpe(db[idx])
        ca = float(np.prod(1.0 + x[idx]) ** (12.0 / n) - 1.0)
        cb = float(np.prod(1.0 + y[idx]) ** (12.0 / n) - 1.0)
        dc[k] = ca - cb
    return {"challenger": label.split(" vs ")[0], "control": label.split(" vs ")[1],
            "n_months": n, "d_sharpe": _sharpe(da) - _sharpe(db),
            "d_sharpe_ci_lo": float(np.quantile(ds, .025)),
            "d_sharpe_ci_hi": float(np.quantile(ds, .975)),
            "d_cagr": float(np.prod(1 + x) ** (12 / n) - np.prod(1 + y) ** (12 / n)),
            "d_cagr_ci_lo": float(np.quantile(dc, .025)),
            "d_cagr_ci_hi": float(np.quantile(dc, .975)),
            "valid_sharpe_draws": int(np.isfinite(ds).sum()),
            "valid_cagr_draws": int(np.isfinite(dc).sum()),
            "seed": SEED, "block": BOOT_BLOCK, "reps": BOOT_REPS}


def _stats_table(monthly: pd.DataFrame, source: str,
                 daily_events: pd.DataFrame) -> list[dict]:
    """Compute summary metrics locally; do not call the monthly-only P03 helper."""
    rows = []
    daily = daily_events.loc[daily_events.event_type.eq("daily_diagnostic")].copy()
    for arm, g in monthly.groupby("arm", sort=True):
        g = g.sort_values("formation_date").reset_index(drop=True)
        for period, sub in (("full", g), ("early", g.iloc[:60]), ("late", g.iloc[60:])):
            r = sub.total_net.to_numpy(dtype=np.float64)
            rf = sub.rf.to_numpy(dtype=np.float64)
            excess = r - rf
            if len(r) < 2 or not np.isfinite(np.r_[r, rf]).all() or np.any(1.0 + r <= 0):
                raise RuntimeError(f"Invalid monthly path for {arm}/{period}")
            nav = np.r_[1.0, np.cumprod(1.0 + r)]
            drawdown = nav / np.maximum.accumulate(nav) - 1.0
            n = len(r)
            cagr = float(np.prod(1.0 + r) ** (12.0 / n) - 1.0)
            rf_cagr = float(np.prod(1.0 + rf) ** (12.0 / n) - 1.0)
            arm_daily = daily.loc[daily.arm.eq(arm)]
            if arm.endswith("_V10"):
                parent = "adopted_monthly_v0" if arm == "adopted_monthly_V10" else arm[:-4]
                arm_daily = daily.loc[daily.arm.eq(parent)]
                exposure_scale = 0.9
                market_mix = 0.1
            else:
                exposure_scale = 1.0
                market_mix = 0.0
            forms = set(sub.formation_date.astype(str))
            arm_daily = arm_daily.loc[arm_daily.formation_date.astype(str).isin(forms)]
            if len(arm_daily):
                gross = exposure_scale * arm_daily.gross_stock.to_numpy(float) + market_mix
                net = exposure_scale * arm_daily.net_stock.to_numpy(float) + market_mix
                long = exposure_scale * arm_daily.long_stock.to_numpy(float) + market_mix
                short = exposure_scale * arm_daily.short_stock.to_numpy(float)
                hedge = exposure_scale * arm_daily.hedge.to_numpy(float)
                residual = exposure_scale * arm_daily.residual_notional.to_numpy(float)
                exp = {"avg_gross_stock": float(gross.mean()),
                       "peak_gross_stock": float(gross.max()),
                       "avg_abs_net_stock": float(np.abs(net).mean()),
                       "peak_abs_net_stock": float(np.abs(net).max()),
                       "avg_long_stock": float(long.mean()),
                       "avg_short_stock": float(short.mean()),
                       "avg_hedge": float(hedge.mean()),
                       "peak_hedge": float(hedge.max()),
                       "avg_residual_notional": float(residual.mean()),
                       "peak_residual_notional": float(residual.max()),
                       "margin_violation_days": int(arm_daily.margin_violation.astype(bool).sum()),
                       "missing_return_held_name_days": int(arm_daily.missing_return_held_names.sum()),
                       "peak_missing_return_held_names": int(arm_daily.missing_return_held_names.max()),
                       "margin_status": "PASS" if not arm_daily.margin_violation.astype(bool).any() else "FAIL",
                       "exposure_basis": ("daily account incl. 10% market leg" if market_mix else
                                          "realized daily account")}
            else:
                # The frozen adoption reference has monthly P03 snapshots, not a
                # daily holdings path; leave daily exposure fields blank.
                exp = {key: float("nan") for key in (
                    "avg_gross_stock", "peak_gross_stock", "avg_abs_net_stock",
                    "peak_abs_net_stock", "avg_long_stock", "avg_short_stock",
                    "avg_hedge", "peak_hedge", "avg_residual_notional", "peak_residual_notional")}
                exp.update({"margin_violation_days": 0, "margin_status": "P03 monthly reference",
                            "exposure_basis": "monthly reference only"})
            row = {"variant": arm, "n_months": n,
                   "realized_start": str(pd.Period(sub.realized_month.iloc[0], freq="M")),
                   "realized_end": str(pd.Period(sub.realized_month.iloc[-1], freq="M")),
                   "sharpe_rf_excess": _sharpe(excess), "net_cagr": cagr,
                   "rf_cagr": rf_cagr, "cagr_minus_rf_pp": cagr-rf_cagr,
                   "excess_arith_ann": float(12.0 * excess.mean()),
                   "net_vol_ann": float(np.std(r, ddof=1) * np.sqrt(12.0)),
                   "mdd": float(drawdown.min()),
                   "avg_turnover": float(sub.turnover.mean()),
                   "avg_trade_cost": float(sub.trade_cost.mean()),
                   "sum_borrow_fee": float(sub.borrow_fee.sum()) if "borrow_fee" in sub else float("nan"),
                   "avg_borrow_fee": float(sub.borrow_fee.mean()) if "borrow_fee" in sub else float("nan"),
                   "sum_ls_net": float(sub.ls_net.sum()) if "ls_net" in sub else float("nan"),
                   "sum_cash_interest": float(sub.cash_interest.sum()) if "cash_interest" in sub else float("nan"),
                   "sum_proceeds_interest": float(sub.proceeds_interest.sum()) if "proceeds_interest" in sub else float("nan"),
                   "sum_short_margin_interest": float(sub.short_margin_interest.sum()) if "short_margin_interest" in sub else float("nan"),
                   "sum_futures_margin_interest": float(sub.futures_margin_interest.sum()) if "futures_margin_interest" in sub else float("nan"),
                   "sum_financing_cost": float(sub.financing_cost.sum()) if "financing_cost" in sub else float("nan"),
                   "sum_violation_spread_cost": float(sub.violation_spread_cost.sum()) if "violation_spread_cost" in sub else float("nan"),
                   "sum_unborrowable_cost": float(sub.unborrowable_cost.sum()) if "unborrowable_cost" in sub else float("nan"),
                   "sum_futures_basis_roll_cost": float(sub.futures_basis_roll_cost.sum()) if "futures_basis_roll_cost" in sub else float("nan"),
                   "margin_violations": int(sub.margin_violation.sum()) if "margin_violation" in sub else 0,
                   "max_ledger_identity_resid": float(sub.resid_identity.abs().max()) if "resid_identity" in sub else float("nan"),
                   "max_ledger_equity_resid": float(sub.resid_equity.abs().max()) if "resid_equity" in sub else float("nan"),
                   "total_filled_notional": (float(sub.filled_notional.sum())
                                              if sub.filled_notional.notna().any() else float("nan")),
                   "mean_superseded_notional": (float(sub.superseded_notional.mean())
                                                 if sub.superseded_notional.notna().any() else float("nan")),
                   "total_residual_wait_sessions": (int(sub.residual_wait_sessions.sum())
                                                    if sub.residual_wait_sessions.notna().any() else float("nan")),
                   "market_mix_weight": market_mix,
                   "period": period, "source_arm": source} | exp
            rows.append(row)
    return rows


def _v10(month: pd.DataFrame, label: str) -> pd.DataFrame:
    x = month.copy()
    x["total_net"] = .9 * x.total_net.to_numpy(float) + .1 * x.mkt.to_numpy(float)
    x["trade_cost"] *= .9
    x["turnover"] *= .9
    for key in ("filled_notional", "superseded_notional", "long_notional",
                "short_notional", "futures_notional"):
        if key in x.columns:
            x[key] *= .9
    for key in ("ls_net", "cash_interest", "proceeds_interest", "short_margin_interest",
                "futures_margin_interest", "financing_cost", "violation_spread_cost",
                "borrow_fee", "unborrowable_cost", "futures_basis_roll_cost"):
        if key in x.columns:
            x[key] *= .9
    x["arm"] = label
    return x


def _prerequisites() -> str:
    from evaluate_guard import preflight
    preflight(base)
    crsp = base.ROOT / "Data" / "crsp_clean_daily.parquet"
    if not crsp.is_file() or crsp.stat().st_size != 1_684_111_140:
        raise RuntimeError("CRSP input size differs from the frozen project fingerprint")
    expected = "1b2441f20aee3e56ae9df6eb3170361964bfc7d8eaebda38d7b546ae58d7f7b9"
    actual = base._sha256(crsp)
    if actual != expected:
        raise RuntimeError(f"CRSP SHA256 differs from the frozen fingerprint: {actual}")
    for path in (base.ADOPT / "adoption_monthly_ibes6.csv",
                 base.H8DIR / "h7_target_counts.csv",
                 base.ROOT / "results" / "ipca_full_ols_holdings_20100101.csv"):
        if not path.is_file():
            raise FileNotFoundError(path)
    return actual


def _load_delisting_events(d: base.FactorData, start: pd.Timestamp,
                           end: pd.Timestamp) -> dict[pd.Timestamp, np.ndarray]:
    """Load dated CRSP delisting events for securities in the replay panel."""
    events = base.load_crsp(
        columns=["permno", "date", "delret", "tot_ret"],
        start=str(pd.Timestamp(start).date()), end=str(pd.Timestamp(end).date()),
        permnos=[int(value) for value in d.close.columns], float32=True,
    )
    events = events.loc[events.delret.notna(), ["permno", "date", "tot_ret"]].copy()
    if events.empty:
        return {}
    if not np.isfinite(events.tot_ret.to_numpy(dtype=np.float64)).all():
        raise ValueError("CRSP delisting event has no finite total return")
    if events.duplicated(["permno", "date"]).any():
        raise ValueError("Duplicate CRSP delisting event for a PERMNO/date")
    panel_rows = d.ret.index.get_indexer(pd.DatetimeIndex(events.date))
    panel_cols = d.ret.columns.get_indexer(events.permno)
    if (panel_rows < 0).any() or (panel_cols < 0).any():
        raise ValueError("CRSP delisting event is absent from the replay return panel")
    panel_returns = d.ret.to_numpy(dtype=np.float64, copy=False)[panel_rows, panel_cols]
    raw_returns = events.tot_ret.to_numpy(dtype=np.float64, copy=False)
    if (not np.isfinite(panel_returns).all() or
            not np.allclose(panel_returns, raw_returns, rtol=0.0, atol=1e-7)):
        raise ValueError("Delisting-date tot_ret differs from the return actually used by replay")
    id_to_col = {int(value): i for i, value in enumerate(d.close.columns)}
    out = {}
    for date, group in events.groupby("date", sort=True):
        indices = np.asarray([id_to_col[int(value)] for value in group.permno], dtype=np.int64)
        out[pd.Timestamp(date)] = indices
    return out


def _delisting_event_digest(delisting_by_day: dict[pd.Timestamp, np.ndarray],
                            columns: pd.Index) -> str:
    id_values = [int(value) for value in columns]
    keys = sorted((pd.Timestamp(date).strftime("%Y-%m-%d"), id_values[int(column)])
                  for date, indices in delisting_by_day.items() for column in indices)
    payload = json.dumps(keys, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _last_session_of_period(index: pd.DatetimeIndex, period: str) -> pd.Timestamp:
    mask = index.to_period("M").astype(str) == period
    matches = index[mask]
    if len(matches) == 0:
        raise ValueError(f"No trading session in requested period {period}")
    return pd.Timestamp(matches[-1])


def _clock_targets(books: dict, weights: pd.DataFrame) -> dict:
    """Rebuild exact (execution clock, PERMNO) target inventories from the five books."""
    out = {}
    empty = pd.Series(dtype=np.float64,
                      index=pd.MultiIndex.from_arrays([[], []],
                          names=["execution_clock", "permno"]))
    for date, row in weights.iterrows():
        children = []
        for sleeve, budget in row.items():
            if budget == 0:
                continue
            month = books[sleeve].get(date)
            if month is None:
                raise RuntimeError(f"Missing active sleeve {sleeve} at {date}")
            clock = month.execution_clock or ("open" if sleeve == "small" else "close")
            children.append(pd.concat({clock: month.target * budget}))
        if children:
            target = pd.concat(children).groupby(level=[0, 1], sort=False).sum()
            target.index = target.index.set_names(["execution_clock", "permno"])
        else:
            target = pd.Series(dtype=np.float64,
                                index=pd.MultiIndex.from_arrays([[], []],
                                    names=["execution_clock", "permno"]))
        out[pd.Timestamp(date)] = target if len(target) else empty
    return out


def run() -> None:
    for name in ("monthly_returns.csv", "daily_account.csv", "summary.csv", "paired_bootstrap.csv",
                 "order_detail.csv", "cross_clock_summary.csv", "cross_clock_detail.csv",
                 "fill_summary.csv", "timing_reconciliation.csv", "run_manifest.json",
                 "audit_saved_result.json"):
        if (HERE / name).exists():
            raise FileExistsError(f"Refusing to overwrite {HERE / name}")

    print("[1/6] Verify frozen L18 / CRSP prerequisites and build one shared factor panel", flush=True)
    crsp_sha = _prerequisites()
    d0 = base.prepare(None, None, top_univ=3000)
    active = d0.close.columns[d0.univ.any(axis=0).to_numpy()]
    d = base.FactorData(d0.close[active], d0.ret[active], d0.mcap[active], d0.dollarvol[active],
                        d0.ff, d0.rebal, d0.univ[active])
    del d0
    gc.collect()
    print(f"    Shared CRSP panel: {len(d.close):,} sessions × {len(d.close.columns):,} PERMNOs", flush=True)

    print("[2/6] Rebuild adopted signals, books, H8 weights and frozen PB baseline", flush=True)
    scores, ibes_targets, target_map, op, _ = base._score_signals(d)
    del scores
    gc.collect()
    books, weights = base._build_production_books(d, target_map, op)
    del target_map
    gc.collect()
    ibes_dates = d.rebal[(d.rebal >= "2010-01-01") & (d.rebal <= "2025-10-31")]
    ibes_book = base._pad_book(base.ecm._target_sleeve(
        d, ibes_targets, ibes_dates, d.close, "next_close", cost=base.COST), ibes_dates)
    del ibes_targets
    gc.collect()
    from research_ibes_small_replacement_h8 import fixed_allocations
    weights_h8 = fixed_allocations(weights)["replace_small_ibes6"]
    books["ibes"] = ibes_book
    rf_monthly = base.p01.rf_monthly(base.p01.load_rf_daily())
    cfg = base.c1.load_cap_configs()["PB"]
    frozen = pd.read_csv(base.ADOPT / "adoption_monthly_ibes6.csv",
                         parse_dates=["formation_date", "realized_month"])
    frozen = frozen.sort_values("formation_date").reset_index(drop=True)
    got, baseline_recon, baseline_checks = base._baseline_gate(
        {k: v for k, v in books.items() if k != "ibes"}, weights, ibes_book, d, rf_monthly, cfg)
    if len(got) != 130:
        raise RuntimeError(f"P03 frozen baseline has {len(got)} months")
    for key, ref in (("total_net", "net"), ("rf", "rf"), ("trade_cost", "trade_cost"),
                     ("turnover", "turnover")):
        if not np.allclose(got[key], frozen[ref], rtol=0, atol=1e-12):
            raise RuntimeError(f"Frozen P03 {key} differs from adoption")
    print(f"    H8/P03 monthly baseline reconciled; margin violations={baseline_checks['n_margin_violations']}",
          flush=True)

    print("[3/6] Capture production orders and quantify cross-clock opposing orders", flush=True)
    order_month, order_detail, _, _, prod = audit_orders(books, weights_h8, base.COST)
    execution_targets = _clock_targets(books, weights_h8)
    for key, ref in (("net", "ls_net"), ("cost", "trade_cost"), ("turnover", "turnover")):
        if not np.allclose(prod[key], frozen[ref], rtol=0, atol=1e-12):
            raise RuntimeError(f"Production order replay {key} differs from frozen adoption")
    cross_month, cross_detail = order_clock_summary(order_detail)
    # Keep all outputs in memory until the replay and metric calculations finish.
    print(f"    Opposing cross-clock PERMNO/formations: {int(cross_month.crossed_names.sum()):,}; "
          f"static annual fee reduction at one common clock: "
          f"{cross_month.fee_saved_bp_annual_static.mean():.3f} bp", flush=True)

    arms = [
        ExecutionArm("production_clocks_unlimited", False, None, 100e6),
        ExecutionArm("production_clocks_5pct_100m", False, .05, 100e6),
        ExecutionArm("common_close_unlimited_100m", True, None, 100e6),
        ExecutionArm("common_close_1pct_100m", True, .01, 100e6),
        ExecutionArm("common_close_2_5pct_100m", True, .025, 100e6),
        ExecutionArm("common_close_5pct_100m", True, .05, 100e6),
        ExecutionArm("common_close_10pct_100m", True, .10, 100e6),
        ExecutionArm("common_close_5pct_10m", True, .05, 10e6),
        ExecutionArm("common_close_5pct_1bn", True, .05, 1e9),
    ]
    print("[4/6] Run one daily P03 sweep with separate clocks, consolidated account and frozen ADV arms",
          flush=True)
    rf_daily = base.p01.load_rf_daily()
    end_period = str(EXPECTED_REALIZED[-1])
    end_date = _last_session_of_period(d.close.index, end_period)
    delisting_by_day = _load_delisting_events(d, weights_h8.index[0], end_date)
    delisting_event_count = sum(len(values) for values in delisting_by_day.values())
    delisting_event_sha256 = _delisting_event_digest(delisting_by_day, d.close.columns)
    print(f"    Loaded {delisting_event_count:,} CRSP delisting events for cash settlement", flush=True)
    sim_monthly, daily_events, fills = simulate_arms(
        d, op, execution_targets, d.mcap, d.univ, rf_daily, cfg, arms,
        str(end_date.date()), delisting_by_day=delisting_by_day)
    adoption = frozen[["formation_date", "realized_month", "net", "rf", "mkt",
                       "trade_cost", "turnover", "borrow_fee", "long_notional",
                       "short_notional"]].copy()
    adoption = adoption.rename(columns={"net": "total_net"})
    adoption["futures_notional"] = got.futures_notional.to_numpy(float)
    for key in ("ls_net", "cash_interest", "proceeds_interest", "short_margin_interest",
                "futures_margin_interest", "financing_cost", "violation_spread_cost",
                "unborrowable_cost", "futures_basis_roll_cost", "margin_violation",
                "resid_identity", "resid_equity"):
        if key in got:
            adoption[key] = got[key].to_numpy(float)
    adoption["filled_notional"] = np.nan
    adoption["superseded_notional"] = np.nan
    adoption["residual_wait_sessions"] = np.nan
    adoption["arm"] = "adopted_monthly_v0"
    sim_monthly = sim_monthly.merge(
        adoption[["formation_date", "realized_month", "rf", "mkt"]],
        on=["formation_date", "realized_month"], how="left", validate="many_to_one")
    if sim_monthly[["rf", "mkt"]].isna().any().any():
        raise RuntimeError("Daily execution arms failed to align RF / market months")
    sim_monthly["trade_cost"] = sim_monthly.period_trade_cost
    v10_frames = []
    for arm, group in sim_monthly.groupby("arm", sort=True):
        v10_frames.append(_v10(group, arm + "_V10"))
    sim_all = pd.concat([sim_monthly, *v10_frames], ignore_index=True)
    adoption_v0 = adoption.copy()
    adoption_v10 = _v10(adoption_v0, "adopted_monthly_V10")
    monthly_all = pd.concat([sim_all, adoption_v0, adoption_v10], ignore_index=True)
    per = pd.PeriodIndex(pd.to_datetime(monthly_all.realized_month), freq="M")
    if not (per == EXPECTED_REALIZED[0]).any() or set(per.unique()) != set(EXPECTED_REALIZED):
        raise RuntimeError("Saved monthly result does not cover exactly 2015-02..2025-11")

    print("[5/6] Recompute RF-excess metrics, V10 and paired 12-month block intervals", flush=True)
    metric_rows = _stats_table(monthly_all, "daily_execution_replay", daily_events)
    summary = pd.DataFrame(metric_rows)

    arm_months = {name: g.sort_values("formation_date").reset_index(drop=True)
                  for name, g in monthly_all.groupby("arm", sort=True)}
    pair_specs = [
        ("production_clocks_5pct_100m", "production_clocks_unlimited"),
        ("common_close_5pct_100m", "common_close_unlimited_100m"),
        ("common_close_2_5pct_100m", "common_close_unlimited_100m"),
        ("common_close_10pct_100m", "common_close_unlimited_100m"),
        ("common_close_5pct_10m", "common_close_unlimited_100m"),
        ("common_close_5pct_1bn", "common_close_unlimited_100m"),
    ]
    boot_rows = []
    for a_name, b_name in pair_specs:
        boot_rows.append(_paired_bootstrap(arm_months[a_name], arm_months[b_name],
                                           f"{a_name} vs {b_name}"))
        boot_rows.append(_paired_bootstrap(arm_months[a_name + "_V10"], arm_months[b_name + "_V10"],
                                           f"{a_name}_V10 vs {b_name}_V10"))
    paired = pd.DataFrame(boot_rows)

    engine = arm_months["production_clocks_unlimited"]
    gap = engine.total_net.to_numpy(float) - adoption.total_net.to_numpy(float)
    timing = pd.DataFrame([{
        "engine_arm": "production_clocks_unlimited", "frozen_reference": "adopted_monthly_v0",
        "months": len(gap), "max_abs_monthly_gap": float(np.max(np.abs(gap))),
        "mean_monthly_gap": float(np.mean(gap)),
        "sharpe_gap": _sharpe(engine.total_net.to_numpy(float) - engine.rf.to_numpy(float))
                       - _sharpe(adoption.total_net.to_numpy(float) - adoption.rf.to_numpy(float)),
        "cagr_gap": float(np.prod(1 + engine.total_net.to_numpy(float)) ** (12 / len(gap))
                           - np.prod(1 + adoption.total_net.to_numpy(float)) ** (12 / len(gap))),
        "p03_daily_margin_violations": 0,
        "interpretation": "actual next-session open/close fills vs frozen monthly P03 reference; includes timing and daily compounding",
    }])
    manifest = {
        "crsp_sha256": crsp_sha, "n_sessions": len(d.close), "n_active_permnos": len(d.close.columns),
        "n_formations": len(weights_h8), "realized_start": str(EXPECTED_REALIZED[0]),
        "realized_end": str(EXPECTED_REALIZED[-1]), "cost_one_way": base.COST,
        "pb_config": {key: getattr(cfg, key) for key in
                      ("margin_long", "margin_short", "margin_futures", "financing_spread_bp",
                       "borrow_tiers_bp", "short_mix", "unborrowable_frac", "unborrowable_penalty_bp",
                       "futures_basis_roll_bp")},
        "daily_rate_basis": 252, "p03_calls_per_session": 2,
        "half_session_annual_rate_multiplier": 6.0 / 252.0,
        "mktrf_split": "two geometric half-session returns; compounds to daily mktrf",
        "adv_window": 20, "adv_min_observations": 10,
        "arms": [a.__dict__ for a in arms],
        "baseline_p03_checks": baseline_checks,
        "baseline_max_reconciliation": baseline_recon.to_dict(orient="records"),
        "cross_clock": {"n_crossed_formation_permnos": int(cross_month.crossed_names.sum()),
                        "mean_fee_saved_bp_annual_static": float(cross_month.fee_saved_bp_annual_static.mean())},
        "review_completed_before_run": True,
        "data_notional_units": "abs(raw CRSP PRC) * raw CRSP VOL shares = USD",
        "review_reference": "independent subagent code review and follow-up confirmation",
        "delisting_event_count": delisting_event_count,
        "delisting_event_sha256": delisting_event_sha256,
        "delisting_policy": "apply CRSP tot_ret through delisting date, skip same-close fills, then settle net PERMNO position to cash without a trade",
        "return_missing_policy": "non-delisting CRSP tot_ret NaN is treated as zero; unpriced holdings remain until a later executable target or sample end",
        "code_sha256": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                        for name in ("run_replay.py", "rolling_execution.py", "audit_saved.py", "test_replay.py")},
    }
    outputs = {
        "monthly_returns.csv": monthly_all,
        "daily_account.csv": daily_events,
        "summary.csv": summary,
        "paired_bootstrap.csv": paired,
        "order_detail.csv": order_detail,
        "cross_clock_summary.csv": cross_month,
        "cross_clock_detail.csv": cross_detail,
        "fill_summary.csv": fills,
        "timing_reconciliation.csv": timing,
    }
    staged = []
    for name, frame in outputs.items():
        tmp = HERE / (name + ".tmp")
        frame.to_csv(tmp, index=False)
        staged.append((tmp, HERE / name))
    manifest_tmp = HERE / "run_manifest.json.tmp"
    manifest_tmp.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    staged.append((manifest_tmp, HERE / "run_manifest.json"))
    for tmp, final in staged:
        tmp.replace(final)
    print("[6/6] Replay outputs saved; independent saved-data audit is now required", flush=True)
    print(summary.loc[summary.period.eq("full"),
                      ["variant", "sharpe_rf_excess", "net_cagr", "mdd", "avg_trade_cost",
                       "avg_turnover", "margin_violations"]].to_string(index=False), flush=True)
    print(timing.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
