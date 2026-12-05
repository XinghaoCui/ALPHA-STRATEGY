# -*- coding: utf-8 -*-
"""Independent saved-output audit for the two-layer window experiment.

This module intentionally imports no strategy implementation and never reads
CRSP into an analytical frame.  It reconstructs allocations, risk contributions,
performance, paired inference, and PB identities only from published CSV,
Parquet, and JSON artifacts; raw inputs are streamed solely to verify hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from publish_transaction import publish_text_files
from window_layer_registry import (
    BOOK_EXECUTION_CLOCKS,
    INPUT_ROLES,
    REVIEW_GATE_INPUTS,
    SAVED_AUDIT_INPUTS,
    execution_clock_for,
    resolve_input,
)


WINDOWS = (36, 24, 18, 12)
REESTS = (6, 3, 12)
PRIMARY_REEST = 6
WARMUP = 60
EXPECTED_N = 131
EXPECTED_REALIZED = pd.period_range("2015-02", "2025-12", freq="M")
EXPECTED_FORMATION = pd.period_range("2015-01", "2025-11", freq="M")
LEGS = ["core", "small", "wq40Q", "neissQ", "ipca"]
BLOCK = 12
NBOOT = 2000
SEED = 20261204
TOL = 1e-12
EXPECTED_OUTPUTS = {
    "window_layer_summary.csv",
    "window_layer_monthly.csv",
    "window_layer_exposures.csv",
    "window_layer_path_diagnostics.csv",
    "window_layer_leg_returns.csv",
    "window_layer_outer_weights.csv",
    "window_layer_outer_risk.csv",
    "window_layer_signal_weights.csv",
    "window_layer_signal_component_returns.csv",
    "window_layer_core_signal_panel.parquet",
    "window_layer_core_stock_returns.parquet",
    "window_layer_core_market_daily.csv",
    "window_layer_core_daily.csv",
    "window_layer_core_risk.csv",
    "window_layer_book_map.csv",
    "window_layer_book_months.csv",
    "window_layer_book_vectors.parquet",
    "window_layer_main_inference.csv",
    "window_layer_interactions.csv",
    "window_layer_reest_sensitivity.csv",
    "window_layer_annual_direction.csv",
    "window_layer_rolling36_direction.csv",
    "window_layer_warmup_invariance.csv",
    "window_layer_report.md",
}
EXPECTED_GIT_COMMIT = "3502bf7ea5854cfd1b852e3487a1904c7aff08f8"
EXPECTED_INPUTS = tuple(SAVED_AUDIT_INPUTS)
EXPECTED_ENVIRONMENT_FIELDS = {
    "python", "implementation", "platform", "numpy", "pandas", "scipy",
    "scikit_learn", "pyarrow", "matplotlib", "parquet_engine", "blas_lapack",
}
EXPECTED_HARD_CHECK_FIELDS = {
    "baseline_sharpe", "max_ledger_abs_diff", "max_outer_weight_abs_diff",
    "n_summary_paths", "n_primary_paths", "n_formal_monthly_rows",
    "all_margin_violations", "max_pb_residual", "warmup_exact_all",
    "noncore_returns_exact_across_inner",
    "noncore_holdings_exact_across_inner",
    "internal_variants_distinct_from_36", "review_gate_status",
    "review_gate_input_count", "manifest_input_count", "registered_book_count",
}
EXPECTED_BOOK_MAP_COLUMNS = (
    "inner_window", "leg", "book_id",
)
EXPECTED_BOOK_MONTH_COLUMNS = (
    "book_id", "formation_date", "execution_clock", "gross",
    "internal_cost", "internal_turnover", "overnight_carry",
    "n_instruments", "target_sum", "end_sum",
)
EXPECTED_BOOK_VECTOR_COLUMNS = (
    "book_id", "formation_date", "instrument_kind", "instrument_id",
    "target", "end_value",
)
EXPECTED_CAPITAL_CONFIG = {
    "margin_long": 0.15,
    "margin_short": 0.15,
    "margin_futures": 0.10,
    "financing_spread_bp": 50.0,
    "borrow_tiers_bp": {"large": 50.0, "mid": 150.0, "small": 350.0},
    "short_mix": {"large": 0.4, "mid": 0.3, "small": 0.3},
    "unborrowable_frac": 0.02,
    "unborrowable_policy": "penalty",
    "unborrowable_penalty_bp": 200.0,
    "futures_basis_roll_bp": 20.0,
    "proceeds_earns_rf": True,
    "short_margin_earns_rf": True,
    "futures_margin_earns_rf": True,
    "margin_violation_policy": "raise",
    "notional_basis": "start",
}
PERFORMANCE_COLUMNS = {
    "n_months", "port_cagr", "rf_cagr", "cagr_diff", "geo_excess_cagr",
    "arith_excess_annual", "sharpe_rf_excess_STANDARD",
    "sharpe_mean_std_DEPRECATED", "vol_annual", "mdd", "cvar95", "cvar99",
    "worst_month", "skew", "longest_recovery_months",
    "recovery_right_censored",
}
SUMMARY_META_COLUMNS = {
    "spec_id", "analysis_tier", "inner_window", "outer_window", "warmup",
    "reest", "inner_min_obs",
}
OUTER_RISK_COLUMNS = (
    "spec_id", "analysis_tier", "inner_window", "outer_window", "warmup",
    "reest", "decision_date", "estimation_start", "estimation_end", "n_obs",
    "leg", "estimated_vol_monthly", "weight", "risk_contribution",
    "is_formal_window",
)
SUMMARY_EXPOSURE_COLUMNS = {
    "long_notional", "short_notional", "futures_notional", "gross_exposure",
    "net_exposure", "borrowing", "free_cash", "margin_required", "margin_actual",
    "core_sleeve_long_notional_before_cross_leg_netting",
    "core_sleeve_short_notional_before_cross_leg_netting",
    "core_sleeve_futures_notional_before_cross_leg_netting",
    "core_sleeve_gross_exposure_before_cross_leg_netting",
    "core_sleeve_net_exposure_before_cross_leg_netting",
}
SUMMARY_FLOW_COLUMNS = {
    "cash_interest", "proceeds_interest", "short_margin_interest",
    "futures_margin_interest", "financing_cost", "violation_spread_cost",
    "borrow_fee", "unborrowable_cost", "futures_basis_roll_cost",
}
SUMMARY_DIAGNOSTIC_COLUMNS = {
    "portfolio_turnover_mean", "portfolio_trading_cost_annualized",
    "core_turnover_mean", "outer_weight_turnover_mean",
    "signal_weight_turnover_mean", "signal_weight_hhi_mean",
    "core_risk_contribution_mean", "core_estimated_vol_mean",
} | {
    f"weight_{leg}_{suffix}" for leg in LEGS
    for suffix in ("mean", "std", "min", "max")
}
EXPECTED_SUMMARY_COLUMNS = (
    SUMMARY_META_COLUMNS | PERFORMANCE_COLUMNS
    | {f"mean_{column}" for column in SUMMARY_EXPOSURE_COLUMNS}
    | {f"annualized_mean_{column}" for column in SUMMARY_FLOW_COLUMNS}
    | {"annualized_mean_total_capital_cost", "margin_violations",
       "max_abs_resid_identity", "max_abs_resid_cash", "max_abs_resid_equity",
       "delta_weight_core_mean_vs_36_36_same_reest"}
    | SUMMARY_DIAGNOSTIC_COLUMNS
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def strict_bool(values, label: str) -> np.ndarray:
    '''Parse a persisted boolean field without accepting unknown spellings.'''
    normalized = pd.Series(values, copy=False).astype('string').str.strip().str.lower()
    valid = normalized.isin(['true', 'false'])
    if normalized.isna().any() or not valid.all():
        bad = normalized.loc[normalized.isna() | ~valid].astype(str).unique().tolist()
        raise RuntimeError(f'invalid boolean values for {label}: {bad}')
    return normalized.eq('true').to_numpy(bool)


def publish_attestations(outdir: Path, json_text: str, markdown_text: str) -> None:
    publish_text_files(Path(outdir), {
        "saved_output_audit.json": json_text,
        "saved_output_audit.md": markdown_text,
    })


def sharpe(excess) -> float:
    values = np.asarray(excess, float)
    values = values[np.isfinite(values)]
    sd = values.std(ddof=1)
    return float(np.sqrt(12.0) * values.mean() / sd) if len(values) > 2 and sd > 0 else np.nan


def cagr(values) -> float:
    values = np.asarray(values, float)
    return float(np.prod(1.0 + values) ** (12.0 / len(values)) - 1.0)


def max_drawdown(values) -> float:
    wealth = pd.Series(np.cumprod(1.0 + np.asarray(values, float)))
    return float((wealth / wealth.cummax().clip(lower=1.0) - 1.0).min())


def cvar(values, quantile: float) -> float:
    values = np.asarray(values, float)
    threshold = np.quantile(values, quantile)
    return float(values[values <= threshold].mean())


def longest_recovery(values) -> tuple[int, bool]:
    nav = np.concatenate([[1.0], np.cumprod(1.0 + np.asarray(values, float))])
    peak = np.maximum.accumulate(nav)
    under = nav < peak
    best = current = 0
    for value in under[1:]:
        current = current + 1 if value else 0
        best = max(best, current)
    return int(best), bool(under[-1])


def stats(net, rf) -> dict:
    net = np.asarray(net, float)
    rf = np.asarray(rf, float)
    excess = net - rf
    recovery, right_censored = longest_recovery(net)
    return {
        "n_months": len(net),
        "port_cagr": cagr(net),
        "rf_cagr": cagr(rf),
        "cagr_diff": cagr(net) - cagr(rf),
        "geo_excess_cagr": float(
            (np.prod(1.0 + net) / np.prod(1.0 + rf)) ** (12.0 / len(net)) - 1.0
        ),
        "arith_excess_annual": float(12.0 * excess.mean()),
        "sharpe_rf_excess_STANDARD": sharpe(excess),
        "sharpe_mean_std_DEPRECATED": sharpe(net),
        "vol_annual": float(net.std(ddof=1) * np.sqrt(12.0)),
        "mdd": max_drawdown(net),
        "cvar95": cvar(net, 0.05),
        "cvar99": cvar(net, 0.01),
        "worst_month": float(net.min()),
        "skew": float(pd.Series(net).skew()),
        "longest_recovery_months": recovery,
        "recovery_right_censored": int(right_censored),
    }


def allocate(legs: pd.DataFrame, outer_window: int, reest: int,
             warmup: int = WARMUP, *, allow_partial_history: bool = False) -> pd.DataFrame:
    periods = legs.index.to_period("M")
    if not periods.equals(pd.period_range(periods[0], periods[-1], freq="M")):
        raise RuntimeError("saved legs are not consecutive natural months")
    weights = pd.DataFrame(np.nan, index=legs.index, columns=legs.columns)
    current = None
    for k in range(len(legs)):
        if k < warmup:
            continue
        if current is None or (k - warmup) % reest == 0:
            history = legs.iloc[max(0, k - outer_window):k]
            required = min(k, outer_window) if allow_partial_history else outer_window
            if (required < 2 or len(history) != required
                    or history.notna().sum().ne(required).any()):
                raise RuntimeError("saved legs do not supply an exact outer window")
            volatility = history.std(ddof=1).replace(0.0, np.nan)
            inverse = 1.0 / volatility
            current = (inverse / inverse.sum()).fillna(0.0).to_numpy(float)
        weights.iloc[k] = current
    return weights


def capped_signal_weights(component_returns: pd.DataFrame, window: int,
                          cap: float = 0.60) -> pd.DataFrame:
    """Independent replica of the past-only capped inverse-vol signal allocator."""
    minimum = min(24, int(window))
    sigma = component_returns[["m", "i", "h"]].rolling(
        int(window), min_periods=minimum
    ).std().shift(1)
    values = sigma.to_numpy(float)
    out = np.zeros_like(values)
    for row_number, volatility in enumerate(values):
        active = np.isfinite(volatility) & (volatility > 0)
        if not active.any():
            out[row_number] = min(cap, 1.0 / len(volatility))
            continue
        remaining = 1.0
        while active.any():
            indices = np.flatnonzero(active)
            relative = volatility[indices].min() / volatility[indices]
            proposed = remaining * relative / relative.sum()
            binding = proposed > cap
            if not binding.any():
                out[row_number, indices] = proposed
                break
            fixed = indices[binding]
            out[row_number, fixed] = cap
            remaining = max(0.0, remaining - len(fixed) * cap)
            active[fixed] = False
    return pd.DataFrame(out, index=component_returns.index, columns=["m", "i", "h"])


def assert_frame_with_nan(actual: pd.DataFrame, expected: pd.DataFrame,
                          label: str, atol=TOL) -> float:
    if not actual.index.equals(expected.index) or list(actual.columns) != list(expected.columns):
        raise RuntimeError(f"frame labels differ for {label}")
    a = actual.to_numpy(float)
    e = expected.to_numpy(float)
    if np.isinf(a).any() or np.isinf(e).any():
        raise RuntimeError(f"infinite value for {label}")
    if not np.array_equal(np.isnan(a), np.isnan(e)):
        raise RuntimeError(f"missing-value pattern differs for {label}")
    mask = np.isfinite(a) & np.isfinite(e)
    if not mask.any():
        return 0.0
    return assert_close(a[mask], e[mask], label, atol=atol)


def load_core_signal_panel(panel: pd.DataFrame):
    required = {
        "formation_date", "column_position", "instrument_id", "eligible",
        "m", "i", "h", "next_close_valid",
    }
    if set(panel.columns) != required:
        raise RuntimeError("Core signal panel schema differs from the frozen schema")
    panel = panel.copy()
    panel["formation_date"] = pd.to_datetime(panel["formation_date"], errors="raise")
    if (panel.duplicated(["formation_date", "column_position"]).any()
            or panel.duplicated(["formation_date", "instrument_id"]).any()):
        raise RuntimeError("Core signal panel contains duplicate natural keys")
    if np.isinf(panel[["m", "i", "h"]].to_numpy(float)).any():
        raise RuntimeError("Core signal panel contains infinite scores")
    panel["eligible"] = strict_bool(panel["eligible"], "Core signal eligible")
    panel["next_close_valid"] = strict_bool(
        panel["next_close_valid"], "Core signal next-close validity"
    )
    by_date = {}
    reference_ids = None
    for date, group in panel.groupby("formation_date", sort=True):
        group = group.sort_values("column_position").reset_index(drop=True)
        positions = group["column_position"].to_numpy()
        if (not np.issubdtype(positions.dtype, np.integer)
                or not np.array_equal(positions, np.arange(len(group)))):
            raise RuntimeError(f"Core signal column order is incomplete at {date}")
        identifiers = group["instrument_id"].astype(str)
        if identifiers.str.strip().eq("").any() or identifiers.str.lower().eq("nan").any():
            raise RuntimeError(f"Core signal panel has empty identifiers at {date}")
        current_ids = identifiers.to_numpy(object)
        if reference_ids is None:
            reference_ids = current_ids
        elif not np.array_equal(current_ids, reference_ids):
            raise RuntimeError("Core signal instrument order changes across formation dates")
        group["instrument_id"] = current_ids
        by_date[pd.Timestamp(date)] = group.set_index("instrument_id")
    dates = pd.DatetimeIndex(sorted(by_date))
    periods = dates.to_period("M")
    if (not dates.is_unique or not dates.is_monotonic_increasing
            or not periods.equals(pd.period_range(periods[0], periods[-1], freq="M"))):
        raise RuntimeError("Core signal formation calendar is invalid")
    return by_date, dates, list(reference_ids)


def reconstruct_core_targets(signal_by_date: dict, signal_weights: pd.DataFrame) -> dict:
    """Rebuild the original, pre-execution Core targets.

    Production uses these unfiltered targets for the daily target-vol proxy.
    The next-close validity filter is applied separately when reconstructing the
    tradable raw Core book.
    """
    targets = {}
    signal_dates = pd.DatetimeIndex(sorted(signal_by_date))
    if not signal_weights.index.equals(signal_dates):
        raise RuntimeError("Core signal weights and stock signal panel timestamps differ")
    for date in signal_dates:
        panel = signal_by_date[date]
        weight = signal_weights.loc[date]
        composite = (
            panel["m"] * float(weight["m"])
            + panel["i"].fillna(0.0) * float(weight["i"])
            + panel["h"].fillna(0.0) * float(weight["h"])
        )
        valid = panel["eligible"].astype(bool) & np.isfinite(composite)
        score = composite.loc[valid]
        if len(score) < 50:
            targets[date] = pd.Series(dtype=float)
            continue
        group = pd.qcut(score.rank(method="first"), 10, labels=False)
        long_names = score.index[group == 9]
        short_names = score.index[group == 0]
        target = pd.concat([
            pd.Series(1.0 / len(long_names), index=long_names, dtype=float),
            pd.Series(-1.0 / len(short_names), index=short_names, dtype=float),
        ])
        targets[date] = target.copy()
    return targets


def load_core_stock_returns(frame: pd.DataFrame):
    if set(frame.columns) != {"date", "instrument_id", "ret"}:
        raise RuntimeError("Core stock-return schema differs from the frozen schema")
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame["instrument_id"] = frame["instrument_id"].astype(str)
    if frame["ret"].dtype != np.dtype("float32"):
        raise RuntimeError("Core stock-return dtype must preserve source float32")
    if (frame.duplicated(["date", "instrument_id"]).any()
            or np.isinf(frame["ret"].to_numpy(float)).any()):
        raise RuntimeError("Core stock-return table has duplicate keys or infinite values")
    return {
        pd.Timestamp(date): group.set_index("instrument_id")["ret"].astype(np.float32)
        for date, group in frame.groupby("date", sort=True)
    }


def validate_core_daily_diagnostics(frame: pd.DataFrame) -> None:
    expected = {"inner_window", "date", "core_daily_return"}
    if (set(frame.columns) != expected
            or frame.duplicated(["inner_window", "date"]).any()
            or set(frame["inner_window"]) != set(WINDOWS)
            or not np.isfinite(frame["core_daily_return"].to_numpy(float)).all()):
        raise RuntimeError("saved Core daily-return diagnostics are invalid")


def validate_core_risk_diagnostics(frame: pd.DataFrame) -> None:
    expected = {
        "inner_window", "formation_date", "raw_core_gross", "sigma", "leverage",
        "beta_market", "beta", "market_full", "market_carry",
    }
    numeric = list(expected - {"inner_window", "formation_date"})
    if (set(frame.columns) != expected
            or frame.duplicated(["inner_window", "formation_date"]).any()
            or set(frame["inner_window"]) != set(WINDOWS)
            or np.isinf(frame[numeric].to_numpy(float)).any()):
        raise RuntimeError("saved Core risk diagnostics are invalid")


def select_saved_outer_risk(frame: pd.DataFrame, spec: str) -> pd.DataFrame:
    """Select one outer-risk surface and reject Core-risk table mix-ups."""
    if tuple(frame.columns) != OUTER_RISK_COLUMNS:
        raise RuntimeError("saved outer-risk table schema is invalid")
    return frame.loc[frame["spec_id"].eq(spec)].sort_values(
        ["decision_date", "leg"]
    ).reset_index(drop=True)


def expected_core_return_keys(targets_by_inner: dict[int, dict], formations,
                              calendar) -> dict:
    formations = pd.DatetimeIndex(formations)
    calendar = pd.DatetimeIndex(calendar)
    required = {date: set() for date in calendar}
    for targets in targets_by_inner.values():
        for left, right in zip(formations[:-1], formations[1:]):
            names = pd.Index(targets.get(left, pd.Series(dtype=float)).index)
            if len(names) == 0:
                continue
            i0, i1 = calendar.get_loc(left), calendar.get_loc(right)
            for date in calendar[i0 + 2:min(i1 + 2, len(calendar))]:
                required[date].update(names.tolist())
    return {date: names for date, names in required.items() if names}


def validate_core_return_coverage(return_by_date: dict, expected_by_date: dict) -> None:
    if set(return_by_date) != set(expected_by_date):
        raise RuntimeError("Core stock-return dates do not exactly match held-name needs")
    for date, names in expected_by_date.items():
        if set(return_by_date[date].index) != set(names):
            raise RuntimeError(f"Core stock-return name coverage differs at {date}")


def reconstruct_raw_core_book(targets: dict, signal_by_date: dict, formations,
                              calendar, return_by_date: dict) -> dict:
    """Replay target_book's next-close path with exact float32 arithmetic."""
    formations = pd.DatetimeIndex(formations)
    calendar = pd.DatetimeIndex(calendar)
    prior = pd.Series(dtype=float)
    active = False
    book = {}
    for left, right in zip(formations[:-1], formations[1:]):
        positions = prior.copy()
        nav = 1.0
        target = pd.Series(targets.get(left, pd.Series(dtype=float)), dtype=float)
        target = target[np.isfinite(target) & target.ne(0.0)]
        executable = signal_by_date[left]["next_close_valid"].reindex(
            target.index
        ).fillna(False).astype(bool)
        # target_book retains the identifiers but assigns zero dollars when the
        # deferred execution price is unavailable.
        target = target.where(executable, 0.0)
        start = target * nav
        positions = start.copy()
        active = active or bool(len(target))
        carry = 0.0
        i0, i1 = calendar.get_loc(left), calendar.get_loc(right)
        for i in range(i0, i1):
            has_next = i + 2 < len(calendar)
            if has_next:
                date = calendar[i + 2]
                total_return = return_by_date.get(
                    date, pd.Series(dtype=np.float32)
                ).reindex(positions.index).fillna(np.float32(0.0)).astype(np.float32)
                # This apparently redundant bridge is intentional. It exactly
                # matches target_book's float32 (1 + tr) - 1 next-close path.
                effective_return = (1 + total_return) - 1
            else:
                date = calendar[-1]
                effective_return = pd.Series(
                    np.zeros(len(positions), dtype=np.float32), index=positions.index
                )
            pnl = float(positions @ effective_return)
            nav += pnl
            if nav <= 0:
                raise RuntimeError(f"independently rebuilt raw Core exhausted at {date}")
            positions = positions * (1.0 + effective_return)
            if i == i1 - 1:
                carry = pnl
        if active:
            book[left] = {
                "gross": nav - 1.0,
                "target": start,
                "end_value": positions.copy(),
                "internal_cost": 0.0,
                "internal_turnover": 0.0,
                "overnight_carry": carry,
                "execution_clock": "next_close",
            }
        prior = positions / nav
    return book


def natural_book_returns(book: dict) -> pd.Series:
    values = {}
    realized_carry = 0.0
    for date, month in book.items():
        net = realized_carry + month["gross"] - month["overnight_carry"]
        if not np.isfinite(net) or net <= -1.0:
            raise RuntimeError(f"invalid raw Core natural return at {date}")
        values[date] = net
        realized_carry = month["overnight_carry"] / (1.0 + net)
    return pd.Series(values, dtype=float)


def reconstruct_core_daily(targets: dict, formations, calendar,
                           return_by_date: dict) -> pd.Series:
    formations = pd.DatetimeIndex(formations)
    calendar = pd.DatetimeIndex(calendar)
    executions = {}
    for formation in formations:
        location = calendar.get_loc(formation) + 1
        if location < len(calendar):
            executions[calendar[location]] = pd.Series(
                targets.get(formation, pd.Series(dtype=float)), dtype=float
            )
    nav = 1.0
    positions = pd.Series(dtype=float)
    active = False
    values = {}
    for date in calendar:
        if active:
            returns = return_by_date.get(date, pd.Series(dtype=float)).reindex(
                positions.index
            ).fillna(0.0)
            pnl = float(positions @ returns)
            values[date] = pnl / nav
            nav += pnl
            if nav <= 0:
                raise RuntimeError(f"independently rebuilt Core daily NAV exhausted at {date}")
            positions = positions * (1.0 + returns)
        if date in executions:
            target = executions[date]
            positions = target[np.isfinite(target) & target.ne(0.0)] * nav
            active = bool(len(positions))
    return pd.Series(values, dtype=float, name="core_daily_return")


def reconstruct_core_risk(raw_gross: pd.Series, daily_core: pd.Series,
                          formations, calendar, market_daily: pd.Series) -> pd.DataFrame:
    sigma = {}
    for date in raw_gross.index:
        history = daily_core.loc[:date]
        sigma[date] = (
            float(history.tail(126).std() * np.sqrt(252))
            if len(history) >= 60 else np.nan
        )
    sigma = pd.Series(sigma, dtype=float)
    leverage = (0.12 / sigma).clip(upper=1.5).where(sigma.notna(), 1.0)

    calendar = pd.DatetimeIndex(calendar)
    formations = pd.DatetimeIndex(formations)
    positions = [calendar.get_loc(date) for date in formations]
    market_monthly = pd.Series([
        float((1.0 + market_daily.iloc[
            (positions[k - 1] + 1 if k > 0 else 0):positions[k] + 1
        ]).prod() - 1.0)
        for k in range(len(formations))
    ], index=formations)
    beta_market = market_monthly.shift(-1).reindex(raw_gross.index)
    beta = (
        raw_gross.rolling(36).cov(beta_market)
        / beta_market.rolling(36).var()
    ).shift(1)

    market_full = {}
    market_carry = {}
    for left, right in zip(formations[:-1], formations[1:]):
        i0, i1 = calendar.get_loc(left), calendar.get_loc(right)
        full = float((1.0 + market_daily.iloc[i0 + 2:min(i1 + 2, len(calendar))]).prod() - 1.0)
        through = float((1.0 + market_daily.iloc[i0 + 2:i1 + 1]).prod() - 1.0)
        market_full[left] = full
        market_carry[left] = full - through
    return pd.DataFrame({
        "raw_core_gross": raw_gross,
        "sigma": sigma.reindex(raw_gross.index),
        "leverage": leverage.reindex(raw_gross.index),
        "beta_market": beta_market.reindex(raw_gross.index),
        "beta": beta.reindex(raw_gross.index),
        "market_full": pd.Series(market_full).reindex(raw_gross.index),
        "market_carry": pd.Series(market_carry).reindex(raw_gross.index),
    })


def scale_raw_core_book(raw_book: dict, risk: pd.DataFrame) -> dict:
    out = {}
    for date, month in raw_book.items():
        row = risk.loc[date]
        if not np.isfinite(row[["beta", "market_full", "market_carry"]]).all():
            continue
        leverage = float(row["leverage"])
        hedge = -leverage * float(row["beta"])
        target = month["target"] * leverage
        end_value = month["end_value"] * leverage
        target.loc["str:index_future"] = hedge
        end_value.loc["str:index_future"] = hedge * (1.0 + float(row["market_full"]))
        out[date] = {
            "gross": (
                leverage * month["gross"] + hedge * float(row["market_full"])
            ),
            "target": target,
            "end_value": end_value,
            "internal_cost": abs(leverage) * month["internal_cost"],
            "internal_turnover": abs(leverage) * month["internal_turnover"],
            "overnight_carry": (
                leverage * month["overnight_carry"]
                + hedge * float(row["market_carry"])
            ),
            "execution_clock": "next_close",
        }
    return out


def assert_reconstructed_book(book_id: str, book: dict, month_lookup: dict,
                              vector_lookup: dict, atol=TOL) -> float:
    saved_dates = {date for candidate, date in month_lookup if candidate == book_id}
    if saved_dates != set(book):
        raise RuntimeError(f"reconstructed book calendar differs for {book_id}")
    maximum = 0.0
    for date, month in book.items():
        saved = month_lookup[(book_id, date)]
        if str(saved.execution_clock) != month["execution_clock"]:
            raise RuntimeError(f"execution clock differs for {book_id} at {date}")
        for field in ("gross", "internal_cost", "internal_turnover", "overnight_carry"):
            maximum = max(maximum, assert_close(
                [getattr(saved, field)], [month[field]], f"{book_id}.{date}.{field}",
                atol=atol,
            ))
        saved_vectors = {
            identifier: (target, end_value)
            for _, identifier, target, end_value in vector_lookup.get((book_id, date), [])
        }
        target = pd.Series(month["target"], dtype=float)
        end_value = pd.Series(month["end_value"], dtype=float)
        identifiers = target.index.union(end_value.index, sort=False)
        rebuilt = {
            str(identifier): (
                float(target.get(identifier, 0.0)), float(end_value.get(identifier, 0.0))
            )
            for identifier in identifiers
            if target.get(identifier, 0.0) != 0.0 or end_value.get(identifier, 0.0) != 0.0
        }
        if set(saved_vectors) != set(rebuilt):
            raise RuntimeError(f"security vector identifiers differ for {book_id} at {date}")
        for identifier, pair in rebuilt.items():
            maximum = max(maximum, assert_close(
                saved_vectors[identifier], pair,
                f"{book_id}.{date}.{identifier}", atol=atol,
            ))
    return maximum


def load_book_inputs(book_map: pd.DataFrame, book_months: pd.DataFrame,
                     book_vectors: pd.DataFrame):
    expected_schemas = (
        (book_map, EXPECTED_BOOK_MAP_COLUMNS, "book map"),
        (book_months, EXPECTED_BOOK_MONTH_COLUMNS, "book month table"),
        (book_vectors, EXPECTED_BOOK_VECTOR_COLUMNS, "book vector table"),
    )
    for frame, expected, label in expected_schemas:
        if frame.columns.duplicated().any() or tuple(frame.columns) != expected:
            raise RuntimeError(f"{label} schema differs from the exact registered schema")
    expected_map = {
        (inner, leg, f"core_{inner}" if leg == "core" else f"common_{leg}")
        for inner in WINDOWS for leg in LEGS
    }
    registry = set(zip(book_map["inner_window"], book_map["leg"], book_map["book_id"]))
    if len(book_map) != len(expected_map) or registry != expected_map:
        raise RuntimeError("book map does not match the frozen 4x5 registry")
    if book_map.duplicated(["inner_window", "leg"]).any():
        raise RuntimeError("book map contains duplicate inner/leg rows")
    if book_months.duplicated(["book_id", "formation_date"]).any():
        raise RuntimeError("book month table contains duplicate rows")
    if book_vectors.duplicated(
            ["book_id", "formation_date", "instrument_kind", "instrument_id"]
    ).any():
        raise RuntimeError("book vector table contains duplicate instruments")
    if not set(book_vectors["instrument_kind"]).issubset({"stock", "future"}):
        raise RuntimeError("unknown instrument kind in saved book vectors")
    identifiers = book_vectors["instrument_id"].astype(str)
    if identifiers.str.strip().eq("").any() or identifiers.str.lower().eq("nan").any():
        raise RuntimeError("saved book vectors contain an empty instrument identifier")
    future_rows = book_vectors["instrument_kind"].eq("future")
    if (not book_vectors.loc[future_rows, "instrument_id"].eq("str:index_future").all()
            or book_vectors.loc[~future_rows, "instrument_id"].eq("str:index_future").any()):
        raise RuntimeError("future identifier classification is invalid")
    numeric_month = [
        "gross", "internal_cost", "internal_turnover", "overnight_carry",
        "n_instruments", "target_sum", "end_sum",
    ]
    if (not np.isfinite(book_months[numeric_month].to_numpy(float)).all()
            or not np.isfinite(book_vectors[["target", "end_value"]].to_numpy(float)).all()):
        raise RuntimeError("saved book inputs contain non-finite values")
    expected_books = {row[2] for row in expected_map} | {
        f"raw_core_{inner}" for inner in WINDOWS
    }
    if set(book_months["book_id"]) != expected_books or set(book_vectors["book_id"]) != expected_books:
        raise RuntimeError("saved book inputs do not cover exactly the twelve source books")
    month_keys = set(zip(book_months["book_id"], book_months["formation_date"]))
    vector_keys = set(zip(book_vectors["book_id"], book_vectors["formation_date"]))
    if not vector_keys.issubset(month_keys):
        raise RuntimeError("book vectors contain months absent from the scalar table")
    for book_id, group in book_months.groupby("book_id"):
        periods = pd.DatetimeIndex(group.sort_values("formation_date")["formation_date"]).to_period("M")
        if not periods.equals(pd.period_range(periods[0], periods[-1], freq="M")):
            raise RuntimeError(f"source-book calendar is not contiguous for {book_id}")

    month_lookup = {}
    for row in book_months.itertuples(index=False):
        key = (row.book_id, pd.Timestamp(row.formation_date))
        clock = str(row.execution_clock).strip()
        expected_clock = execution_clock_for(row.book_id)
        if clock != expected_clock:
            raise RuntimeError(
                f"execution clock differs for {key}: {clock!r} != {expected_clock!r}"
            )
        if float(row.n_instruments) != int(row.n_instruments) or int(row.n_instruments) < 0:
            raise RuntimeError(f"invalid book vector count for {key}")
        month_lookup[key] = row
    vector_lookup = {}
    for key, group in book_vectors.groupby(["book_id", "formation_date"], sort=False):
        normalized_key = (key[0], pd.Timestamp(key[1]))
        records = [
            (row.instrument_kind, str(row.instrument_id), float(row.target),
             float(row.end_value))
            for row in group.itertuples(index=False)
        ]
        vector_lookup[normalized_key] = records
    for key, month in month_lookup.items():
        records = vector_lookup.get(key, [])
        if len(records) != int(month.n_instruments):
            raise RuntimeError(f"book vector count differs for {key}")
        assert_close([sum(row[2] for row in records)], [month.target_sum],
                     f"book target sum {key}")
        assert_close([sum(row[3] for row in records)], [month.end_sum],
                     f"book end sum {key}")
    map_lookup = {
        (int(row.inner_window), row.leg): row.book_id
        for row in book_map.itertuples(index=False)
    }
    return map_lookup, month_lookup, vector_lookup


def replay_books(weights: pd.DataFrame, column_to_book: dict,
                 month_lookup: dict, vector_lookup: dict,
                 cost: float = 0.001) -> pd.DataFrame:
    """Replay combined_net and start-notional exposure without strategy imports."""
    previous = {}
    realized_carry = 0.0
    result = pd.DataFrame(np.nan, index=weights.index, columns=[
        "net", "cost", "turnover", "long_notional", "short_notional",
        "futures_notional", "core_long_notional", "core_short_notional",
        "core_futures_notional",
    ])
    for formation_date, row in weights.iterrows():
        if row.isna().any():
            continue
        gross = realized_carry
        internal_cost = 0.0
        next_carry = 0.0
        internal_turnover = 0.0
        start, end, core_start = {}, {}, {}
        for leg, weight in row.items():
            weight = float(weight)
            if weight == 0.0:
                continue
            book_id = column_to_book[leg]
            key = (book_id, pd.Timestamp(formation_date))
            if key not in month_lookup:
                raise RuntimeError(f"missing active source book {book_id} at {formation_date}")
            month = month_lookup[key]
            clock = str(month.execution_clock)
            for kind, instrument_id, target, end_value in vector_lookup.get(key, []):
                instrument = (clock, kind, instrument_id)
                start[instrument] = start.get(instrument, 0.0) + weight * target
                end[instrument] = end.get(instrument, 0.0) + weight * end_value
                if leg == "core":
                    core_start[instrument] = core_start.get(instrument, 0.0) + weight * target
            gross += weight * (float(month.gross) - float(month.overnight_carry))
            next_carry += weight * float(month.overnight_carry)
            internal_cost += abs(weight) * float(month.internal_cost)
            internal_turnover += abs(weight) * float(month.internal_turnover)
        order_keys = set(start) | set(previous)
        volume = float(sum(abs(start.get(key, 0.0) - previous.get(key, 0.0))
                           for key in order_keys))
        net = gross - internal_cost - cost * volume
        if not np.isfinite(net) or net <= -1.0:
            raise RuntimeError(f"invalid independently replayed net return at {formation_date}")
        previous = {
            key: value / (1.0 + net) for key, value in end.items()
            if value != 0.0
        }
        realized_carry = next_carry / (1.0 + net)

        def notionals(values):
            long_notional = short_notional = futures_notional = 0.0
            for (_, kind, _), value in values.items():
                if kind == "future":
                    futures_notional += abs(value)
                elif value > 0:
                    long_notional += value
                elif value < 0:
                    short_notional += -value
            return long_notional, short_notional, futures_notional

        long_notional, short_notional, futures_notional = notionals(start)
        core_long, core_short, core_futures = notionals(core_start)
        result.loc[formation_date] = (
            net, internal_cost + cost * volume, volume / 2.0 + internal_turnover,
            long_notional, short_notional, futures_notional,
            core_long, core_short, core_futures,
        )
    return result


def risk_rows(legs: pd.DataFrame, weights: pd.DataFrame,
              outer_window: int, reest: int) -> pd.DataFrame:
    rows = []
    for k in range(WARMUP, len(legs), reest):
        history = legs.iloc[k - outer_window:k]
        covariance = history.cov().to_numpy(float)
        w = weights.iloc[k].to_numpy(float)
        variance = float(w @ covariance @ w)
        rc = w * (covariance @ w) / variance
        vol = history.std(ddof=1)
        for j, leg in enumerate(LEGS):
            rows.append({
                "decision_date": weights.index[k],
                "estimation_start": history.index[0],
                "estimation_end": history.index[-1],
                "n_obs": outer_window,
                "leg": leg,
                "estimated_vol_monthly": float(vol[leg]),
                "weight": float(w[j]),
                "risk_contribution": float(rc[j]),
            })
    return pd.DataFrame(rows)


def block_bootstrap(candidate: pd.DataFrame, reference: pd.DataFrame) -> dict:
    c_ex = (candidate["total_net"] - candidate["rf"]).to_numpy(float)
    r_ex = (reference["total_net"] - reference["rf"]).to_numpy(float)
    c_net = candidate["total_net"].to_numpy(float)
    r_net = reference["total_net"].to_numpy(float)
    n = len(c_ex)
    rng = np.random.default_rng(SEED)
    starts = np.arange(n - BLOCK + 1)
    nblocks = int(np.ceil(n / BLOCK))
    d_sharpe = np.empty(NBOOT)
    d_cagr = np.empty(NBOOT)
    for b in range(NBOOT):
        idx = np.concatenate([
            np.arange(start, start + BLOCK)
            for start in rng.choice(starts, nblocks, replace=True)
        ])[:n]
        d_sharpe[b] = sharpe(c_ex[idx]) - sharpe(r_ex[idx])
        d_cagr[b] = cagr(c_net[idx]) - cagr(r_net[idx])
    finite = d_sharpe[np.isfinite(d_sharpe)]
    sign_tail = (
        min(1.0, 2.0 * min((finite <= 0).mean(), (finite >= 0).mean()))
        if len(finite) else np.nan
    )
    return {
        "d_sharpe": sharpe(c_ex) - sharpe(r_ex),
        "d_sharpe_ci_lo": float(np.nanpercentile(d_sharpe, 2.5)),
        "d_sharpe_ci_hi": float(np.nanpercentile(d_sharpe, 97.5)),
        "d_sharpe_sign_tail_probability": float(sign_tail),
        "d_cagr": cagr(c_net) - cagr(r_net),
        "d_cagr_ci_lo": float(np.nanpercentile(d_cagr, 2.5)),
        "d_cagr_ci_hi": float(np.nanpercentile(d_cagr, 97.5)),
    }


def stability(candidate: pd.DataFrame, reference: pd.DataFrame) -> dict:
    c = (candidate["total_net"] - candidate["rf"]).to_numpy(float)
    r = (reference["total_net"] - reference["rf"]).to_numpy(float)
    months = pd.DatetimeIndex(candidate["realized_month"])
    half = len(c) // 2
    early = sharpe(c[:half]) - sharpe(r[:half])
    late = sharpe(c[half:]) - sharpe(r[half:])
    annual = []
    for year in sorted(set(months.year)):
        loc = np.flatnonzero(months.year == year)
        annual.append(sharpe(c[loc]) - sharpe(r[loc]))
    rolling = np.array([
        sharpe(c[start:start + 36]) - sharpe(r[start:start + 36])
        for start in range(len(c) - 36 + 1)
    ])
    return {
        "early_d_sharpe": early,
        "early_n": half,
        "late_d_sharpe": late,
        "late_n": len(c) - half,
        "early_late_both_positive": bool(early > 0 and late > 0),
        "annual_positive": int((np.asarray(annual) > 0).sum()),
        "annual_total": len(annual),
        "rolling36_positive": int((rolling > 0).sum()),
        "rolling36_total": len(rolling),
        "rolling36_positive_fraction": float((rolling > 0).mean()),
    }


def bh(values) -> np.ndarray:
    values = np.asarray(values, float)
    out = np.full(len(values), np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    if len(valid) == 0:
        return out
    order = valid[np.argsort(values[valid])]
    adjusted = values[order] * len(order) / np.arange(1, len(order) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return out


def ledger_month(exposure: pd.Series, rf: float, cfg: dict) -> dict:
    ls_net = float(exposure["ls_net"])
    long = float(exposure["long_notional"])
    short = abs(float(exposure["short_notional"]))
    futures = abs(float(exposure["futures_notional"]))
    margin_long = float(cfg["margin_long"])
    margin_short = float(cfg["margin_short"])
    margin_futures = float(cfg["margin_futures"])
    borrowing = max(0.0, long + margin_short * short + margin_futures * futures - 1.0)
    cap = (1.0 - margin_long) * long
    violation = borrowing > cap + 1e-12
    if violation:
        if cfg["margin_violation_policy"] == "raise":
            raise RuntimeError("independently reconstructed margin violation")
        borrowing = cap
    free_cash = 1.0 - long - margin_short * short - margin_futures * futures + borrowing
    margin_required = margin_long * long + margin_short * short + margin_futures * futures
    margin_actual = long - borrowing + margin_short * short + margin_futures * futures
    cash_interest = rf * free_cash
    proceeds_interest = rf * short if cfg["proceeds_earns_rf"] else 0.0
    short_margin_interest = rf * margin_short * short if cfg["short_margin_earns_rf"] else 0.0
    futures_margin_interest = rf * margin_futures * futures if cfg["futures_margin_earns_rf"] else 0.0
    monthly_bp = lambda annual: float(annual) / 10000.0 / 12.0
    spread = monthly_bp(cfg["financing_spread_bp"])
    financing_cost = (rf + spread) * borrowing
    violation_spread_cost = spread * max(0.0, -free_cash)
    unborrowable = float(cfg["unborrowable_frac"])
    borrowable = short * (1.0 - unborrowable)
    borrow_fee = sum(
        monthly_bp(cfg["borrow_tiers_bp"][tier])
        * borrowable * cfg["short_mix"][tier]
        for tier in cfg["borrow_tiers_bp"]
    )
    unborrowable_cost = (
        monthly_bp(cfg["unborrowable_penalty_bp"]) * short * unborrowable
        if cfg["unborrowable_policy"] == "penalty" else 0.0
    )
    futures_basis_roll_cost = monthly_bp(cfg["futures_basis_roll_bp"]) * futures
    total_net = (
        ls_net + cash_interest + proceeds_interest + short_margin_interest
        + futures_margin_interest - financing_cost - violation_spread_cost
        - borrow_fee - unborrowable_cost - futures_basis_roll_cost
    )
    return {
        "ls_net": ls_net,
        "rf": rf,
        "long_notional": long,
        "short_notional": short,
        "futures_notional": futures,
        "gross_exposure": long + short,
        "net_exposure": long - short,
        "borrowing": borrowing,
        "free_cash": free_cash,
        "margin_required": margin_required,
        "margin_actual": margin_actual,
        "cash_interest": cash_interest,
        "proceeds_interest": proceeds_interest,
        "short_margin_interest": short_margin_interest,
        "futures_margin_interest": futures_margin_interest,
        "financing_cost": financing_cost,
        "violation_spread_cost": violation_spread_cost,
        "borrow_fee": borrow_fee,
        "unborrowable_cost": unborrowable_cost,
        "futures_basis_roll_cost": futures_basis_roll_cost,
        "total_net": total_net,
        "margin_violation": violation,
        "resid_identity": 0.0,
        "resid_cash": free_cash - (1.0 - margin_actual),
        "resid_equity": 1.0 - (
            long + margin_short * short + margin_futures * futures
            + free_cash - borrowing
        ),
        "resid_margin_req": margin_actual - margin_required,
    }


def assert_close(actual, expected, label: str, atol=TOL) -> float:
    actual = np.asarray(actual, float)
    expected = np.asarray(expected, float)
    if actual.shape != expected.shape:
        raise RuntimeError(f"shape mismatch for {label}: {actual.shape} vs {expected.shape}")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise RuntimeError(f"non-finite value for {label}")
    delta = np.abs(actual - expected)
    finite = delta[np.isfinite(delta)]
    maximum = float(finite.max()) if len(finite) else 0.0
    if not np.allclose(actual, expected, atol=atol, rtol=0.0):
        raise RuntimeError(f"numeric mismatch for {label}: max_abs={maximum}")
    return maximum


def path(monthly: pd.DataFrame, spec: str) -> pd.DataFrame:
    out = monthly.loc[monthly["spec_id"].eq(spec)].sort_values("realized_month")
    if len(out) != EXPECTED_N:
        raise RuntimeError(f"incomplete saved monthly path: {spec}")
    return out


def parse_spec(spec: str) -> tuple[int, int, int]:
    pieces = spec.replace("inner", "").replace("outer", "").replace("reest", "").split("_")
    return tuple(int(piece) for piece in pieces)


def audit(outdir: Path) -> dict:
    outdir = Path(outdir)
    manifest_path = outdir / "window_layer_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("version") != "window-layer-v1"
            or manifest.get("git_commit") != EXPECTED_GIT_COMMIT
            or manifest.get("formal_window") != ["2015-02", "2025-12", EXPECTED_N]
            or manifest.get("primary_grid") != {
                "inner_windows": list(WINDOWS),
                "outer_windows": list(WINDOWS),
                "warmup": WARMUP,
                "reest": PRIMARY_REEST,
                "n_paths": 16,
            }
            or manifest.get("reest_sensitivity") != [3, 12]
            or {int(key): int(value) for key, value in
                manifest.get("inner_min_observations", {}).items()} != {
                    36: 24, 24: 24, 18: 18, 12: 12
                }
            or manifest.get("bootstrap") != {
                "n": NBOOT,
                "block": BLOCK,
                "seed": SEED,
                "probability_semantics": (
                    "two-sided sign-tail frequency of the paired block-bootstrap "
                    "distribution; not a centered-null bootstrap p-value"
                ),
                "bh_semantics": "auxiliary adjustment of sign-tail probabilities",
            }):
        raise RuntimeError("manifest experiment registry differs from preregistration")
    expected_fixed = {
        "inner_method": "inverse_volatility",
        "inner_cap": 0.60,
        "stock_weighting": "equal",
        "small_band": "1001-3000",
        "core_target_vol_daily_window": 126,
        "core_target_vol_annual": 0.12,
        "core_leverage_cap": 1.5,
        "core_beta_window_months": 36,
        "legs": LEGS,
        "trading_cost": 0.001,
        "capital_config": EXPECTED_CAPITAL_CONFIG,
        "rf_semantics": "daily Ken French RF compounded to realized natural month",
        "execution_clocks": dict(BOOK_EXECUTION_CLOCKS),
    }
    if manifest.get("fixed_parameters") != expected_fixed:
        raise RuntimeError("manifest fixed parameters differ from frozen values")
    if set(manifest.get("outputs", {})) != EXPECTED_OUTPUTS:
        raise RuntimeError("manifest output registry is incomplete or contains extras")
    for name, record in manifest["outputs"].items():
        file_path = outdir / name
        if not file_path.exists() or sha256(file_path) != record["sha256"]:
            raise RuntimeError(f"published output hash differs: {name}")
    inputs = manifest.get("inputs")
    if not isinstance(inputs, list):
        raise RuntimeError("manifest input registry is missing")
    relative_paths = [record.get("relative_path") for record in inputs]
    if (len(relative_paths) != len(EXPECTED_INPUTS)
            or relative_paths != list(EXPECTED_INPUTS)):
        raise RuntimeError("manifest input registry is not the exact frozen set")
    for record, relative_path in zip(inputs, EXPECTED_INPUTS):
        if record.get("role") != INPUT_ROLES[relative_path]:
            raise RuntimeError(f"manifest input role differs: {relative_path}")
        expected_path = resolve_input(relative_path)
        input_path = Path(record["path"])
        if input_path.resolve() != expected_path.resolve():
            raise RuntimeError(f"manifest input path differs: {relative_path}")
        if record.get("exists") is not True or not input_path.exists():
            raise RuntimeError(f"manifest input disappeared: {input_path}")
        stat = input_path.stat()
        if stat.st_size != record["size"] or stat.st_mtime_ns != record["mtime_ns"]:
            raise RuntimeError(f"manifest input metadata changed: {input_path}")
        if sha256(input_path) != record["sha256"]:
            raise RuntimeError(f"manifest input hash changed: {input_path}")
    input_by_relative = {record["relative_path"]: record for record in inputs}
    review_gate_path = Path(input_by_relative[
        "results/window_layer_20261204/code_review.json"
    ]["path"])
    try:
        review_gate = json.loads(review_gate_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("review gate recorded by the manifest is unreadable") from exc
    reviewed_hashes = review_gate.get("reviewed_sha256", {})
    reviewers = review_gate.get("reviewers")
    if (review_gate.get("status") != "approved"
            or review_gate.get("p0") != 0 or review_gate.get("p1") != 0
            or not isinstance(reviewers, list) or len(set(reviewers)) < 2
            or set(reviewed_hashes) != set(REVIEW_GATE_INPUTS)):
        raise RuntimeError("manifest review gate is invalid or incomplete")
    for relative_path in REVIEW_GATE_INPUTS:
        if input_by_relative[relative_path].get("sha256") != reviewed_hashes[relative_path]:
            raise RuntimeError(
                f"manifest input hash differs from review gate: {relative_path}"
            )
    environment = manifest.get("environment")
    if (not isinstance(environment, dict)
            or set(environment) != EXPECTED_ENVIRONMENT_FIELDS
            or environment.get("parquet_engine") != "pyarrow"
            or any(not str(value).strip() for value in environment.values())):
        raise RuntimeError("manifest environment record is incomplete")
    hard = manifest.get("hard_checks")
    if not isinstance(hard, dict) or set(hard) != EXPECTED_HARD_CHECK_FIELDS:
        raise RuntimeError("manifest hard-check registry differs from the frozen schema")
    if (hard["n_summary_paths"] != 48 or hard["n_primary_paths"] != 16
            or hard["n_formal_monthly_rows"] != 48 * EXPECTED_N
            or hard["all_margin_violations"] != 0
            or hard["review_gate_status"] != "approved"
            or hard["review_gate_input_count"] != len(REVIEW_GATE_INPUTS)
            or hard["manifest_input_count"] != len(EXPECTED_INPUTS)
            or hard["registered_book_count"] != len(BOOK_EXECUTION_CLOCKS)):
        raise RuntimeError("manifest hard-check counts or statuses are invalid")
    for field in (
        "warmup_exact_all", "noncore_returns_exact_across_inner",
        "noncore_holdings_exact_across_inner", "internal_variants_distinct_from_36",
    ):
        if hard[field] is not True:
            raise RuntimeError(f"manifest hard check failed: {field}")
    if (not np.isfinite(float(hard["baseline_sharpe"]))
            or abs(float(hard["baseline_sharpe"]) - 1.3662483821428273) > 1e-10
            or not 0.0 <= float(hard["max_ledger_abs_diff"]) <= 1e-12
            or not 0.0 <= float(hard["max_outer_weight_abs_diff"]) <= 1e-14
            or not 0.0 <= float(hard["max_pb_residual"]) < 1e-10):
        raise RuntimeError("manifest numeric hard checks violate frozen tolerances")
    config_path = next(
        Path(record["path"]) for record in manifest["inputs"]
        if Path(record["path"]).name == "p03_config_pb.json"
    )
    config_override = json.loads(config_path.read_text(encoding="utf-8"))
    for key, value in config_override.items():
        if EXPECTED_CAPITAL_CONFIG.get(key) != value:
            raise RuntimeError(f"frozen PB config override differs: {key}")

    summary = pd.read_csv(outdir / "window_layer_summary.csv", float_precision="round_trip")
    monthly = pd.read_csv(outdir / "window_layer_monthly.csv",
                          parse_dates=["formation_date", "realized_month"],
                          float_precision="round_trip")
    exposures_raw = pd.read_csv(outdir / "window_layer_exposures.csv",
                                parse_dates=["formation_date"],
                                float_precision="round_trip")
    diagnostics_raw = pd.read_csv(outdir / "window_layer_path_diagnostics.csv",
                                  parse_dates=["formation_date"],
                                  float_precision="round_trip")
    legs_raw = pd.read_csv(outdir / "window_layer_leg_returns.csv",
                           parse_dates=["formation_date"], float_precision="round_trip")
    saved_weights = pd.read_csv(outdir / "window_layer_outer_weights.csv",
                                parse_dates=["formation_date"], float_precision="round_trip")
    outer_risk_saved = pd.read_csv(
        outdir / "window_layer_outer_risk.csv",
        parse_dates=["decision_date", "estimation_start", "estimation_end"],
        float_precision="round_trip",
    )
    signals_raw = pd.read_csv(outdir / "window_layer_signal_weights.csv",
                              parse_dates=["formation_date"], float_precision="round_trip")
    component_returns = pd.read_csv(
        outdir / "window_layer_signal_component_returns.csv",
        parse_dates=["formation_date"], float_precision="round_trip",
    ).sort_values("formation_date").set_index("formation_date")[["m", "i", "h"]]
    core_signal_panel = pd.read_parquet(
        outdir / "window_layer_core_signal_panel.parquet"
    )
    core_stock_returns = pd.read_parquet(
        outdir / "window_layer_core_stock_returns.parquet"
    )
    core_market_daily = pd.read_csv(
        outdir / "window_layer_core_market_daily.csv", parse_dates=["date"],
        float_precision="round_trip",
    )
    core_daily_saved = pd.read_csv(
        outdir / "window_layer_core_daily.csv", parse_dates=["date"],
        float_precision="round_trip",
    )
    core_risk_saved = pd.read_csv(
        outdir / "window_layer_core_risk.csv", parse_dates=["formation_date"],
        float_precision="round_trip",
    )
    book_map = pd.read_csv(outdir / "window_layer_book_map.csv")
    book_months = pd.read_csv(
        outdir / "window_layer_book_months.csv",
        parse_dates=["formation_date"], float_precision="round_trip",
    )
    book_vectors = pd.read_parquet(outdir / "window_layer_book_vectors.parquet")
    book_vectors["formation_date"] = pd.to_datetime(book_vectors["formation_date"])
    book_lookup, month_lookup, vector_lookup = load_book_inputs(
        book_map, book_months, book_vectors
    )

    specs = {
        f"inner{i}_outer{o}_reest{r}" for r in REESTS for i in WINDOWS for o in WINDOWS
    }
    if summary.columns.duplicated().any() or set(summary.columns) != EXPECTED_SUMMARY_COLUMNS:
        raise RuntimeError("summary schema differs from the exact registered schema")
    if len(summary) != 48 or set(summary["spec_id"]) != specs or summary["spec_id"].duplicated().any():
        raise RuntimeError("saved 48-path registry is invalid")
    saved_max_pb = float(np.abs(summary[[
        "max_abs_resid_identity", "max_abs_resid_cash", "max_abs_resid_equity",
    ]].to_numpy(float)).max())
    assert_close([hard["max_pb_residual"]], [saved_max_pb],
                 "manifest max PB residual")
    if (set(outer_risk_saved['spec_id']) != specs
            or outer_risk_saved.duplicated(['spec_id', 'decision_date', 'leg']).any()):
        raise RuntimeError('outer-risk registry contains missing, unknown, or duplicate rows')
    for frame, label in ((monthly, "monthly"), (exposures_raw, "exposures"),
                         (diagnostics_raw, "path diagnostics"),
                         (saved_weights, "outer weights")):
        if len(frame) != 48 * EXPECTED_N:
            raise RuntimeError(f"{label} does not contain 48 x 131 rows")
        if frame.duplicated(["spec_id", "formation_date"]).any():
            raise RuntimeError(f"{label} contains duplicate path/month rows")

    if (set(legs_raw["inner_window"]) != set(WINDOWS)
            or set(signals_raw["inner_window"]) != set(WINDOWS)):
        raise RuntimeError("leg or signal files contain missing or unknown inner windows")
    component_periods = component_returns.index.to_period("M")
    if (component_returns.index.has_duplicates
            or not component_periods.equals(pd.period_range(
                component_periods[0], component_periods[-1], freq="M"
            ))):
        raise RuntimeError("component-return calendar is not consecutive natural months")
    signal_by_date, signal_dates, _ = load_core_signal_panel(core_signal_panel)
    if not component_returns.index.isin(signal_dates).all():
        raise RuntimeError("Core component-return timestamps are absent from the signal calendar")
    if (set(core_market_daily.columns) != {"date", "mktrf"}
            or core_market_daily["date"].duplicated().any()
            or not core_market_daily["date"].is_monotonic_increasing
            or not np.isfinite(core_market_daily["mktrf"].to_numpy(float)).all()):
        raise RuntimeError("Core daily market input is invalid")
    trading_calendar = pd.DatetimeIndex(core_market_daily["date"])
    if not signal_dates.isin(trading_calendar).all():
        raise RuntimeError("Core signal dates are absent from the trading calendar")
    market_daily = pd.Series(
        core_market_daily["mktrf"].to_numpy(float), index=trading_calendar
    )
    return_by_date = load_core_stock_returns(core_stock_returns)
    validate_core_daily_diagnostics(core_daily_saved)
    validate_core_risk_diagnostics(core_risk_saved)

    natural_books = {}
    for book_id in sorted(set(book_lookup.values())):
        dates = pd.DatetimeIndex(sorted(
            date for candidate, date in month_lookup if candidate == book_id
        ))
        unit_weights = pd.DataFrame({"sleeve": 1.0}, index=dates)
        natural_books[book_id] = replay_books(
            unit_weights, {"sleeve": book_id}, month_lookup, vector_lookup,
            cost=manifest["fixed_parameters"]["trading_cost"],
        )

    legs_by_inner = {}
    signals_by_inner = {}
    noncore_reference = None
    for inner in WINDOWS:
        saved_legs = legs_raw.loc[legs_raw["inner_window"].eq(inner)].sort_values(
            "formation_date"
        ).set_index("formation_date")[LEGS]
        independent_legs = pd.DataFrame({
            leg: natural_books[book_lookup[(inner, leg)]]["net"] for leg in LEGS
        }).loc[lambda frame: frame.index.to_period("M") >= pd.Period("2010-01")].dropna()
        periods = independent_legs.index.to_period("M")
        if (independent_legs.index.has_duplicates or independent_legs.isna().any().any()
                or not periods.equals(pd.period_range("2010-01", periods[-1], freq="M"))):
            raise RuntimeError(f"invalid independently reconstructed legs for inner={inner}")
        if not saved_legs.index.equals(independent_legs.index):
            raise RuntimeError(f"saved leg-return timestamps differ for inner={inner}")
        assert_close(saved_legs, independent_legs, f"book-rebuilt legs inner={inner}")
        if noncore_reference is None:
            noncore_reference = independent_legs[LEGS[1:]]
        else:
            assert_close(independent_legs[LEGS[1:]], noncore_reference,
                         f"noncore legs inner={inner}", atol=0.0)
        legs_by_inner[inner] = independent_legs
        signal = signals_raw.loc[signals_raw["inner_window"].eq(inner)].sort_values(
            "formation_date"
        ).set_index("formation_date")[["m", "i", "h"]]
        signal_periods = signal.index.to_period("M")
        if signal.index.has_duplicates or not signal_periods.equals(
            pd.period_range(signal_periods[0], signal_periods[-1], freq="M")
        ) or not signal.index.equals(signal_dates):
            raise RuntimeError(f"invalid signal-weight calendar for inner={inner}")
        # Formation timestamps are trading month-ends, so Period alignment is required.
        formal_signal = signal.loc[signal.index.to_period("M").isin(EXPECTED_FORMATION)]
        if len(formal_signal) != EXPECTED_N or not np.isfinite(formal_signal).all().all():
            raise RuntimeError(f"formal signal weights invalid for inner={inner}")
        expected_signal = capped_signal_weights(component_returns, inner).reindex(signal.index)
        assert_frame_with_nan(signal, expected_signal, f"signal weights inner={inner}", atol=1e-14)
        metadata = signals_raw.loc[signals_raw["inner_window"].eq(inner), "inner_min_obs"]
        if not metadata.eq(min(24, inner)).all():
            raise RuntimeError(f"inner minimum-observation metadata differs for inner={inner}")
        signals_by_inner[inner] = signal
    for left_position, left in enumerate(WINDOWS):
        for right in WINDOWS[left_position + 1:]:
            if legs_by_inner[left]["core"].equals(legs_by_inner[right]["core"]):
                raise RuntimeError(f"core legs unexpectedly identical: {left}/{right}")
            if signals_by_inner[left].equals(signals_by_inner[right]):
                raise RuntimeError(f"signal weights unexpectedly identical: {left}/{right}")

    targets_by_inner = {
        inner: reconstruct_core_targets(signal_by_date, signals_by_inner[inner])
        for inner in WINDOWS
    }
    expected_return_keys = expected_core_return_keys(
        targets_by_inner, signal_dates, trading_calendar
    )
    validate_core_return_coverage(return_by_date, expected_return_keys)
    max_core_propagation = 0.0
    for inner in WINDOWS:
        raw_book = reconstruct_raw_core_book(
            targets_by_inner[inner], signal_by_date, signal_dates,
            trading_calendar, return_by_date
        )
        max_core_propagation = max(max_core_propagation, assert_reconstructed_book(
            f"raw_core_{inner}", raw_book, month_lookup, vector_lookup, atol=1e-12
        ))
        raw_gross = natural_book_returns(raw_book)
        daily_core = reconstruct_core_daily(
            targets_by_inner[inner], signal_dates, trading_calendar, return_by_date
        )
        saved_daily = core_daily_saved.loc[
            core_daily_saved["inner_window"].eq(inner)
        ].sort_values("date").set_index("date")["core_daily_return"]
        if not saved_daily.index.equals(daily_core.index):
            raise RuntimeError(f"Core daily-return calendar differs for inner={inner}")
        max_core_propagation = max(max_core_propagation, assert_close(
            saved_daily, daily_core, f"Core daily returns inner={inner}", atol=1e-14
        ))
        risk = reconstruct_core_risk(
            raw_gross, daily_core, signal_dates, trading_calendar, market_daily
        )
        saved_core_risk = core_risk_saved.loc[
            core_risk_saved["inner_window"].eq(inner)
        ].sort_values("formation_date").set_index("formation_date")[risk.columns]
        max_core_propagation = max(max_core_propagation, assert_frame_with_nan(
            saved_core_risk, risk, f"Core risk chain inner={inner}", atol=1e-13
        ))
        final_book = scale_raw_core_book(raw_book, risk)
        max_core_propagation = max(max_core_propagation, assert_reconstructed_book(
            f"core_{inner}", final_book, month_lookup, vector_lookup, atol=1e-12
        ))

    cfg = manifest["fixed_parameters"]["capital_config"]
    reference_rf = None
    weight_cache = {}
    max_accounting = max_stat = max_weight = max_risk = max_summary = 0.0
    for spec in sorted(specs):
        inner, outer, reest = parse_spec(spec)
        frame = path(monthly, spec)
        formation = pd.PeriodIndex(frame["formation_date"], freq="M")
        realized = pd.PeriodIndex(frame["realized_month"], freq="M")
        if (not formation.equals(EXPECTED_FORMATION)
                or not realized.equals(EXPECTED_REALIZED)
                or not (formation + 1).equals(realized)):
            raise RuntimeError(f"month mapping is invalid for {spec}")
        rf = frame["rf"].to_numpy(float)
        if reference_rf is None:
            reference_rf = rf
        elif not np.array_equal(rf, reference_rf):
            raise RuntimeError(f"RF differs for {spec}")

        weights = allocate(legs_by_inner[inner], outer, reest)
        weight_cache[(inner, outer, reest)] = weights
        expected_w = saved_weights.loc[saved_weights["spec_id"].eq(spec)].sort_values(
            "formation_date"
        )
        if (len(expected_w) != EXPECTED_N
                or not pd.PeriodIndex(expected_w["formation_date"], freq="M").equals(
                    EXPECTED_FORMATION
                )):
            raise RuntimeError(f"outer-weight coverage invalid for {spec}")
        expected_w = expected_w.set_index("formation_date")[LEGS]
        got_w = weights.loc[weights.index.to_period("M").isin(EXPECTED_FORMATION)]
        if len(got_w) != EXPECTED_N:
            raise RuntimeError(f"reconstructed outer weights incomplete for {spec}")
        max_weight = max(max_weight, assert_close(
            got_w, expected_w, f"outer weights {spec}", atol=1e-14
        ))
        independent_path = replay_books(
            weights,
            {leg: book_lookup[(inner, leg)] for leg in LEGS},
            month_lookup,
            vector_lookup,
            cost=manifest["fixed_parameters"]["trading_cost"],
        ).reindex(got_w.index)
        if independent_path.isna().any().any():
            raise RuntimeError(f"independent book replay is incomplete for {spec}")
        independent_exposure = independent_path.rename(columns={"net": "ls_net"})[[
            "ls_net", "long_notional", "short_notional", "futures_notional"
        ]].reset_index(drop=True)
        independent_exposure["gross_exposure"] = (
            independent_exposure["long_notional"] + independent_exposure["short_notional"]
        )
        independent_exposure["net_exposure"] = (
            independent_exposure["long_notional"] - independent_exposure["short_notional"]
        )
        core_prefix = "core_sleeve_"
        core_suffix = "_before_cross_leg_netting"
        independent_exposure[f"{core_prefix}long_notional{core_suffix}"] = (
            independent_path["core_long_notional"].to_numpy(float)
        )
        independent_exposure[f"{core_prefix}short_notional{core_suffix}"] = (
            independent_path["core_short_notional"].to_numpy(float)
        )
        independent_exposure[f"{core_prefix}futures_notional{core_suffix}"] = (
            independent_path["core_futures_notional"].to_numpy(float)
        )
        independent_exposure[f"{core_prefix}gross_exposure{core_suffix}"] = (
            independent_exposure[f"{core_prefix}long_notional{core_suffix}"]
            + independent_exposure[f"{core_prefix}short_notional{core_suffix}"]
        )
        independent_exposure[f"{core_prefix}net_exposure{core_suffix}"] = (
            independent_exposure[f"{core_prefix}long_notional{core_suffix}"]
            - independent_exposure[f"{core_prefix}short_notional{core_suffix}"]
        )

        exposure = exposures_raw.loc[exposures_raw["spec_id"].eq(spec)].sort_values(
            "formation_date"
        ).reset_index(drop=True)
        diagnostics = diagnostics_raw.loc[
            diagnostics_raw["spec_id"].eq(spec)
        ].sort_values("formation_date").reset_index(drop=True)
        if not np.array_equal(exposure["formation_date"], frame["formation_date"]):
            raise RuntimeError(f"exposure calendar differs for {spec}")
        if not np.array_equal(diagnostics["formation_date"], frame["formation_date"]):
            raise RuntimeError(f"diagnostic calendar differs for {spec}")
        for column in independent_exposure:
            if column in exposure:
                max_accounting = max(max_accounting, assert_close(
                    exposure[column], independent_exposure[column],
                    f"book-rebuilt exposure {spec}.{column}",
                ))
            max_accounting = max(max_accounting, assert_close(
                frame[column], independent_exposure[column],
                f"book-rebuilt ledger exposure {spec}.{column}",
            ))

        reconstructed = pd.DataFrame([
            ledger_month(independent_exposure.iloc[k], rf[k], cfg)
            for k in range(EXPECTED_N)
        ])
        for column in reconstructed:
            if column == "margin_violation":
                got_bool = strict_bool(frame[column], f'monthly {spec}.{column}')
                if not np.array_equal(got_bool, reconstructed[column].to_numpy(bool)):
                    raise RuntimeError(f"margin flag differs for {spec}")
            else:
                max_accounting = max(max_accounting, assert_close(
                    frame[column], reconstructed[column], f"PB rebuild {spec}.{column}",
                    atol=1e-13,
                ))
        assert_close(frame["excess_total"], frame["total_net"] - frame["rf"],
                     f"excess total {spec}", atol=1e-14)
        assert_close(frame["excess_ls"], frame["ls_net"] - frame["rf"],
                     f"excess LS {spec}", atol=1e-14)
        assert_close(frame["nav_total"], (1.0 + frame["total_net"]).cumprod(),
                     f"NAV total {spec}", atol=1e-12)
        assert_close(frame["nav_ls"], (1.0 + frame["ls_net"]).cumprod(),
                     f"NAV LS {spec}", atol=1e-12)

        weighted_leg_net = legs_by_inner[inner].mul(weights).sum(
            axis=1, min_count=len(LEGS)
        ).loc[got_w.index]
        assert_close(diagnostics["weighted_standalone_leg_net"], weighted_leg_net,
                     f"weighted leg net {spec}")
        independent_core_turnover = natural_books[book_lookup[(inner, "core")]][
            "turnover"
        ].reindex(got_w.index)
        for column, expected in (
            ("portfolio_net", independent_path["net"]),
            ("portfolio_trading_cost", independent_path["cost"]),
            ("portfolio_turnover", independent_path["turnover"]),
            ("core_turnover", independent_core_turnover),
            ("cross_leg_netting_and_carry_bridge", independent_path["net"] - weighted_leg_net),
        ):
            assert_close(diagnostics[column], expected, f"book-rebuilt diagnostic {spec}.{column}")

        got_risk = risk_rows(legs_by_inner[inner], weights, outer, reest).sort_values(
            ["decision_date", "leg"]
        ).reset_index(drop=True)
        expected_risk = select_saved_outer_risk(outer_risk_saved, spec)
        if len(got_risk) != len(expected_risk):
            raise RuntimeError(f"outer-risk coverage invalid for {spec}")
        expected_outer_meta = {
            "spec_id": spec,
            "analysis_tier": (
                "primary" if reest == PRIMARY_REEST else "reest_sensitivity"
            ),
            "inner_window": inner,
            "outer_window": outer,
            "warmup": WARMUP,
            "reest": reest,
        }
        for column, expected_value in expected_outer_meta.items():
            if not expected_risk[column].eq(expected_value).all():
                raise RuntimeError(f"outer-risk metadata mismatch for {spec}.{column}")
        for date_column in ("decision_date", "estimation_start", "estimation_end"):
            if not np.array_equal(got_risk[date_column], expected_risk[date_column]):
                raise RuntimeError(f"risk date mismatch for {spec}.{date_column}")
        expected_formal_flag = expected_risk["decision_date"].dt.to_period("M").isin(
            EXPECTED_FORMATION
        )
        saved_formal_flag = strict_bool(
            expected_risk['is_formal_window'], f'outer risk {spec}.is_formal_window'
        )
        if not np.array_equal(saved_formal_flag, expected_formal_flag):
            raise RuntimeError(f"risk formal-window flag mismatch for {spec}")
        if not np.array_equal(got_risk["leg"], expected_risk["leg"]):
            raise RuntimeError(f"risk leg mismatch for {spec}")
        for column in ("n_obs", "estimated_vol_monthly", "weight", "risk_contribution"):
            max_risk = max(max_risk, assert_close(
                got_risk[column], expected_risk[column], f"risk {spec}.{column}"
            ))

        row = summary.loc[summary["spec_id"].eq(spec)].iloc[0]
        expected_meta = {
            "analysis_tier": "primary" if reest == PRIMARY_REEST else "reest_sensitivity",
            "inner_window": inner,
            "outer_window": outer,
            "warmup": WARMUP,
            "reest": reest,
            "inner_min_obs": min(24, inner),
        }
        for key, value in expected_meta.items():
            if row[key] != value:
                raise RuntimeError(f"summary metadata differs for {spec}.{key}")
        for key, value in stats(frame["total_net"], frame["rf"]).items():
            max_stat = max(max_stat, assert_close([row[key]], [value], f"{spec}.{key}"))
        for column in (
            "long_notional", "short_notional", "futures_notional", "gross_exposure",
            "net_exposure", "borrowing", "free_cash", "margin_required", "margin_actual",
            "core_sleeve_long_notional_before_cross_leg_netting",
            "core_sleeve_short_notional_before_cross_leg_netting",
            "core_sleeve_futures_notional_before_cross_leg_netting",
            "core_sleeve_gross_exposure_before_cross_leg_netting",
            "core_sleeve_net_exposure_before_cross_leg_netting",
        ):
            max_summary = max(max_summary, assert_close(
                [row[f"mean_{column}"]], [frame[column].mean()], f"summary {spec}.{column}"
            ))
        flow_columns = (
            "cash_interest", "proceeds_interest", "short_margin_interest",
            "futures_margin_interest", "financing_cost", "violation_spread_cost",
            "borrow_fee", "unborrowable_cost", "futures_basis_roll_cost",
        )
        for column in flow_columns:
            max_summary = max(max_summary, assert_close(
                [row[f"annualized_mean_{column}"]], [12.0 * frame[column].mean()],
                f"summary {spec}.{column}",
            ))
        total_cost = frame[[
            "financing_cost", "violation_spread_cost", "borrow_fee",
            "unborrowable_cost", "futures_basis_roll_cost",
        ]].sum(axis=1)
        assert_close([row["annualized_mean_total_capital_cost"]],
                     [12.0 * total_cost.mean()], f"summary total cost {spec}")
        for leg in LEGS:
            values = expected_w[leg]
            for suffix, value in (
                ("mean", values.mean()), ("std", values.std(ddof=1)),
                ("min", values.min()), ("max", values.max()),
            ):
                max_summary = max(max_summary, assert_close(
                    [row[f"weight_{leg}_{suffix}"]], [value],
                    f"summary weight {spec}.{leg}.{suffix}",
                ))
        formal_risk = expected_risk.loc[
            expected_risk["decision_date"].dt.to_period("M").isin(EXPECTED_FORMATION)
        ]
        assert_close([row["core_risk_contribution_mean"]], [
            formal_risk.loc[formal_risk["leg"].eq("core"), "risk_contribution"].mean()
        ], f"summary core RC {spec}")
        assert_close([row["core_estimated_vol_mean"]], [
            formal_risk.loc[formal_risk["leg"].eq("core"), "estimated_vol_monthly"].mean()
        ], f"summary core vol {spec}")
        signal = signals_by_inner[inner]
        formal_dates = got_w.index
        signal_turnover = signal.diff().abs().sum(axis=1).mul(0.5).reindex(formal_dates)
        signal_hhi = signal.pow(2).sum(axis=1).reindex(formal_dates)
        outer_turnover = weights.diff().abs().sum(axis=1).mul(0.5).reindex(formal_dates)
        assert_close(diagnostics["outer_weight_turnover"], outer_turnover,
                     f"diagnostic outer turnover {spec}")
        assert_close(diagnostics["signal_weight_turnover"], signal_turnover,
                     f"diagnostic signal turnover {spec}")
        assert_close(diagnostics["signal_weight_hhi"], signal_hhi,
                     f"diagnostic signal HHI {spec}")
        comparisons = {
            "portfolio_turnover_mean": diagnostics["portfolio_turnover"].mean(),
            "portfolio_trading_cost_annualized": 12.0 * diagnostics["portfolio_trading_cost"].mean(),
            "core_turnover_mean": diagnostics["core_turnover"].mean(),
            "outer_weight_turnover_mean": outer_turnover.mean(),
            "signal_weight_turnover_mean": signal_turnover.mean(),
            "signal_weight_hhi_mean": signal_hhi.mean(),
        }
        for key, value in comparisons.items():
            max_summary = max(max_summary, assert_close([row[key]], [value], f"summary {spec}.{key}"))
        assert_close([row["margin_violations"]],
                     [strict_bool(frame['margin_violation'],
                                  f'summary {spec}.margin_violation').sum()],
                     f"summary margin {spec}")
        for residual in ("resid_identity", "resid_cash", "resid_equity"):
            assert_close(
                [row[f"max_abs_{residual}"]],
                [frame[residual].abs().max()],
                f"summary residual {spec}.{residual}",
            )

    for row in summary.itertuples(index=False):
        baseline_weight = summary.loc[
            summary["inner_window"].eq(36) & summary["outer_window"].eq(36)
            & summary["reest"].eq(row.reest), "weight_core_mean"
        ].iloc[0]
        assert_close([row.delta_weight_core_mean_vs_36_36_same_reest],
                     [row.weight_core_mean - baseline_weight],
                     f"core weight delta {row.spec_id}")

    frozen_path = next(Path(record["path"]) for record in manifest["inputs"]
                       if str(record["path"]).replace("\\", "/").endswith(
                           "p03_pb/p03_ledger_monthly.csv"))
    frozen = pd.read_csv(frozen_path, parse_dates=["formation_date", "realized_month"],
                         float_precision="round_trip")
    frozen = frozen.loc[frozen["realized_month"].dt.to_period("M").isin(
        EXPECTED_REALIZED
    )].sort_values("realized_month").reset_index(drop=True)
    baseline = path(monthly, "inner36_outer36_reest6").reset_index(drop=True)
    missing = [column for column in frozen if column not in baseline]
    if missing:
        raise RuntimeError(f"baseline output lacks frozen PB fields: {missing}")
    max_frozen = 0.0
    for column in frozen:
        if column in {"formation_date", "realized_month"}:
            if not np.array_equal(frozen[column], baseline[column]):
                raise RuntimeError(f"frozen baseline date mismatch: {column}")
        elif column == "margin_violation":
            if not np.array_equal(
                    strict_bool(frozen[column], 'frozen margin_violation'),
                    strict_bool(baseline[column], 'baseline margin_violation')):
                raise RuntimeError("frozen baseline margin flag mismatch")
        else:
            max_frozen = max(max_frozen, assert_close(
                baseline[column], frozen[column], f"frozen baseline {column}"
            ))
    assert_close([hard["max_ledger_abs_diff"]], [max_frozen],
                 "manifest frozen-ledger maximum")
    assert_close(
        [hard["baseline_sharpe"]],
        [sharpe(baseline["total_net"] - baseline["rf"])],
        "manifest baseline Sharpe",
    )
    frozen_weights_path = next(Path(record["path"]) for record in manifest["inputs"]
                               if Path(record["path"]).name == "core_window_outer_weights.csv")
    frozen_weights = pd.read_csv(frozen_weights_path, parse_dates=["formation_date"],
                                 float_precision="round_trip")
    frozen_weights = frozen_weights.loc[
        frozen_weights["variant"].eq("iv36_prod")
        & frozen_weights["outer_mode"].eq("adaptive_outer")
        & frozen_weights["formation_date"].dt.to_period("M").isin(EXPECTED_FORMATION)
    ].sort_values("formation_date")[LEGS]
    frozen_weight_dates = pd.read_csv(
        frozen_weights_path, parse_dates=["formation_date"]
    )
    frozen_weight_dates = frozen_weight_dates.loc[
        frozen_weight_dates["variant"].eq("iv36_prod")
        & frozen_weight_dates["outer_mode"].eq("adaptive_outer")
        & frozen_weight_dates["formation_date"].dt.to_period("M").isin(EXPECTED_FORMATION)
    ].sort_values("formation_date")["formation_date"]
    if not pd.PeriodIndex(frozen_weight_dates, freq="M").equals(EXPECTED_FORMATION):
        raise RuntimeError("frozen outer-weight dates are incomplete")
    baseline_weights = saved_weights.loc[
        saved_weights["spec_id"].eq("inner36_outer36_reest6")
    ].sort_values("formation_date")[LEGS]
    frozen_weight_diff = assert_close(
        baseline_weights, frozen_weights, "frozen outer weights", atol=1e-14
    )
    assert_close([hard["max_outer_weight_abs_diff"]], [frozen_weight_diff],
                 "manifest frozen-weight maximum", atol=1e-14)

    expected_main = set()
    base = "inner36_outer36_reest6"
    for inner in WINDOWS:
        for outer in WINDOWS:
            candidate = f"inner{inner}_outer{outer}_reest6"
            if (inner, outer) != (36, 36):
                expected_main.add(("all_grid_vs_36_36", candidate, base))
    for inner in WINDOWS[1:]:
        expected_main.add(("inner_only", f"inner{inner}_outer36_reest6", base))
    for outer in WINDOWS[1:]:
        expected_main.add(("outer_only", f"inner36_outer{outer}_reest6", base))
    for window in WINDOWS[1:]:
        expected_main.add(("matched_diagonal", f"inner{window}_outer{window}_reest6", base))
    for inner in WINDOWS:
        reference = f"inner{inner}_outer36_reest6"
        for outer in WINDOWS[1:]:
            expected_main.add(("outer_conditional_on_inner",
                               f"inner{inner}_outer{outer}_reest6", reference))
    for outer in WINDOWS:
        reference = f"inner36_outer{outer}_reest6"
        for inner in WINDOWS[1:]:
            expected_main.add(("inner_conditional_on_outer",
                               f"inner{inner}_outer{outer}_reest6", reference))
    expected_reest = {
        (f"reest_{reest}_vs_6", f"inner{i}_outer{o}_reest{reest}",
         f"inner{i}_outer{o}_reest6")
        for reest in (3, 12) for i in WINDOWS for o in WINDOWS
    }
    max_inference = 0.0
    for filename, expected_registry, bh_column in (
        ("window_layer_main_inference.csv", expected_main,
         "bh_adjusted_sign_tail_probability_within_family"),
        ("window_layer_reest_sensitivity.csv", expected_reest,
         "bh_adjusted_sign_tail_probability_within_reest"),
    ):
        inference = pd.read_csv(outdir / filename, float_precision="round_trip")
        registry = set(zip(inference["family"], inference["candidate"], inference["reference"]))
        if registry != expected_registry or len(inference) != len(expected_registry):
            raise RuntimeError(f"comparison registry is invalid: {filename}")
        for row in inference.itertuples(index=False):
            candidate = path(monthly, row.candidate)
            reference = path(monthly, row.reference)
            got = {**block_bootstrap(candidate, reference), **stability(candidate, reference)}
            for key, value in got.items():
                if isinstance(value, (bool, np.bool_)):
                    saved_boolean = strict_bool(
                        [getattr(row, key)], f"{filename}.{row.candidate}.{key}"
                    )[0]
                    if saved_boolean != bool(value):
                        raise RuntimeError(f"boolean inference mismatch: {filename}.{key}")
                else:
                    max_inference = max(max_inference, assert_close(
                        [getattr(row, key)], [value], f"{filename}.{row.candidate}.{key}"
                    ))
            if row.nboot != NBOOT or row.block != BLOCK:
                raise RuntimeError(f"bootstrap metadata mismatch: {filename}")
        for family, group in inference.groupby("family", sort=False):
            expected_bh = bh(group["d_sharpe_sign_tail_probability"])
            assert_close(group[bh_column], expected_bh, f"BH {filename}.{family}")

    interactions = pd.read_csv(outdir / "window_layer_interactions.csv",
                               float_precision="round_trip")
    if (len(interactions) != 9 or interactions.duplicated(
            ["inner_window", "outer_window"]
        ).any() or set(zip(interactions["inner_window"], interactions["outer_window"])) != {
            (i, o) for i in WINDOWS[1:] for o in WINDOWS[1:]
        }):
        raise RuntimeError("interaction registry is invalid")
    interaction_sign_tails = []
    for row in interactions.itertuples(index=False):
        frames = [
            path(monthly, f"inner{row.inner_window}_outer{row.outer_window}_reest6"),
            path(monthly, f"inner{row.inner_window}_outer36_reest6"),
            path(monthly, f"inner36_outer{row.outer_window}_reest6"),
            path(monthly, base),
        ]
        excess = [(f["total_net"] - f["rf"]).to_numpy(float) for f in frames]
        net = [f["total_net"].to_numpy(float) for f in frames]
        point_s = sharpe(excess[0]) - sharpe(excess[1]) - sharpe(excess[2]) + sharpe(excess[3])
        point_c = cagr(net[0]) - cagr(net[1]) - cagr(net[2]) + cagr(net[3])
        rng = np.random.default_rng(SEED)
        boot_s, boot_c = np.empty(NBOOT), np.empty(NBOOT)
        starts = np.arange(EXPECTED_N - BLOCK + 1)
        nblocks = int(np.ceil(EXPECTED_N / BLOCK))
        for b in range(NBOOT):
            idx = np.concatenate([
                np.arange(start, start + BLOCK)
                for start in rng.choice(starts, nblocks, replace=True)
            ])[:EXPECTED_N]
            boot_s[b] = (sharpe(excess[0][idx]) - sharpe(excess[1][idx])
                         - sharpe(excess[2][idx]) + sharpe(excess[3][idx]))
            boot_c[b] = (cagr(net[0][idx]) - cagr(net[1][idx])
                         - cagr(net[2][idx]) + cagr(net[3][idx]))
        finite = boot_s[np.isfinite(boot_s)]
        sign_tail = (
            min(1.0, 2.0 * min((finite <= 0).mean(), (finite >= 0).mean()))
            if len(finite) else np.nan
        )
        interaction_sign_tails.append(sign_tail)
        values = {
            "did_sharpe": point_s,
            "did_sharpe_ci_lo": np.nanpercentile(boot_s, 2.5),
            "did_sharpe_ci_hi": np.nanpercentile(boot_s, 97.5),
            "did_sharpe_sign_tail_probability": sign_tail,
            "did_cagr": point_c,
            "did_cagr_ci_lo": np.nanpercentile(boot_c, 2.5),
            "did_cagr_ci_hi": np.nanpercentile(boot_c, 97.5),
        }
        for key, value in values.items():
            assert_close([getattr(row, key)], [value], f"interaction {row.inner_window}/{row.outer_window}.{key}")
        weight_did = (
            weight_cache[(row.inner_window, row.outer_window, 6)]["core"]
            - weight_cache[(row.inner_window, 36, 6)]["core"]
            - weight_cache[(36, row.outer_window, 6)]["core"]
            + weight_cache[(36, 36, 6)]["core"]
        )
        weight_did = weight_did.loc[
            weight_did.index.to_period("M").isin(EXPECTED_FORMATION)
        ]
        assert_close([row.core_weight_did_mean], [weight_did.mean()],
                     f"interaction core weight mean {row.inner_window}/{row.outer_window}")
        assert_close([row.core_weight_did_std], [weight_did.std(ddof=1)],
                     f"interaction core weight std {row.inner_window}/{row.outer_window}")
        if row.nboot != NBOOT or row.block != BLOCK:
            raise RuntimeError("interaction bootstrap metadata mismatch")
    assert_close(interactions["bh_adjusted_sign_tail_probability_interactions"],
                 bh(interaction_sign_tails), "interaction BH")

    annual = pd.read_csv(outdir / "window_layer_annual_direction.csv")
    rolling = pd.read_csv(outdir / "window_layer_rolling36_direction.csv",
                          parse_dates=["window_start", "window_end"])
    if len(annual) != 15 * 11 or len(rolling) != 15 * (EXPECTED_N - 36 + 1):
        raise RuntimeError("annual or rolling direction table has wrong row count")
    challenge_cells = {(i, o) for i in WINDOWS for o in WINDOWS if (i, o) != (36, 36)}
    if (set(zip(annual["inner_window"], annual["outer_window"])) != challenge_cells
            or annual.duplicated(["inner_window", "outer_window", "year"]).any()):
        raise RuntimeError("annual direction registry is invalid")
    if (set(zip(rolling["inner_window"], rolling["outer_window"])) != challenge_cells
            or rolling.duplicated(["inner_window", "outer_window", "window_start"]).any()):
        raise RuntimeError("rolling direction registry is invalid")
    baseline = path(monthly, base)
    b_ex = (baseline["total_net"] - baseline["rf"]).to_numpy(float)
    months = pd.DatetimeIndex(baseline["realized_month"])
    for row in annual.itertuples(index=False):
        candidate = path(monthly, f"inner{row.inner_window}_outer{row.outer_window}_reest6")
        c_ex = (candidate["total_net"] - candidate["rf"]).to_numpy(float)
        loc = np.flatnonzero(months.year == row.year)
        if row.n_months != len(loc):
            raise RuntimeError("annual direction n_months mismatch")
        assert_close([row.delta_sharpe], [sharpe(c_ex[loc]) - sharpe(b_ex[loc])],
                     f"annual direction {row.inner_window}/{row.outer_window}/{row.year}")
        assert_close([row.annualized_mean_excess_difference],
                     [12.0 * (c_ex[loc] - b_ex[loc]).mean()],
                     f"annual mean difference {row.inner_window}/{row.outer_window}/{row.year}")
    for row in rolling.itertuples(index=False):
        candidate = path(monthly, f"inner{row.inner_window}_outer{row.outer_window}_reest6")
        c_ex = (candidate["total_net"] - candidate["rf"]).to_numpy(float)
        start = int(np.flatnonzero(months == row.window_start)[0])
        stop = start + 36
        if months[stop - 1] != row.window_end:
            raise RuntimeError("rolling direction window labels are wrong")
        assert_close([row.delta_sharpe], [sharpe(c_ex[start:stop]) - sharpe(b_ex[start:stop])],
                     f"rolling direction {row.inner_window}/{row.outer_window}/{row.window_start}")
        assert_close([row.annualized_mean_excess_difference],
                     [12.0 * (c_ex[start:stop] - b_ex[start:stop]).mean()],
                     f"rolling mean difference {row.inner_window}/{row.outer_window}/{row.window_start}")

    warmup = pd.read_csv(outdir / "window_layer_warmup_invariance.csv")
    expected_warmup = {(i, o, w) for i in WINDOWS for o in WINDOWS
                       for w in (12, 18, 24, 36, 60)}
    if (len(warmup) != len(expected_warmup)
            or set(zip(warmup["inner_window"], warmup["outer_window"], warmup["warmup"]))
            != expected_warmup):
        raise RuntimeError("warmup-invariance registry is invalid")
    for row in warmup.itertuples(index=False):
        reference = weight_cache[(row.inner_window, row.outer_window, 6)]
        candidate = allocate(
            legs_by_inner[row.inner_window], row.outer_window, 6,
            warmup=row.warmup, allow_partial_history=True,
        )
        dates = reference.index[reference.index.to_period("M").isin(EXPECTED_FORMATION)]
        difference = float(np.max(np.abs(
            candidate.reindex(dates).to_numpy(float) - reference.reindex(dates).to_numpy(float)
        )))
        assert_close([row.max_abs_diff_formal], [difference],
                     f"warmup invariance {row.inner_window}/{row.outer_window}/{row.warmup}")
        saved_exact = strict_bool(
            [row.exact_equal_formal],
            f'warmup {row.inner_window}/{row.outer_window}/{row.warmup}.exact_equal_formal',
        )[0]
        if saved_exact != bool(np.array_equal(
                candidate.reindex(dates).to_numpy(), reference.reindex(dates).to_numpy())):
            raise RuntimeError("warmup exact-equality flag mismatch")

    checks = {
        "status": "passed",
        "manifest_sha256": sha256(manifest_path),
        "n_paths": 48,
        "n_primary_paths": 16,
        "n_months_per_path": EXPECTED_N,
        "max_accounting_identity_abs": max_accounting,
        "max_performance_stat_abs": max_stat,
        "max_summary_abs": max_summary,
        "max_outer_weight_abs": max_weight,
        "max_outer_risk_abs": max_risk,
        "max_core_propagation_abs": max_core_propagation,
        "max_frozen_baseline_abs": max_frozen,
        "max_inference_abs": max_inference,
        "crsp_loaded": False,
        "crsp_stream_hashed": True,
    }
    json_text = json.dumps(checks, ensure_ascii=False, indent=2)
    lines = [
        "# 双层窗口实验落盘独立复算",
        "",
        "状态：通过。审计仅读取发布的 CSV/Parquet/JSON 与冻结 PB 基准，"
        "没有把 CRSP 加载成分析数据；原始输入仅流式哈希。",
        "",
    ] + [f"- {key}: `{value}`" for key, value in checks.items()]
    publish_attestations(outdir, json_text, "\n".join(lines) + "\n")
    return checks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    result = audit(args.outdir)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
