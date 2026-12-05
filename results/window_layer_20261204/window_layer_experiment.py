# -*- coding: utf-8 -*-
"""Joint core-internal and five-leg outer-window experiment.

The heavy path builds the four core variants in one serial CRSP pass.  All
outer-window and re-estimation variants reuse those in-memory books, but every
path receives its own outer weights, netted exposures, and PB capital ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIVELEG = ROOT / "results" / "fiveleg_improvement_20261201"
PRIOR = ROOT / "results" / "core_window_20261203"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FIVELEG))
sys.path.insert(0, str(PRIOR))

from exp_combo_methods import build_leg_variants, rolling_alloc  # noqa: E402
from holdings_ledger import combined_net  # noqa: E402
import core_window_experiment as prior  # noqa: E402
import p01_baseline as p01  # noqa: E402
import p03_capital_ledger as p03  # noqa: E402
import p04_attribution as p04  # noqa: E402
from publish_transaction import publish_files  # noqa: E402
from window_layer_registry import (  # noqa: E402
    BOOK_EXECUTION_CLOCKS,
    INPUT_ROLES,
    MANIFEST_INPUTS,
    REVIEW_GATE_INPUTS,
    execution_clock_for,
    resolve_input,
)


VERSION = "window-layer-v1"
WINDOWS = (36, 24, 18, 12)
PRIMARY_REEST = 6
SENSITIVITY_REEST = (3, 12)
ALL_REEST = (PRIMARY_REEST, *SENSITIVITY_REEST)
WARMUP = 60
WARMUP_CHECKS = (12, 18, 24, 36, 60)
INNER_CAP = 0.60
INNER_MIN_OBS = {36: 24, 24: 24, 18: 18, 12: 12}
EXPECTED_N = 131
EXPECTED_PERIODS = pd.period_range("2015-02", "2025-12", freq="M")
EXPECTED_FORMATION_PERIODS = pd.period_range("2015-01", "2025-11", freq="M")
BASELINE_SHARPE = 1.3662483821428273
NBOOT = 2000
BLOCK = 12
SEED = 20261204

FROZEN_LEDGER = FIVELEG / "p03_pb" / "p03_ledger_monthly.csv"
FROZEN_OUTER_WEIGHTS = PRIOR / "core_window_outer_weights.csv"
REVIEW_GATE = HERE / "code_review.json"

INNER_SPECS = OrderedDict(
    (window, ("equal", 1000, INNER_CAP, window, "iv"))
    for window in WINDOWS
)

OUTPUTS = [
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
    "window_layer_manifest.json",
]
AUDIT_ATTESTATIONS = ("saved_output_audit.json", "saved_output_audit.md")
CORE_AUDIT_OUTPUTS = (
    "window_layer_core_signal_panel.parquet",
    "window_layer_core_stock_returns.parquet",
    "window_layer_core_market_daily.csv",
    "window_layer_core_daily.csv",
    "window_layer_core_risk.csv",
)

EXPOSURE_COLUMNS = [
    "long_notional",
    "short_notional",
    "futures_notional",
    "gross_exposure",
    "net_exposure",
    "borrowing",
    "free_cash",
    "margin_required",
    "margin_actual",
    "core_sleeve_long_notional_before_cross_leg_netting",
    "core_sleeve_short_notional_before_cross_leg_netting",
    "core_sleeve_futures_notional_before_cross_leg_netting",
    "core_sleeve_gross_exposure_before_cross_leg_netting",
    "core_sleeve_net_exposure_before_cross_leg_netting",
]
FLOW_COLUMNS = [
    "cash_interest",
    "proceeds_interest",
    "short_margin_interest",
    "futures_margin_interest",
    "financing_cost",
    "violation_spread_cost",
    "borrow_fee",
    "unborrowable_cost",
    "futures_basis_roll_cost",
]


def primary_grid() -> list[tuple[int, int, int]]:
    return [(inner, outer, PRIMARY_REEST) for inner in WINDOWS for outer in WINDOWS]


def all_grid() -> list[tuple[int, int, int]]:
    return [(inner, outer, reest) for reest in ALL_REEST
            for inner in WINDOWS for outer in WINDOWS]


def spec_id(inner: int, outer: int, reest: int) -> str:
    return f"inner{int(inner)}_outer{int(outer)}_reest{int(reest)}"


def validate_registry() -> None:
    main = primary_grid()
    full = all_grid()
    if len(main) != 16 or len(set(main)) != 16:
        raise RuntimeError("primary grid must contain exactly 16 unique cells")
    if len(full) != 48 or len(set(full)) != 48:
        raise RuntimeError("full grid must contain exactly 48 unique cells")
    if set(x[0] for x in main) != set(WINDOWS):
        raise RuntimeError("inner-window registry is incomplete")
    if set(x[1] for x in main) != set(WINDOWS):
        raise RuntimeError("outer-window registry is incomplete")
    if (36, 36, PRIMARY_REEST) not in main:
        raise RuntimeError("36/36 production baseline is missing")


def assert_contiguous_months(index, label: str) -> None:
    dates = pd.DatetimeIndex(index)
    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise RuntimeError(f"{label} dates must be unique and increasing")
    periods = dates.to_period("M")
    expected = pd.period_range(periods[0], periods[-1], freq="M")
    if not periods.equals(expected):
        raise RuntimeError(f"{label} must contain every consecutive natural month")


def build_internal_variants():
    """The only heavy constructor; explicit wrapper makes registry propagation testable."""
    return build_leg_variants(
        list(INNER_SPECS.values()), books=True, diagnostics=True
    )


def allocate_grid(legs_by_inner: dict[int, pd.DataFrame]) -> dict:
    """Allocate all 48 paths through the single outer-window parameter gate."""
    if set(legs_by_inner) != set(WINDOWS):
        raise RuntimeError("legs_by_inner does not cover the four registered windows")
    return {
        (inner, outer, reest): allocate_outer(
            legs_by_inner[inner], outer, warmup=WARMUP, reest=reest
        )
        for inner, outer, reest in all_grid()
    }


def _assert_book_exact(left: dict, right: dict, label: str) -> None:
    """Exact Month-by-Month holding-book identity, including orders and clocks."""
    if left is right:
        return
    if list(left) != list(right):
        raise RuntimeError(f"non-core book dates differ for {label}")
    scalar_fields = (
        "gross", "internal_cost", "internal_turnover", "overnight_carry"
    )
    for date in left:
        a, b = left[date], right[date]
        if a.execution_clock != b.execution_clock:
            raise RuntimeError(f"execution clock differs for {label} at {date}")
        for field in scalar_fields:
            av, bv = getattr(a, field), getattr(b, field)
            if not (av == bv or (pd.isna(av) and pd.isna(bv))):
                raise RuntimeError(f"{field} differs for {label} at {date}")
        try:
            pd.testing.assert_series_equal(a.target, b.target, check_exact=True)
            pd.testing.assert_series_equal(a.end_value, b.end_value, check_exact=True)
        except AssertionError as exc:
            raise RuntimeError(f"holding vectors differ for {label} at {date}") from exc


def validate_noncore_holdings(
    baseline_holdings: dict, candidate_holdings: dict
) -> bool:
    for leg in p04.LEGS[1:]:
        _assert_book_exact(baseline_holdings[leg], candidate_holdings[leg], leg)
    return True


def validate_internal_distinctness(
    legs_by_inner: dict[int, pd.DataFrame],
    signal_by_inner: dict[int, pd.DataFrame],
) -> bool:
    """Mutation gate against silently applying inner=36 to every variant."""
    for left_position, left in enumerate(WINDOWS):
        for right in WINDOWS[left_position + 1:]:
            if legs_by_inner[left]["core"].equals(legs_by_inner[right]["core"]):
                raise RuntimeError(f"core legs for inner={left}/{right} are identical")
            if signal_by_inner[left].equals(signal_by_inner[right]):
                raise RuntimeError(f"signal weights for inner={left}/{right} are identical")
    return True


def serialize_audit_books(
    holdings_by_inner: dict[int, dict],
    raw_core_by_inner: dict[int, dict],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Normalize the twelve final/common/raw books needed for independent replay."""
    map_rows = []
    unique_books = {}
    for inner in WINDOWS:
        holdings = holdings_by_inner[inner]
        for leg in p04.LEGS:
            book_id = f"core_{inner}" if leg == "core" else f"common_{leg}"
            map_rows.append({"inner_window": inner, "leg": leg, "book_id": book_id})
            if book_id not in unique_books:
                unique_books[book_id] = holdings[leg]
        raw_book_id = f"raw_core_{inner}"
        unique_books[raw_book_id] = raw_core_by_inner[inner]

    month_rows = []
    vector_frames = []
    for book_id, book in unique_books.items():
        dates = pd.DatetimeIndex(list(book))
        if not dates.is_monotonic_increasing or not dates.is_unique:
            raise RuntimeError(f"book calendar is invalid for {book_id}")
        for formation_date, month in book.items():
            clock = month.execution_clock
            expected_clock = execution_clock_for(book_id)
            if str(clock) != expected_clock:
                raise RuntimeError(
                    f"execution clock differs for {book_id} at {formation_date}: "
                    f"{clock!r} != {expected_clock!r}"
                )
            scalars = np.asarray([
                month.gross, month.internal_cost, month.internal_turnover,
                month.overnight_carry,
            ], dtype=float)
            if not np.isfinite(scalars).all():
                raise RuntimeError(f"non-finite book scalar for {book_id} at {formation_date}")
            target = pd.Series(month.target, dtype=float)
            end_value = pd.Series(month.end_value, dtype=float)
            if (not target.index.is_unique or not end_value.index.is_unique
                    or not np.isfinite(target.to_numpy(float)).all()
                    or not np.isfinite(end_value.to_numpy(float)).all()):
                raise RuntimeError(f"invalid book vectors for {book_id} at {formation_date}")
            identifiers = target.index.union(end_value.index, sort=False)
            vectors = pd.DataFrame({
                "target": target.reindex(identifiers, fill_value=0.0),
                "end_value": end_value.reindex(identifiers, fill_value=0.0),
            })
            vectors = vectors.loc[vectors.ne(0.0).any(axis=1)]
            vectors.index.name = "raw_instrument"
            vectors = vectors.reset_index()
            is_future = vectors["raw_instrument"].map(
                lambda value: isinstance(value, str) and value == p03.FUTURE_KEY
            )
            raw_identifier = vectors.pop("raw_instrument")
            vectors.insert(0, "instrument_id", raw_identifier.map(
                lambda value: (
                    f"int:{int(value)}"
                    if isinstance(value, (int, np.integer))
                    else f"str:{value}"
                )
            ))
            vectors.insert(0, "instrument_kind", np.where(is_future, "future", "stock"))
            vectors.insert(0, "formation_date", pd.Timestamp(formation_date))
            vectors.insert(0, "book_id", book_id)
            vector_frames.append(vectors)
            month_rows.append({
                "book_id": book_id,
                "formation_date": pd.Timestamp(formation_date),
                "execution_clock": str(clock),
                "gross": float(month.gross),
                "internal_cost": float(month.internal_cost),
                "internal_turnover": float(month.internal_turnover),
                "overnight_carry": float(month.overnight_carry),
                "n_instruments": int(len(vectors)),
                "target_sum": float(target.sum()),
                "end_sum": float(end_value.sum()),
            })
    book_map = pd.DataFrame(map_rows)
    book_months = pd.DataFrame(month_rows)
    book_vectors = pd.concat(vector_frames, ignore_index=True)
    if (len(book_map) != len(WINDOWS) * len(p04.LEGS)
            or book_map.duplicated(["inner_window", "leg"]).any()
            or book_months.duplicated(["book_id", "formation_date"]).any()
            or book_vectors.duplicated(
                ["book_id", "formation_date", "instrument_kind", "instrument_id"]
            ).any()):
        raise RuntimeError("normalized audit-book registry is invalid")
    return book_map, book_months, book_vectors


def _encoded_instruments(columns: pd.Index) -> np.ndarray:
    encoded = []
    for value in columns:
        if isinstance(value, (int, np.integer)):
            encoded.append(f"int:{int(value)}")
        elif isinstance(value, str):
            encoded.append(f"str:{value}")
        else:
            raise RuntimeError(
                f"unsupported instrument identifier type: {type(value).__name__}"
            )
    if len(set(encoded)) != len(encoded):
        raise RuntimeError("encoded instrument identifiers are not unique")
    return np.asarray(encoded, dtype=object)


def validate_core_stock_return_source(frame: pd.DataFrame) -> bool:
    """Freeze the production float32 return semantics before serialization."""
    if frame.columns.has_duplicates or any(
            dtype != np.dtype("float32") for dtype in frame.dtypes):
        raise RuntimeError("Core stock-return source must be unique-column float32")
    return True


def _write_parquet_chunks(path: Path, chunks) -> None:
    """Write homogeneous DataFrame chunks without one huge long-form copy."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    writer = None
    schema = None
    rows = 0
    try:
        for frame in chunks:
            if frame.empty:
                continue
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                schema = table.schema
                writer = pq.ParquetWriter(path, schema, compression="zstd")
            elif table.schema != schema:
                raise RuntimeError(f"parquet chunk schema changed for {path.name}")
            writer.write_table(table)
            rows += len(frame)
    finally:
        if writer is not None:
            writer.close()
    if writer is None or rows == 0:
        raise RuntimeError(f"no rows written to {path.name}")


def stage_core_audit_artifacts(
    diagnostics_by_inner: dict[int, dict], directory: Path
) -> dict[int, dict]:
    """Persist Core propagation inputs before releasing the large CRSP panels."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    shared_names = (
        "core_signal_scores", "core_eligible", "core_column_order",
        "core_next_close_valid", "core_stock_daily_returns",
        "core_trading_calendar", "core_market_daily",
    )
    reference = diagnostics_by_inner[WINDOWS[0]]
    for inner in WINDOWS[1:]:
        for name in shared_names:
            if diagnostics_by_inner[inner][name] is not reference[name]:
                raise RuntimeError(f"shared Core audit object changed: {name}")

    columns = pd.Index(reference["core_column_order"])
    encoded = _encoded_instruments(columns)
    encoded_by_value = dict(zip(columns, encoded))
    eligible = reference["core_eligible"].reindex(columns=columns)
    next_close = reference["core_next_close_valid"].reindex(
        index=eligible.index, columns=columns
    )
    scores = {
        name: reference["core_signal_scores"][name].reindex(
            index=eligible.index, columns=columns
        )
        for name in ("m", "i", "h")
    }
    if (eligible.isna().any().any() or next_close.isna().any().any()
            or not eligible.index.equals(next_close.index)
            or any(not frame.index.equals(eligible.index) for frame in scores.values())):
        raise RuntimeError("Core signal audit panels are not exactly aligned")

    def signal_chunks():
        batch = 12
        for start in range(0, len(eligible), batch):
            stop = min(start + batch, len(eligible))
            dates = pd.DatetimeIndex(eligible.index[start:stop])
            count = len(dates)
            yield pd.DataFrame({
                "formation_date": np.repeat(dates.to_numpy(), len(columns)),
                "column_position": np.tile(
                    np.arange(len(columns), dtype=np.int64), count
                ),
                "instrument_id": np.tile(encoded, count),
                "eligible": eligible.iloc[start:stop].to_numpy(bool).reshape(-1),
                "m": scores["m"].iloc[start:stop].to_numpy(float).reshape(-1),
                "i": scores["i"].iloc[start:stop].to_numpy(float).reshape(-1),
                "h": scores["h"].iloc[start:stop].to_numpy(float).reshape(-1),
                "next_close_valid": next_close.iloc[
                    start:stop
                ].to_numpy(bool).reshape(-1),
            })

    _write_parquet_chunks(
        directory / "window_layer_core_signal_panel.parquet", signal_chunks()
    )

    calendar = pd.DatetimeIndex(reference["core_trading_calendar"])
    if (not calendar.is_monotonic_increasing or not calendar.is_unique
            or not pd.DatetimeIndex(eligible.index).isin(calendar).all()):
        raise RuntimeError("Core audit trading calendar is invalid")
    stock_returns = reference["core_stock_daily_returns"].reindex(index=calendar)
    validate_core_stock_return_source(stock_returns)
    column_positions = {value: position for position, value in enumerate(columns)}
    required_by_date = {date: set() for date in calendar}
    raw_core_by_inner = {}
    formations = pd.DatetimeIndex(eligible.index)
    for inner in WINDOWS:
        diagnostic = diagnostics_by_inner[inner]
        raw_core_by_inner[inner] = diagnostic["core_raw_book"]
        targets = diagnostic["core_targets"]
        for left, right in zip(formations[:-1], formations[1:]):
            target = pd.Series(targets.get(left, pd.Series(dtype=float)), dtype=float)
            target = target[np.isfinite(target) & target.ne(0.0)]
            # Coverage follows the unfiltered target-vol proxy, not only the
            # next-close executable raw book.  The two paths intentionally have
            # different target semantics in production.
            names = target.index
            if len(names) == 0:
                continue
            missing = pd.Index(names).difference(stock_returns.columns)
            if len(missing):
                raise RuntimeError(
                    f"Core return audit panel misses held names: {list(missing[:3])}"
                )
            i0, i1 = calendar.get_loc(left), calendar.get_loc(right)
            for date in calendar[i0 + 2:min(i1 + 2, len(calendar))]:
                required_by_date[date].update(names.tolist())

    def return_chunks():
        date_rows = []
        for date in calendar:
            names = required_by_date[date]
            if not names:
                continue
            ordered = sorted(names, key=column_positions.__getitem__)
            date_rows.append(pd.DataFrame({
                "date": np.repeat(np.datetime64(date), len(ordered)),
                "instrument_id": [encoded_by_value[value] for value in ordered],
                "ret": stock_returns.loc[date, ordered].to_numpy(
                    dtype=np.float32, copy=True
                ),
            }))
            if len(date_rows) == 64:
                yield pd.concat(date_rows, ignore_index=True)
                date_rows = []
        if date_rows:
            yield pd.concat(date_rows, ignore_index=True)

    _write_parquet_chunks(
        directory / "window_layer_core_stock_returns.parquet", return_chunks()
    )

    market_daily = pd.Series(reference["core_market_daily"], dtype=float).reindex(calendar)
    if market_daily.isna().any() or not np.isfinite(market_daily.to_numpy()).all():
        raise RuntimeError("Core market daily input is incomplete")
    pd.DataFrame({"date": calendar, "mktrf": market_daily.to_numpy(float)}).to_csv(
        directory / "window_layer_core_market_daily.csv", index=False
    )

    daily_frames = []
    risk_frames = []
    for inner in WINDOWS:
        diagnostic = diagnostics_by_inner[inner]
        daily = pd.Series(diagnostic["core_daily_returns"], dtype=float)
        daily_frames.append(pd.DataFrame({
            "inner_window": inner,
            "date": daily.index,
            "core_daily_return": daily.to_numpy(float),
        }))
        index = pd.DatetimeIndex(diagnostic["core_raw_gross"].index)
        risk_frames.append(pd.DataFrame({
            "inner_window": inner,
            "formation_date": index,
            "raw_core_gross": diagnostic["core_raw_gross"].reindex(
                index
            ).to_numpy(float),
            "sigma": diagnostic["core_sigma"].reindex(index).to_numpy(float),
            "leverage": diagnostic["core_leverage"].reindex(index).to_numpy(float),
            "beta_market": diagnostic["core_beta_market"].reindex(
                index
            ).to_numpy(float),
            "beta": diagnostic["core_beta"].reindex(index).to_numpy(float),
            "market_full": diagnostic["core_market_full"].reindex(
                index
            ).to_numpy(float),
            "market_carry": diagnostic["core_market_carry"].reindex(
                index
            ).to_numpy(float),
        }))
    pd.concat(daily_frames, ignore_index=True).to_csv(
        directory / "window_layer_core_daily.csv", index=False
    )
    pd.concat(risk_frames, ignore_index=True).to_csv(
        directory / "window_layer_core_risk.csv", index=False
    )
    return raw_core_by_inner


def sharpe(excess) -> float:
    return prior.sharpe(excess)


def cagr(net) -> float:
    return prior.cagr(net)


def main_window(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.loc[p04.window_mask(frame)].sort_values("realized_month").copy()
    realized = pd.to_datetime(out["realized_month"], errors="raise")
    periods = pd.PeriodIndex(realized, freq="M")
    if len(out) != EXPECTED_N or not periods.equals(EXPECTED_PERIODS):
        raise RuntimeError("formal window must be the 131 unique months 2015-02..2025-12")
    required = ["formation_date", "total_net", "rf"]
    if any(column not in out for column in required):
        raise RuntimeError(f"formal ledger missing required columns: {required}")
    values = out[["total_net", "rf"]].to_numpy(float)
    if not np.isfinite(values).all():
        raise RuntimeError("formal ledger contains non-finite total_net or RF")
    formation = pd.to_datetime(out["formation_date"], errors="raise")
    formation_periods = pd.PeriodIndex(formation, freq="M")
    if not formation.is_monotonic_increasing or formation.duplicated().any():
        raise RuntimeError("formal formation dates must be unique and increasing")
    if not formation_periods.equals(EXPECTED_FORMATION_PERIODS):
        raise RuntimeError("formal formation months must be exactly 2015-01..2025-11")
    if not (formation_periods + 1).equals(periods):
        raise RuntimeError("every realized month must be formation month plus one")
    return out.reset_index(drop=True)


def allocate_outer(legs: pd.DataFrame, outer_window: int, *, warmup: int = WARMUP,
                   reest: int = PRIMARY_REEST) -> pd.DataFrame:
    """Single parameter-propagation gate for every outer allocation."""
    outer_window = int(outer_window)
    warmup = int(warmup)
    reest = int(reest)
    if outer_window not in WINDOWS:
        raise ValueError(f"unsupported outer window {outer_window}")
    if warmup <= 0 or reest <= 0:
        raise ValueError("warmup and reest must be positive")
    assert_contiguous_months(legs.index, "five-leg returns")
    return rolling_alloc(
        legs,
        "iv",
        warmup=warmup,
        reest=reest,
        vol_win=outer_window,
    )


def validate_outer_weights(legs: pd.DataFrame, weights: pd.DataFrame,
                           outer_window: int, warmup: int, reest: int) -> None:
    assert_contiguous_months(legs.index, "five-leg returns")
    if not weights.index.equals(legs.index) or list(weights.columns) != list(legs.columns):
        raise RuntimeError("outer weights are not aligned to the five legs")
    if not weights.iloc[:warmup].isna().all().all():
        raise RuntimeError("outer weights must be NaN during warmup")
    live = weights.iloc[warmup:]
    x = live.to_numpy(float)
    if not np.isfinite(x).all() or (x < -1e-14).any():
        raise RuntimeError("outer weights must be finite and nonnegative after warmup")
    np.testing.assert_allclose(live.sum(axis=1), 1.0, atol=1e-12, rtol=0.0)
    for k in range(warmup, len(weights)):
        is_reestimate = (k - warmup) % reest == 0
        if not is_reestimate:
            np.testing.assert_array_equal(weights.iloc[k].to_numpy(),
                                          weights.iloc[k - 1].to_numpy())
        else:
            hist = legs.iloc[:k].tail(outer_window)
            if len(hist) != outer_window or hist.notna().sum().ne(outer_window).any():
                raise RuntimeError("outer volatility history is not a complete exact window")
            sd = hist.std(ddof=1).replace(0.0, np.nan)
            inverse = 1.0 / sd
            expected = (inverse / inverse.sum()).fillna(0.0)
            np.testing.assert_allclose(weights.iloc[k], expected, atol=1e-14, rtol=0.0)


def outer_decision_diagnostics(legs: pd.DataFrame, weights: pd.DataFrame,
                               outer_window: int, warmup: int,
                               reest: int) -> pd.DataFrame:
    """Estimator inputs and ex-ante covariance risk contributions at decisions."""
    assert_contiguous_months(legs.index, "five-leg returns")
    rows = []
    for k in range(warmup, len(weights), reest):
        history = legs.iloc[:k].tail(outer_window)
        if len(history) != outer_window or history.notna().sum().ne(outer_window).any():
            raise RuntimeError("decision history is incomplete")
        w = weights.iloc[k].to_numpy(float)
        sd = history.std(ddof=1).replace(0.0, np.nan)
        inverse = 1.0 / sd
        expected = (inverse / inverse.sum()).fillna(0.0).to_numpy(float)
        np.testing.assert_allclose(w, expected, atol=1e-14, rtol=0.0)
        covariance = history.cov().to_numpy(float)
        variance = float(w @ covariance @ w)
        if not np.isfinite(variance) or variance <= 0:
            raise RuntimeError("non-positive outer portfolio variance")
        rc = w * (covariance @ w) / variance
        if not np.isfinite(rc).all() or not np.isclose(rc.sum(), 1.0, atol=1e-10):
            raise RuntimeError("outer risk contributions are invalid")
        for j, leg in enumerate(legs.columns):
            rows.append({
                "decision_date": weights.index[k],
                "estimation_start": history.index[0],
                "estimation_end": history.index[-1],
                "n_obs": int(history[leg].notna().sum()),
                "leg": leg,
                "estimated_vol_monthly": float(sd[leg]),
                "weight": float(w[j]),
                "risk_contribution": float(rc[j]),
            })
    return pd.DataFrame(rows)


def _same_months_and_rf(candidate: pd.DataFrame, baseline: pd.DataFrame,
                        label: str) -> None:
    if not np.array_equal(
        pd.to_datetime(candidate["formation_date"]).to_numpy(),
        pd.to_datetime(baseline["formation_date"]).to_numpy(),
    ):
        raise RuntimeError(f"formation-date mismatch for {label}")
    if not np.array_equal(candidate["realized_month"].to_numpy(),
                          baseline["realized_month"].to_numpy()):
        raise RuntimeError(f"formal month mismatch for {label}")
    if not np.array_equal(candidate["rf"].to_numpy(float),
                          baseline["rf"].to_numpy(float)):
        raise RuntimeError(f"realized-month RF mismatch for {label}")


def _add_core_exposures(ledger: pd.DataFrame, holdings: dict,
                        weights: pd.DataFrame) -> pd.DataFrame:
    prefix = "core_sleeve_"
    suffix = "_before_cross_leg_netting"
    core_weights = weights[["core"]].copy()
    core_exp = p03.exposure_from_books(
        {"core": holdings["core"]}, core_weights, cost=p04.COST
    ).rename(columns={
        "long_notional": f"{prefix}long_notional{suffix}",
        "short_notional": f"{prefix}short_notional{suffix}",
        "futures_notional": f"{prefix}futures_notional{suffix}",
        "ls_net": f"{prefix}ls_net{suffix}",
    })
    out = ledger.set_index("formation_date", verify_integrity=True).join(
        core_exp, how="left", validate="one_to_one"
    ).reset_index()
    needed = [
        f"{prefix}long_notional{suffix}",
        f"{prefix}short_notional{suffix}",
        f"{prefix}futures_notional{suffix}",
    ]
    if out[needed].isna().any().any():
        raise RuntimeError("core exposure extraction failed")
    out[f"{prefix}gross_exposure{suffix}"] = out[needed[0]] + out[needed[1]]
    out[f"{prefix}net_exposure{suffix}"] = out[needed[0]] - out[needed[1]]
    return out


def _metrics_from_ledger(ledger: pd.DataFrame) -> dict:
    sub = main_window(ledger)
    stats = {
        row["metric"]: row["value"]
        for row in p01.stats_block(
            sub.set_index("realized_month")["total_net"],
            sub.set_index("realized_month")["rf"],
            "formal_2015-02_2025-12",
        )
    }
    for column in EXPOSURE_COLUMNS:
        if column in sub:
            stats[f"mean_{column}"] = float(sub[column].mean())
    for column in FLOW_COLUMNS:
        if column in sub:
            stats[f"annualized_mean_{column}"] = float(12.0 * sub[column].mean())
    available_costs = [column for column in FLOW_COLUMNS if column in sub and
                       column not in {"cash_interest", "proceeds_interest",
                                      "short_margin_interest", "futures_margin_interest"}]
    stats["annualized_mean_total_capital_cost"] = float(
        12.0 * sub[available_costs].sum(axis=1).mean()
    )
    stats["margin_violations"] = int(sub["margin_violation"].sum())
    for residual in ("resid_identity", "resid_cash", "resid_equity"):
        stats[f"max_abs_{residual}"] = float(sub[residual].abs().max())
    return stats


def _path_diagnostics(holdings: dict, legs: pd.DataFrame, weights: pd.DataFrame,
                      signal_weights: pd.DataFrame, ledger: pd.DataFrame,
                      risk: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    sub = main_window(ledger)
    formation_dates = pd.DatetimeIndex(sub["formation_date"])
    portfolio = combined_net(holdings, weights, cost=p04.COST, details=True)
    core = p04.leg_natural(holdings["core"], cost=p04.COST)
    outer_turnover = weights.diff().abs().sum(axis=1).mul(0.5)
    signal = signal_weights.reindex(weights.index)
    signal_turnover = signal.diff().abs().sum(axis=1).mul(0.5)
    formal_weights = weights.reindex(formation_dates)
    weighted_leg_net = legs.mul(weights).sum(axis=1, min_count=len(legs.columns))
    detail = pd.DataFrame(index=formation_dates)
    detail.index.name = "formation_date"
    detail["portfolio_net"] = portfolio["net"].reindex(formation_dates)
    detail["portfolio_trading_cost"] = portfolio["cost"].reindex(formation_dates)
    detail["portfolio_turnover"] = portfolio["turnover"].reindex(formation_dates)
    detail["core_turnover"] = core["turnover"].reindex(formation_dates)
    detail["outer_weight_turnover"] = outer_turnover.reindex(formation_dates)
    detail["signal_weight_turnover"] = signal_turnover.reindex(formation_dates)
    detail["signal_weight_hhi"] = signal.pow(2).sum(axis=1).reindex(formation_dates)
    detail["weighted_standalone_leg_net"] = weighted_leg_net.reindex(formation_dates)
    detail["cross_leg_netting_and_carry_bridge"] = (
        detail["portfolio_net"] - detail["weighted_standalone_leg_net"]
    )
    if not np.isfinite(detail.to_numpy(float)).all():
        raise RuntimeError("formal path diagnostics contain non-finite values")
    out = {
        "portfolio_turnover_mean": float(detail["portfolio_turnover"].mean()),
        "portfolio_trading_cost_annualized": float(
            12.0 * detail["portfolio_trading_cost"].mean()
        ),
        "core_turnover_mean": float(detail["core_turnover"].mean()),
        "outer_weight_turnover_mean": float(detail["outer_weight_turnover"].mean()),
        "signal_weight_turnover_mean": float(detail["signal_weight_turnover"].mean()),
        "signal_weight_hhi_mean": float(detail["signal_weight_hhi"].mean()),
    }
    for leg in formal_weights.columns:
        values = formal_weights[leg]
        out[f"weight_{leg}_mean"] = float(values.mean())
        out[f"weight_{leg}_std"] = float(values.std(ddof=1))
        out[f"weight_{leg}_min"] = float(values.min())
        out[f"weight_{leg}_max"] = float(values.max())
    core_risk = risk.loc[risk["leg"].eq("core"), "risk_contribution"]
    core_vol = risk.loc[risk["leg"].eq("core"), "estimated_vol_monthly"]
    out["core_risk_contribution_mean"] = float(core_risk.mean())
    out["core_estimated_vol_mean"] = float(core_vol.mean())
    return out, detail.reset_index()


def _verify_frozen_baseline(ledger: pd.DataFrame, weights: pd.DataFrame) -> dict:
    expected = pd.read_csv(
        FROZEN_LEDGER, parse_dates=["formation_date", "realized_month"],
        float_precision="round_trip"
    )
    expected = main_window(expected)
    observed = main_window(ledger)
    _same_months_and_rf(observed, expected, "frozen PB baseline")
    missing = [column for column in expected.columns if column not in observed.columns]
    if missing:
        raise RuntimeError(f"candidate PB ledger is missing frozen columns: {missing}")
    max_diffs = {}
    for column in expected.columns:
        if column in {"formation_date", "realized_month"}:
            if not np.array_equal(
                pd.to_datetime(observed[column]).to_numpy(),
                pd.to_datetime(expected[column]).to_numpy(),
            ):
                raise RuntimeError(f"frozen baseline date mismatch: {column}")
            continue
        if column == "margin_violation":
            def as_bool(values):
                mapped = pd.Series(values).map({
                    True: True, False: False,
                    "True": True, "False": False,
                    1: True, 0: False,
                })
                if mapped.isna().any():
                    raise RuntimeError("unparseable margin_violation value")
                return mapped.to_numpy(bool)

            if not np.array_equal(as_bool(observed[column]), as_bool(expected[column])):
                raise RuntimeError(f"frozen baseline boolean mismatch: {column}")
            continue
        try:
            observed_values = pd.to_numeric(observed[column], errors="raise").to_numpy(float)
            expected_values = pd.to_numeric(expected[column], errors="raise").to_numpy(float)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"unsupported frozen baseline column: {column}") from exc
        delta = np.abs(observed_values - expected_values)
        finite_delta = delta[np.isfinite(delta)]
        diff = float(finite_delta.max()) if len(finite_delta) else 0.0
        max_diffs[column] = diff
        if not np.allclose(observed_values, expected_values, atol=1e-12, rtol=0.0,
                           equal_nan=True):
            raise RuntimeError(f"frozen baseline mismatch in {column}: {diff}")

    frozen_w = pd.read_csv(FROZEN_OUTER_WEIGHTS, parse_dates=["formation_date"])
    frozen_w = frozen_w.loc[
        frozen_w["variant"].eq("iv36_prod")
        & frozen_w["outer_mode"].eq("adaptive_outer")
    ].set_index("formation_date")[p04.LEGS]
    dates = pd.DatetimeIndex(observed["formation_date"])
    got_w = weights.reindex(dates)
    exp_w = frozen_w.reindex(dates)
    if exp_w.isna().any().any():
        raise RuntimeError("frozen outer-weight baseline lacks formal months")
    weight_diff = float(np.max(np.abs(got_w.to_numpy(float) - exp_w.to_numpy(float))))
    if not np.allclose(got_w, exp_w, atol=1e-14, rtol=0.0):
        raise RuntimeError(f"frozen outer weights mismatch: {weight_diff}")

    got_sharpe = sharpe(observed["total_net"] - observed["rf"])
    if abs(got_sharpe - BASELINE_SHARPE) > 1e-10:
        raise RuntimeError(f"baseline Sharpe mismatch: {got_sharpe}")
    return {
        "baseline_sharpe": got_sharpe,
        "max_ledger_abs_diff": max(max_diffs.values(), default=0.0),
        "max_outer_weight_abs_diff": weight_diff,
    }


def _ledger_slice(monthly: pd.DataFrame, inner: int, outer: int,
                  reest: int) -> pd.DataFrame:
    out = monthly.loc[
        monthly["inner_window"].eq(inner)
        & monthly["outer_window"].eq(outer)
        & monthly["reest"].eq(reest)
    ].sort_values("realized_month")
    if len(out) != EXPECTED_N:
        raise RuntimeError(f"missing monthly path {inner}/{outer}/r{reest}")
    return out


def _comparison_row(candidate: pd.DataFrame, reference: pd.DataFrame,
                    family: str, candidate_id: str, reference_id: str) -> dict:
    _same_months_and_rf(candidate, reference, candidate_id)
    c_ex = (candidate["total_net"] - candidate["rf"]).to_numpy(float)
    r_ex = (reference["total_net"] - reference["rf"]).to_numpy(float)
    c_net = candidate["total_net"].to_numpy(float)
    r_net = reference["total_net"].to_numpy(float)
    months = pd.DatetimeIndex(candidate["realized_month"])
    bootstrap = prior.block_bootstrap(c_ex, r_ex, c_net, r_net,
                                      nboot=NBOOT, block=BLOCK, seed=SEED)
    bootstrap["d_sharpe_sign_tail_probability"] = bootstrap.pop("d_sharpe_p_boot")
    return {
        "family": family,
        "candidate": candidate_id,
        "reference": reference_id,
        **bootstrap,
        **prior.stability_stats(c_ex, r_ex, months),
    }


def build_main_inference(monthly: pd.DataFrame) -> pd.DataFrame:
    rows = []
    baseline = _ledger_slice(monthly, 36, 36, PRIMARY_REEST)
    base_id = spec_id(36, 36, PRIMARY_REEST)
    for inner, outer, reest in primary_grid():
        if (inner, outer) != (36, 36):
            candidate = _ledger_slice(monthly, inner, outer, reest)
            rows.append(_comparison_row(candidate, baseline, "all_grid_vs_36_36",
                                        spec_id(inner, outer, reest), base_id))
    for inner in WINDOWS[1:]:
        candidate = _ledger_slice(monthly, inner, 36, PRIMARY_REEST)
        rows.append(_comparison_row(candidate, baseline, "inner_only",
                                    spec_id(inner, 36, PRIMARY_REEST), base_id))
    for outer in WINDOWS[1:]:
        candidate = _ledger_slice(monthly, 36, outer, PRIMARY_REEST)
        rows.append(_comparison_row(candidate, baseline, "outer_only",
                                    spec_id(36, outer, PRIMARY_REEST), base_id))
    for window in WINDOWS[1:]:
        candidate = _ledger_slice(monthly, window, window, PRIMARY_REEST)
        rows.append(_comparison_row(candidate, baseline, "matched_diagonal",
                                    spec_id(window, window, PRIMARY_REEST), base_id))
    for inner in WINDOWS:
        reference = _ledger_slice(monthly, inner, 36, PRIMARY_REEST)
        ref_id = spec_id(inner, 36, PRIMARY_REEST)
        for outer in WINDOWS[1:]:
            candidate = _ledger_slice(monthly, inner, outer, PRIMARY_REEST)
            rows.append(_comparison_row(candidate, reference, "outer_conditional_on_inner",
                                        spec_id(inner, outer, PRIMARY_REEST), ref_id))
    for outer in WINDOWS:
        reference = _ledger_slice(monthly, 36, outer, PRIMARY_REEST)
        ref_id = spec_id(36, outer, PRIMARY_REEST)
        for inner in WINDOWS[1:]:
            candidate = _ledger_slice(monthly, inner, outer, PRIMARY_REEST)
            rows.append(_comparison_row(candidate, reference, "inner_conditional_on_outer",
                                        spec_id(inner, outer, PRIMARY_REEST), ref_id))
    out = pd.DataFrame(rows)
    out["bh_adjusted_sign_tail_probability_within_family"] = np.nan
    for family in out["family"].unique():
        loc = out["family"].eq(family)
        out.loc[loc, "bh_adjusted_sign_tail_probability_within_family"] = prior.bh_fdr(
            out.loc[loc, "d_sharpe_sign_tail_probability"]
        )
    return out


def _bootstrap_indices(n: int, rng: np.random.Generator) -> np.ndarray:
    starts = np.arange(n - BLOCK + 1)
    nblocks = int(np.ceil(n / BLOCK))
    return np.concatenate([
        np.arange(start, start + BLOCK)
        for start in rng.choice(starts, nblocks, replace=True)
    ])[:n]


def _two_sided_boot_pvalue(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan
    return float(min(1.0, 2.0 * min((values <= 0).mean(), (values >= 0).mean())))


def build_interactions(monthly: pd.DataFrame, outer_weights: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for inner in WINDOWS[1:]:
        for outer in WINDOWS[1:]:
            frames = [
                _ledger_slice(monthly, inner, outer, PRIMARY_REEST),
                _ledger_slice(monthly, inner, 36, PRIMARY_REEST),
                _ledger_slice(monthly, 36, outer, PRIMARY_REEST),
                _ledger_slice(monthly, 36, 36, PRIMARY_REEST),
            ]
            for frame in frames[1:]:
                _same_months_and_rf(frame, frames[0], f"interaction {inner}/{outer}")
            excess = [(f["total_net"] - f["rf"]).to_numpy(float) for f in frames]
            net = [f["total_net"].to_numpy(float) for f in frames]
            point_s = sharpe(excess[0]) - sharpe(excess[1]) - sharpe(excess[2]) + sharpe(excess[3])
            point_c = cagr(net[0]) - cagr(net[1]) - cagr(net[2]) + cagr(net[3])
            rng = np.random.default_rng(SEED)
            boot_s = np.empty(NBOOT)
            boot_c = np.empty(NBOOT)
            for b in range(NBOOT):
                idx = _bootstrap_indices(EXPECTED_N, rng)
                boot_s[b] = (sharpe(excess[0][idx]) - sharpe(excess[1][idx])
                             - sharpe(excess[2][idx]) + sharpe(excess[3][idx]))
                boot_c[b] = (cagr(net[0][idx]) - cagr(net[1][idx])
                             - cagr(net[2][idx]) + cagr(net[3][idx]))

            def core_weight(i: int, o: int) -> np.ndarray:
                sub = outer_weights.loc[
                    outer_weights["inner_window"].eq(i)
                    & outer_weights["outer_window"].eq(o)
                    & outer_weights["reest"].eq(PRIMARY_REEST)
                ].sort_values("formation_date")
                if len(sub) != EXPECTED_N:
                    raise RuntimeError("interaction core-weight path is incomplete")
                return sub["core"].to_numpy(float)

            weight_did = (core_weight(inner, outer) - core_weight(inner, 36)
                          - core_weight(36, outer) + core_weight(36, 36))
            rows.append({
                "inner_window": inner,
                "outer_window": outer,
                "did_sharpe": point_s,
                "did_sharpe_ci_lo": float(np.nanpercentile(boot_s, 2.5)),
                "did_sharpe_ci_hi": float(np.nanpercentile(boot_s, 97.5)),
                "did_sharpe_sign_tail_probability": _two_sided_boot_pvalue(boot_s),
                "did_cagr": point_c,
                "did_cagr_ci_lo": float(np.nanpercentile(boot_c, 2.5)),
                "did_cagr_ci_hi": float(np.nanpercentile(boot_c, 97.5)),
                "core_weight_did_mean": float(weight_did.mean()),
                "core_weight_did_std": float(weight_did.std(ddof=1)),
                "nboot": NBOOT,
                "block": BLOCK,
            })
    out = pd.DataFrame(rows)
    out["bh_adjusted_sign_tail_probability_interactions"] = prior.bh_fdr(
        out["did_sharpe_sign_tail_probability"]
    )
    return out


def build_reest_inference(monthly: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for inner in WINDOWS:
        for outer in WINDOWS:
            reference = _ledger_slice(monthly, inner, outer, PRIMARY_REEST)
            for reest in SENSITIVITY_REEST:
                candidate = _ledger_slice(monthly, inner, outer, reest)
                rows.append(_comparison_row(
                    candidate, reference, f"reest_{reest}_vs_6",
                    spec_id(inner, outer, reest), spec_id(inner, outer, PRIMARY_REEST)
                ))
    out = pd.DataFrame(rows)
    out["bh_adjusted_sign_tail_probability_within_reest"] = np.nan
    for family in out["family"].unique():
        loc = out["family"].eq(family)
        out.loc[loc, "bh_adjusted_sign_tail_probability_within_reest"] = prior.bh_fdr(
            out.loc[loc, "d_sharpe_sign_tail_probability"]
        )
    return out


def build_direction_tables(monthly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline = _ledger_slice(monthly, 36, 36, PRIMARY_REEST)
    b_ex = (baseline["total_net"] - baseline["rf"]).to_numpy(float)
    months = pd.DatetimeIndex(baseline["realized_month"])
    annual_rows = []
    rolling_rows = []
    for inner, outer, reest in primary_grid():
        if (inner, outer) == (36, 36):
            continue
        candidate = _ledger_slice(monthly, inner, outer, reest)
        c_ex = (candidate["total_net"] - candidate["rf"]).to_numpy(float)
        for year in sorted(set(months.year)):
            loc = np.flatnonzero(months.year == year)
            annual_rows.append({
                "inner_window": inner,
                "outer_window": outer,
                "year": int(year),
                "n_months": int(len(loc)),
                "delta_sharpe": sharpe(c_ex[loc]) - sharpe(b_ex[loc]),
                "annualized_mean_excess_difference": float(12.0 * (c_ex[loc] - b_ex[loc]).mean()),
            })
        for start in range(EXPECTED_N - 36 + 1):
            stop = start + 36
            rolling_rows.append({
                "inner_window": inner,
                "outer_window": outer,
                "window_start": months[start],
                "window_end": months[stop - 1],
                "delta_sharpe": sharpe(c_ex[start:stop]) - sharpe(b_ex[start:stop]),
                "annualized_mean_excess_difference": float(
                    12.0 * (c_ex[start:stop] - b_ex[start:stop]).mean()
                ),
            })
    return pd.DataFrame(annual_rows), pd.DataFrame(rolling_rows)


def warmup_invariance(legs_by_inner: dict[int, pd.DataFrame],
                      reference_weights: dict[tuple[int, int, int], pd.DataFrame],
                      formal_dates: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []
    for inner in WINDOWS:
        legs = legs_by_inner[inner]
        for outer in WINDOWS:
            ref = reference_weights[(inner, outer, PRIMARY_REEST)].reindex(formal_dates)
            for warmup in WARMUP_CHECKS:
                candidate = allocate_outer(
                    legs, outer, warmup=warmup, reest=PRIMARY_REEST
                ).reindex(formal_dates)
                diff = float(np.max(np.abs(
                    candidate.to_numpy(float) - ref.to_numpy(float)
                )))
                exact = bool(np.array_equal(candidate.to_numpy(), ref.to_numpy()))
                rows.append({
                    "inner_window": inner,
                    "outer_window": outer,
                    "warmup": warmup,
                    "reference_warmup": WARMUP,
                    "max_abs_diff_formal": diff,
                    "exact_equal_formal": exact,
                })
                if not exact:
                    raise RuntimeError(
                        f"warmup invariance failed for inner={inner}, outer={outer}, warmup={warmup}"
                    )
    return pd.DataFrame(rows)


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_review_gate(directory: Path = HERE, root: Path = ROOT) -> dict:
    directory = Path(directory)
    gate_path = directory / "code_review.json"
    report_path = directory / "code_review.md"
    if not gate_path.exists() or not report_path.exists():
        raise RuntimeError("independent code-review gate is missing")
    try:
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("independent code-review gate is unreadable") from exc
    if gate.get("status") != "approved" or gate.get("p0") != 0 or gate.get("p1") != 0:
        raise RuntimeError("independent code review has unresolved P0/P1 findings")
    reviewers = gate.get("reviewers")
    if not isinstance(reviewers, list) or len(set(reviewers)) < 2:
        raise RuntimeError("review gate must record two independent reviewers")
    expected_files = {
        relative_path: resolve_input(relative_path, root=root)
        for relative_path in REVIEW_GATE_INPUTS
    }
    hashes = gate.get("reviewed_sha256", {})
    if set(hashes) != set(expected_files):
        raise RuntimeError("review gate file registry is incomplete or contains extras")
    for name, path in expected_files.items():
        if not path.exists() or hashes.get(name) != _sha256_path(path):
            raise RuntimeError(f"review gate is stale or incomplete for {name}")
    return gate


def _record(path: Path) -> dict:
    path = Path(path)
    item = {"path": str(path), "exists": path.exists()}
    if not path.exists():
        return item
    stat = path.stat()
    item.update({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    item["sha256"] = _sha256_path(path)
    return item


def _registered_record(relative_path: str, root: Path = ROOT) -> dict:
    item = _record(resolve_input(relative_path, root=root))
    item["relative_path"] = relative_path
    item["role"] = INPUT_ROLES[relative_path]
    return item


def _snapshot_registered_inputs(root: Path = ROOT) -> list[dict]:
    return [_registered_record(path, root=root) for path in MANIFEST_INPUTS]


def _assert_review_snapshot_matches_gate(
    gate: dict, snapshot: list[dict]
) -> None:
    records = {
        record.get("relative_path"): record
        for record in snapshot
        if isinstance(record, dict)
    }
    hashes = gate.get("reviewed_sha256", {})
    if set(hashes) != set(REVIEW_GATE_INPUTS):
        raise RuntimeError("review gate file registry is incomplete or contains extras")
    for relative_path in REVIEW_GATE_INPUTS:
        record = records.get(relative_path)
        if (record is None or record.get("exists") is not True
                or record.get("sha256") != hashes[relative_path]):
            raise RuntimeError(
                f"reviewed input changed before the run snapshot: {relative_path}"
            )


def _assert_registered_inputs_unchanged(
    initial: list[dict], root: Path = ROOT
) -> None:
    current = _snapshot_registered_inputs(root=root)
    if len(initial) != len(current):
        raise RuntimeError("registered input count changed during the run")
    for before, after in zip(initial, current):
        if before != after:
            relative_path = before.get("relative_path", after.get("relative_path", "unknown"))
            changed = sorted(
                key for key in set(before) | set(after)
                if before.get(key) != after.get(key)
            )
            raise RuntimeError(
                f"registered input changed during the run: {relative_path}; "
                f"fields={changed}"
            )


def _environment_record() -> dict:
    import matplotlib
    import pyarrow
    import scipy
    import sklearn

    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "pyarrow": pyarrow.__version__,
        "matplotlib": matplotlib.__version__,
        "parquet_engine": "pyarrow",
        "blas_lapack": str(getattr(np.__config__, "CONFIG", "unavailable")),
    }


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _guard_outputs(outdir: Path, force: bool) -> None:
    existing = [name for name in OUTPUTS if (outdir / name).exists()]
    if existing and not force:
        raise FileExistsError(f"outputs exist; pass --force only after audit: {existing}")


def _publish(staging: Path, outdir: Path, force: bool) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    _guard_outputs(outdir, force)
    return publish_files(
        staging, outdir, OUTPUTS,
        remove_names=AUDIT_ATTESTATIONS if force else (),
    )


def _write_report(summary: pd.DataFrame, inference: pd.DataFrame,
                  interactions: pd.DataFrame, path: Path) -> None:
    primary = summary.loc[summary["reest"].eq(PRIMARY_REEST)].copy()
    primary = primary.sort_values("sharpe_rf_excess_STANDARD", ascending=False)
    baseline = primary.loc[
        primary["inner_window"].eq(36) & primary["outer_window"].eq(36)
    ].iloc[0]
    lines = [
        "# Core 内部 × 五腿外层窗口联合实验",
        "",
        f"正式口径：PB total_net 减实现月 RF；2015-02 至 2025-12，共 {EXPECTED_N} 月。",
        f"36/36 基准标准 Sharpe：{baseline['sharpe_rf_excess_STANDARD']:.6f}。",
        "",
        "## 主 4×4",
        "",
        "| 内部窗 | 外层窗 | Sharpe | CAGR | 波动 | MDD | core均值权重 | 外层权重换手 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in primary.sort_values(["inner_window", "outer_window"], ascending=False).itertuples():
        lines.append(
            f"| {row.inner_window} | {row.outer_window} | "
            f"{row.sharpe_rf_excess_STANDARD:.4f} | {row.port_cagr:.2%} | "
            f"{row.vol_annual:.2%} | {row.mdd:.2%} | {row.weight_core_mean:.3f} | "
            f"{row.outer_weight_turnover_mean:.3f} |"
        )
    all_grid_rows = inference.loc[inference["family"].eq("all_grid_vs_36_36")]
    lines += [
        "",
        "## 推断纪律",
        "",
        f"15 个挑战格均完成配对 {BLOCK} 月区块 bootstrap（{NBOOT} 次）和 BH 辅助校正；"
        f"四臂交互共 {len(interactions)} 个。早晚段、逐年与滚动 36 月结果另表落盘。",
        "双侧概率是 bootstrap 分布跨零的 sign-tail frequency，不是居中零假设 p 值。",
        "",
        "本报告是开发期历史上的机制与敏感性分析。2015–2025 不是未观察独立样本；"
        "IPCA 的 RESTATED 边界、融资及借券假设仍然存在。",
        "",
        f"主比较行数：{len(all_grid_rows)}。二级 reest=3/12 结果在独立表中，不混入主结论。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_dry() -> int:
    validate_registry()
    index = pd.date_range("2000-01-31", periods=132, freq="ME")
    rng = np.random.default_rng(SEED)
    base = rng.normal(size=(len(index), len(p04.LEGS)))
    scale = np.array([0.025, 0.035, 0.045, 0.055, 0.065])
    base[:80] *= scale
    base[80:] *= scale[::-1]
    legs = pd.DataFrame(base, index=index, columns=p04.LEGS)
    weights = {}
    for outer in WINDOWS:
        value = allocate_outer(legs, outer)
        validate_outer_weights(legs, value, outer, WARMUP, PRIMARY_REEST)
        risk = outer_decision_diagnostics(legs, value, outer, WARMUP, PRIMARY_REEST)
        sums = risk.groupby("decision_date")["risk_contribution"].sum()
        np.testing.assert_allclose(sums, 1.0, atol=1e-10, rtol=0.0)
        weights[outer] = value
    live = slice(WARMUP, None)
    if np.array_equal(weights[12].iloc[live].to_numpy(),
                      weights[36].iloc[live].to_numpy()):
        raise RuntimeError("mutation gate failed: outer 12 and 36 are indistinguishable")
    changed = legs.copy()
    changed.iloc[100:] *= 1000.0
    before = allocate_outer(legs, 18)
    after = allocate_outer(changed, 18)
    pd.testing.assert_frame_equal(before.iloc[:101], after.iloc[:101], check_exact=True)
    x = rng.normal(0.005, 0.02, EXPECTED_N)
    identity = prior.block_bootstrap(x, x, x, x, nboot=100, block=BLOCK, seed=SEED)
    if identity["d_sharpe"] != 0 or identity["d_sharpe_p_boot"] != 1:
        raise RuntimeError("paired bootstrap identity failed")
    print("[dry] registry, window propagation, past-only, rebalance, RC and mutation gates passed")
    return 0


def run_full(outdir: Path, force: bool) -> int:
    validate_registry()
    review_gate = _verify_review_gate()
    outdir = Path(outdir)
    outdir.parent.mkdir(parents=True, exist_ok=True)
    _guard_outputs(outdir, force)
    input_snapshot = _snapshot_registered_inputs()
    _assert_review_snapshot_matches_gate(review_gate, input_snapshot)
    with tempfile.TemporaryDirectory(
        prefix=".window_layer_core_audit_", dir=outdir.parent
    ) as core_audit_name:
        return _run_full_pipeline(
            outdir, force, review_gate, Path(core_audit_name), input_snapshot
        )


def _run_full_pipeline(outdir: Path, force: bool, review_gate: dict,
                       core_audit_stage: Path,
                       input_snapshot: list[dict]) -> int:
    print("[1/7] one serial CRSP build for four internal windows", flush=True)
    built = build_internal_variants()
    rf_m = p01.rf_monthly(p01.load_rf_daily())
    cap_cfg = p04.load_capital_config()

    legs_by_inner = {}
    holdings_by_inner = {}
    signal_by_inner = {}
    baseline_noncore = None
    baseline_holdings = None
    component_returns_reference = None
    diagnostics_by_inner = {}
    noncore_holdings_exact = True
    for inner, build_spec in INNER_SPECS.items():
        legs_all, _, holdings, diagnostics = built[build_spec]
        legs = legs_all.loc[p04.LEG_START:, p04.LEGS].dropna()
        if legs.isna().any().any() or not legs.index.is_unique:
            raise RuntimeError(f"invalid five-leg return frame for inner={inner}")
        if baseline_noncore is None:
            baseline_noncore = legs[p04.LEGS[1:]].copy()
            baseline_holdings = holdings
        else:
            pd.testing.assert_frame_equal(
                legs[p04.LEGS[1:]], baseline_noncore, check_exact=True
            )
            noncore_holdings_exact &= validate_noncore_holdings(
                baseline_holdings, holdings
            )
        legs_by_inner[inner] = legs
        holdings_by_inner[inner] = holdings
        diagnostics_by_inner[inner] = diagnostics
        signal_by_inner[inner] = diagnostics["core_signal_weights"]
        component_returns = diagnostics["core_component_returns"][["m", "i", "h"]]
        if component_returns_reference is None:
            component_returns_reference = component_returns.copy()
        else:
            pd.testing.assert_frame_equal(
                component_returns, component_returns_reference, check_exact=True
            )
    raw_core_by_inner = stage_core_audit_artifacts(
        diagnostics_by_inner, core_audit_stage
    )
    for diagnostic in diagnostics_by_inner.values():
        diagnostic.clear()
    del diagnostics_by_inner
    internal_distinct = validate_internal_distinctness(
        legs_by_inner, signal_by_inner
    )

    print("[2/7] outer allocations, exact-window gates and PB ledgers", flush=True)
    weight_cache = allocate_grid(legs_by_inner)
    summary_rows = []
    monthly_frames = []
    exposure_frames = []
    path_diagnostic_frames = []
    outer_frames = []
    risk_frames = []
    baseline_formal = None
    formal_dates = None
    baseline_checks = None

    for inner, outer, reest in all_grid():
        legs = legs_by_inner[inner]
        holdings = holdings_by_inner[inner]
        signal_weights = signal_by_inner[inner]
        weights = weight_cache[(inner, outer, reest)]
        validate_outer_weights(legs, weights, outer, WARMUP, reest)
        risk_all = outer_decision_diagnostics(legs, weights, outer, WARMUP, reest)
        exposures = p03.exposure_from_books(holdings, weights, cost=p04.COST)
        ledger_indexed, _ = p03.build_ledger(exposures, rf_m, cap_cfg)
        ledger = ledger_indexed.reset_index()
        ledger = _add_core_exposures(ledger, holdings, weights)
        formal = main_window(ledger)
        if baseline_formal is None:
            baseline_formal = formal.copy()
            formal_dates = pd.DatetimeIndex(formal["formation_date"])
            baseline_checks = _verify_frozen_baseline(ledger, weights)
        else:
            _same_months_and_rf(formal, baseline_formal,
                                spec_id(inner, outer, reest))

        risk = risk_all.loc[
            pd.to_datetime(risk_all["decision_date"]).isin(formal_dates)
        ].copy()
        if risk.empty:
            raise RuntimeError("formal risk-contribution diagnostics are empty")
        metrics = _metrics_from_ledger(ledger)
        diagnostics, path_diagnostics = _path_diagnostics(
            holdings, legs, weights, signal_weights, ledger, risk
        )
        summary_rows.append({
            "spec_id": spec_id(inner, outer, reest),
            "analysis_tier": "primary" if reest == PRIMARY_REEST else "reest_sensitivity",
            "inner_window": inner,
            "outer_window": outer,
            "warmup": WARMUP,
            "reest": reest,
            "inner_min_obs": INNER_MIN_OBS[inner],
            **metrics,
            **diagnostics,
        })

        meta = {
            "spec_id": spec_id(inner, outer, reest),
            "analysis_tier": "primary" if reest == PRIMARY_REEST else "reest_sensitivity",
            "inner_window": inner,
            "outer_window": outer,
            "warmup": WARMUP,
            "reest": reest,
        }
        monthly = formal.copy()
        for position, (key, value) in enumerate(meta.items()):
            monthly.insert(position, key, value)
        monthly_frames.append(monthly)

        exposure_out = exposures.reindex(formal_dates).reset_index().rename(
            columns={exposures.index.name or "index": "formation_date"}
        )
        if exposure_out.isna().any().any():
            raise RuntimeError("formal saved exposures contain missing values")
        for position, (key, value) in enumerate(meta.items()):
            exposure_out.insert(position, key, value)
        exposure_frames.append(exposure_out)

        for position, (key, value) in enumerate(meta.items()):
            path_diagnostics.insert(position, key, value)
        path_diagnostic_frames.append(path_diagnostics)

        wout = weights.reindex(formal_dates).reset_index().rename(
            columns={weights.index.name or "index": "formation_date"}
        )
        for position, (key, value) in enumerate(meta.items()):
            wout.insert(position, key, value)
        outer_frames.append(wout)

        risk_out = risk_all.copy()
        risk_out["is_formal_window"] = pd.to_datetime(
            risk_out["decision_date"]
        ).isin(formal_dates)
        for position, (key, value) in enumerate(meta.items()):
            risk_out.insert(position, key, value)
        risk_frames.append(risk_out)

    summary = pd.DataFrame(summary_rows)
    monthly = pd.concat(monthly_frames, ignore_index=True)
    exposures = pd.concat(exposure_frames, ignore_index=True)
    path_diagnostics = pd.concat(path_diagnostic_frames, ignore_index=True)
    outer_weights = pd.concat(outer_frames, ignore_index=True)
    outer_risk = pd.concat(risk_frames, ignore_index=True)
    baseline_core_weight = {
        reest: float(summary.loc[
            summary["inner_window"].eq(36)
            & summary["outer_window"].eq(36)
            & summary["reest"].eq(reest),
            "weight_core_mean",
        ].iloc[0])
        for reest in ALL_REEST
    }
    summary["delta_weight_core_mean_vs_36_36_same_reest"] = [
        row.weight_core_mean - baseline_core_weight[row.reest]
        for row in summary.itertuples()
    ]
    if (len(summary) != 48 or len(monthly) != 48 * EXPECTED_N
            or len(exposures) != 48 * EXPECTED_N
            or len(path_diagnostics) != 48 * EXPECTED_N):
        raise RuntimeError("full result matrix is incomplete")
    if int(summary["margin_violations"].sum()) != 0:
        raise RuntimeError("at least one path has a margin violation")
    residual_cols = [column for column in summary if column.startswith("max_abs_resid_")]
    if summary[residual_cols].to_numpy(float).max() >= p04.RECON_TOL:
        raise RuntimeError("PB reconciliation residual exceeds tolerance")

    print("[3/7] warmup invariance and internal-weight outputs", flush=True)
    warmup = warmup_invariance(legs_by_inner, weight_cache, formal_dates)
    leg_return_frames = []
    signal_frames = []
    for inner in WINDOWS:
        leg_frame = legs_by_inner[inner].reset_index().rename(
            columns={legs_by_inner[inner].index.name or "index": "formation_date"}
        )
        leg_frame.insert(0, "inner_window", inner)
        leg_return_frames.append(leg_frame)
        frame = signal_by_inner[inner].reset_index().rename(
            columns={signal_by_inner[inner].index.name or "index": "formation_date"}
        )
        frame.insert(0, "inner_min_obs", INNER_MIN_OBS[inner])
        frame.insert(0, "inner_window", inner)
        formal_signal = signal_by_inner[inner].reindex(formal_dates)
        if formal_signal[["m", "i", "h"]].isna().any().any():
            raise RuntimeError(f"formal core signal weights contain NaN for inner={inner}")
        signal_frames.append(frame)
    leg_returns = pd.concat(leg_return_frames, ignore_index=True)
    signal_weights = pd.concat(signal_frames, ignore_index=True)
    signal_component_returns = component_returns_reference.reset_index().rename(
        columns={component_returns_reference.index.name or "index": "formation_date"}
    )
    book_map, book_months, book_vectors = serialize_audit_books(
        holdings_by_inner, raw_core_by_inner
    )

    print("[4/7] primary, interaction, re-estimation and stability inference", flush=True)
    main_inference = build_main_inference(monthly)
    interactions = build_interactions(monthly, outer_weights)
    reest_inference = build_reest_inference(monthly)
    annual, rolling36 = build_direction_tables(monthly)

    print("[5/7] staging all auditable artifacts", flush=True)
    outdir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".window_layer_stage_", dir=outdir.parent))
    try:
        frames = {
            "window_layer_summary.csv": summary,
            "window_layer_monthly.csv": monthly,
            "window_layer_exposures.csv": exposures,
            "window_layer_path_diagnostics.csv": path_diagnostics,
            "window_layer_leg_returns.csv": leg_returns,
            "window_layer_outer_weights.csv": outer_weights,
            "window_layer_outer_risk.csv": outer_risk,
            "window_layer_signal_weights.csv": signal_weights,
            "window_layer_signal_component_returns.csv": signal_component_returns,
            "window_layer_book_map.csv": book_map,
            "window_layer_book_months.csv": book_months,
            "window_layer_main_inference.csv": main_inference,
            "window_layer_interactions.csv": interactions,
            "window_layer_reest_sensitivity.csv": reest_inference,
            "window_layer_annual_direction.csv": annual,
            "window_layer_rolling36_direction.csv": rolling36,
            "window_layer_warmup_invariance.csv": warmup,
        }
        for name, frame in frames.items():
            frame.to_csv(staging / name, index=False)
        for name in CORE_AUDIT_OUTPUTS:
            source = core_audit_stage / name
            if not source.is_file():
                raise RuntimeError(f"missing staged Core audit artifact: {name}")
            shutil.copy2(source, staging / name)
        book_vectors.to_parquet(
            staging / "window_layer_book_vectors.parquet", index=False,
            compression="zstd",
        )
        _write_report(summary, main_inference, interactions, staging / OUTPUTS[-2])
        manifest = {
            "version": VERSION,
            "git_commit": _git_commit(),
            "formal_window": ["2015-02", "2025-12", EXPECTED_N],
            "primary_grid": {
                "inner_windows": list(WINDOWS),
                "outer_windows": list(WINDOWS),
                "warmup": WARMUP,
                "reest": PRIMARY_REEST,
                "n_paths": 16,
            },
            "reest_sensitivity": list(SENSITIVITY_REEST),
            "inner_min_observations": INNER_MIN_OBS,
            "fixed_parameters": {
                "inner_method": "inverse_volatility",
                "inner_cap": INNER_CAP,
                "stock_weighting": "equal",
                "small_band": "1001-3000",
                "core_target_vol_daily_window": 126,
                "core_target_vol_annual": 0.12,
                "core_leverage_cap": 1.5,
                "core_beta_window_months": 36,
                "legs": p04.LEGS,
                "trading_cost": p04.COST,
                "capital_config": vars(cap_cfg),
                "rf_semantics": "daily Ken French RF compounded to realized natural month",
                "execution_clocks": dict(BOOK_EXECUTION_CLOCKS),
            },
            "environment": _environment_record(),
            "bootstrap": {
                "n": NBOOT,
                "block": BLOCK,
                "seed": SEED,
                "probability_semantics": (
                    "two-sided sign-tail frequency of the paired block-bootstrap "
                    "distribution; not a centered-null bootstrap p-value"
                ),
                "bh_semantics": "auxiliary adjustment of sign-tail probabilities",
            },
            "hard_checks": {
                **baseline_checks,
                "n_summary_paths": int(len(summary)),
                "n_primary_paths": int(summary["reest"].eq(PRIMARY_REEST).sum()),
                "n_formal_monthly_rows": int(len(monthly)),
                "all_margin_violations": int(summary["margin_violations"].sum()),
                "max_pb_residual": float(
                    np.abs(summary[residual_cols].to_numpy(float)).max()
                ),
                "warmup_exact_all": bool(warmup["exact_equal_formal"].all()),
                "noncore_returns_exact_across_inner": True,
                "noncore_holdings_exact_across_inner": bool(noncore_holdings_exact),
                "internal_variants_distinct_from_36": bool(internal_distinct),
                "review_gate_status": review_gate["status"],
                "review_gate_input_count": len(REVIEW_GATE_INPUTS),
                "manifest_input_count": len(MANIFEST_INPUTS),
                "registered_book_count": len(BOOK_EXECUTION_CLOCKS),
            },
            "inputs": input_snapshot,
            "outputs": {
                name: {**_record(staging / name), "path": str(outdir / name)}
                for name in OUTPUTS[:-1]
            },
            "caveats": [
                "2015-2025 is repeatedly observed development history, not untouched OOS",
                "IPCA provenance includes RESTATED rather than strict as-reported fundamentals",
                "borrow and financing inputs remain research assumptions",
                "reest sensitivity is secondary and is not pooled with the primary 4x4",
                "core sleeve notionals are before cross-leg netting and are not a unique allocation of netted portfolio exposure",
            ],
        }
        (staging / OUTPUTS[-1]).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        _assert_registered_inputs_unchanged(input_snapshot)
        _publish(staging, outdir, force)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        del built

    print("[6/7] artifacts published; saved-output independent audit is mandatory", flush=True)
    print(summary.loc[summary["reest"].eq(PRIMARY_REEST), [
        "inner_window", "outer_window", "sharpe_rf_excess_STANDARD",
        "port_cagr", "mdd", "weight_core_mean"
    ]].sort_values(["inner_window", "outer_window"], ascending=False).to_string(index=False),
          flush=True)
    print("[7/7] computation ended; do not treat as accepted before independent audit", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--full", action="store_true")
    parser.add_argument("--outdir", type=Path, default=HERE)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    return run_dry() if args.dry_run else run_full(args.outdir, args.force)


if __name__ == "__main__":
    raise SystemExit(main())
