"""IBES forecast-snapshot features for an auditable stock-month research screen.

This module does not create portfolio returns or run a backtest. In particular,
`ibes_eps.actual` and its announcement dates are attached to *historical*
forecast rows, often from the future. They are deliberately never loaded.
`ibes_actuals.parquet` has no EPS measure; an EPS surprise needs a separate,
verified as-of actuals and split/unit reconciliation before implementation.

The input Parquet is ordered by permno. We check this at runtime, process one
security at a time, and read only the required columns in bounded batches.
Formation dates must be the actual last trading days of the research universe;
a source snapshot dated after that close cannot enter the month's signal.
The output is a research signal, not an executable portfolio target.
"""
from __future__ import annotations

from collections.abc import Iterator

import pandas as pd

from data_loader import iter_parquet_slice

SOURCE = "AlphaLAB_US_Data/IBES/ibes_eps.parquet"
COLUMNS = ["permno", "statpers", "fiscalp", "fpedats", "numest",
           "numup", "numdown", "meanest", "stdev", "score"]
OUT_COLS = ["permno", "signal_month", "source_date", "forecast_period_end",
            "revision_breadth", "neg_dispersion", "analyst_count"]
MAX_FISCAL_HORIZON_DAYS = 120
MIN_ANALYSTS_DISPERSION = 3
MIN_ABS_MEAN_EPS = 0.10


def _decisions_by_month(decisions: pd.DatetimeIndex) -> dict[pd.Period, pd.Timestamp]:
    dates = pd.DatetimeIndex(decisions).normalize().sort_values().unique()
    if len(dates) == 0 or dates.hasnans:
        raise ValueError("Supply nonempty, non-null actual trading-day decisions")
    months = dates.to_period("M")
    if months.has_duplicates:
        raise ValueError("Supply exactly one decision/trading-day close per month")
    return dict(zip(months, dates, strict=True))


def _one_security(rows: pd.DataFrame, decisions: dict,
                  max_link_score: int | None = None) -> pd.DataFrame:
    """Keep the most recent visible QTR snapshot and its nearest fiscal period."""
    q = rows.loc[rows["fiscalp"].eq("QTR"), COLUMNS].copy()
    if max_link_score is not None:
        q = q.loc[q["score"].le(max_link_score)]
    q["statpers"] = pd.to_datetime(q["statpers"])
    q["fpedats"] = pd.to_datetime(q["fpedats"])
    q = q.dropna(subset=["statpers", "fpedats", "meanest"])
    q = q.loc[q["fpedats"].ge(q["statpers"])
              & q["fpedats"].le(q["statpers"] + pd.Timedelta(days=MAX_FISCAL_HORIZON_DAYS))]
    if q.empty:
        return pd.DataFrame(columns=OUT_COLS)

    # Two conflicting values for one security/snapshot/fiscal period are
    # ambiguous; retaining whichever happened to appear first would be silent.
    keys = ["statpers", "fpedats"]
    values = ["numest", "numup", "numdown", "meanest", "stdev"]
    conflicting = q.groupby(keys, sort=False)[values].nunique(dropna=False).gt(1).any(axis=1)
    if conflicting.any():
        row_keys = pd.MultiIndex.from_frame(q[keys])
        q = q.loc[~row_keys.isin(conflicting.index[conflicting])]
    q = q.drop_duplicates(keys)
    if q.empty:
        return pd.DataFrame(columns=OUT_COLS)

    q["signal_month"] = q["statpers"].dt.to_period("M").map(decisions)
    # Date-only snapshots may have arrived after the decision-day close.
    q = q.loc[q["signal_month"].notna()
              & q["statpers"].lt(q["signal_month"])]
    if q.empty:
        return pd.DataFrame(columns=OUT_COLS)
    q = q.sort_values(["signal_month", "statpers", "fpedats"],
                      ascending=[True, False, True])
    q = q.drop_duplicates("signal_month", keep="first")

    n = pd.to_numeric(q["numest"], errors="coerce")
    up = pd.to_numeric(q["numup"], errors="coerce")
    down = pd.to_numeric(q["numdown"], errors="coerce")
    mean = pd.to_numeric(q["meanest"], errors="coerce")
    sd = pd.to_numeric(q["stdev"], errors="coerce")

    # Count-based revision direction avoids comparing raw EPS levels across
    # splits. Dispersion is exploratory: near-zero mean EPS is excluded and
    # share-basis inconsistencies still need an independent source check.
    # The IBES adjusted/unadjusted share basis is not documented in this
    # extract; treat this feature as exploratory pending that check.
    breadth = ((up - down) / n).clip(-1, 1)
    breadth = breadth.where(n.ge(2) & up.ge(0) & down.ge(0))
    dispersion = sd / mean.abs()
    dispersion = dispersion.where(n.ge(MIN_ANALYSTS_DISPERSION)
                                  & mean.abs().ge(MIN_ABS_MEAN_EPS) & sd.ge(0))
    out = pd.DataFrame({
        "permno": q["permno"].astype("int64"),
        "signal_month": q["signal_month"],
        "source_date": q["statpers"],
        "forecast_period_end": q["fpedats"],
        "revision_breadth": breadth,
        "neg_dispersion": -dispersion,
        "analyst_count": n,
    })
    return (out.dropna(subset=["revision_breadth", "neg_dispersion"], how="all")
            .reset_index(drop=True)[OUT_COLS])


def iter_ibes_monthly(
    decisions: pd.DatetimeIndex, *, batch_size: int = 100_000,
    max_link_score: int | None = None,
) -> Iterator[pd.DataFrame]:
    """Yield one security's PIT monthly features at a time (bounded input RAM).

    `signal_month` is an actual close formation date; use the next eligible
    trading-day close for a delayed backtest. No observations are forward-filled
    across months. `source_date < signal_month` is guaranteed by construction.
    Revision breadth is signed (up minus down)/analyst count; `neg_dispersion`
    is the negative of forecast standard deviation / absolute mean EPS.
    Neither a historical EPS actual nor a revised fiscal actual is used.
    Optional link-quality filtering occurs before selecting the latest snapshot.
    """
    if max_link_score is not None and max_link_score < 0:
        raise ValueError("max_link_score must be non-negative")
    decision_map = _decisions_by_month(decisions)
    start = min(decision_map).start_time
    end = max(decision_map.values())
    active_id = None
    carry = []
    for chunk in iter_parquet_slice(
        SOURCE, columns=COLUMNS, date_column="statpers", start=start,
        end=end, batch_size=batch_size,
    ):
        if not chunk["permno"].is_monotonic_increasing:
            raise ValueError("IBES input not ordered by permno; streaming group invalid")
        if active_id is not None and int(chunk["permno"].iloc[0]) < active_id:
            raise ValueError("IBES permno order reversed across batches")
        for security, group in chunk.groupby("permno", sort=False):
            security = int(security)
            if active_id is not None and security != active_id:
                out = _one_security(pd.concat(carry, ignore_index=True), decision_map,
                                    max_link_score)
                if not out.empty:
                    yield out
                carry.clear()
            active_id = security
            carry.append(group)
    if carry:
        out = _one_security(pd.concat(carry, ignore_index=True), decision_map,
                            max_link_score)
        if not out.empty:
            yield out


def build_ibes_monthly(decisions: pd.DatetimeIndex,
                       *, batch_size: int = 100_000,
                       max_link_score: int | None = None) -> pd.DataFrame:
    """Convenience long panel; output memory grows with number of stock-months.

    For low-memory streaming consumers, iterate `iter_ibes_monthly` instead.
    Pass `d.rebal` from the canonical CRSP `FactorData` object.
    """
    pieces = list(iter_ibes_monthly(decisions, batch_size=batch_size,
                                    max_link_score=max_link_score))
    if not pieces:
        return pd.DataFrame(columns=OUT_COLS)
    return pd.concat(pieces, ignore_index=True)
