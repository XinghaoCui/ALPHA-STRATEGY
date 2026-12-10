"""Lightweight source-level audit of conflicting fixed-FPI IBES snapshots.

This scan does not load CRSP, build portfolios, or save security-level rows.
Run only after independent targeted review.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from data_loader import iter_parquet_slice

ROOT = Path(__file__).resolve().parent
SOURCE = "AlphaLAB_US_Data/IBES/ibes_eps.parquet"
OUT = ROOT / "results" / "new_data_alpha_20261208" / "h10_fpi_conflict_audit.csv"
START, END = "2010-01-29", "2025-12-31"
BATCH_SIZE = 100_000
SPECS = {
    "ann_fpi1": ("ANN", "1"),
    "ann_fpi2": ("ANN", "2"),
    "qtr_fpi6": ("QTR", "6"),
    "qtr_fpi7": ("QTR", "7"),
}
COLUMNS = ["permno", "statpers", "fiscalp", "fpi", "fpedats", "numest",
           "numup", "numdown", "meanest", "stdev", "score"]
CONFLICT_FIELDS = ["numest", "numup", "numdown", "meanest", "stdev"]
KEY_FIELDS = ["statpers", "fpedats"]


def _empty_counts() -> dict[str, int]:
    return {
        "source_rows": 0,
        "valid_date_rows": 0,
        "snapshot_groups": 0,
        "conflicting_snapshot_groups": 0,
        "conflicting_source_rows": 0,
        "identical_duplicate_extra_rows": 0,
        "retained_snapshot_groups": 0,
    }


def _count_security(rows: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Mirror H10's fixed-FPI validity and conflict keys for one security."""
    out = {name: _empty_counts() for name in SPECS}
    for name, (fiscalp, fpi) in SPECS.items():
        q = rows.loc[
            rows["fiscalp"].astype("string").eq(fiscalp)
            & rows["fpi"].astype("string").eq(fpi), COLUMNS
        ].copy()
        out[name]["source_rows"] += len(q)
        if q.empty:
            continue
        q["statpers"] = pd.to_datetime(q["statpers"], errors="coerce")
        q["fpedats"] = pd.to_datetime(q["fpedats"], errors="coerce")
        q = q.dropna(subset=KEY_FIELDS)
        q = q.loc[q["fpedats"].ge(q["statpers"])]
        out[name]["valid_date_rows"] += len(q)
        if q.empty:
            continue

        sizes = q.groupby(KEY_FIELDS, sort=False, dropna=False).size()
        varying = (q.groupby(KEY_FIELDS, sort=False, dropna=False)[CONFLICT_FIELDS]
                   .nunique(dropna=False).gt(1).any(axis=1))
        if not sizes.index.equals(varying.index):
            raise AssertionError("snapshot grouping keys differ")
        conflict_groups = int(varying.sum())
        out[name]["snapshot_groups"] += len(sizes)
        out[name]["conflicting_snapshot_groups"] += conflict_groups
        out[name]["conflicting_source_rows"] += int(sizes.loc[varying].sum())
        clean_sizes = sizes.loc[~varying]
        out[name]["identical_duplicate_extra_rows"] += int((clean_sizes - 1).clip(lower=0).sum())
        out[name]["retained_snapshot_groups"] += int((~varying).sum())
    return out


def _merge_counts(total: dict[str, dict[str, int]],
                  part: dict[str, dict[str, int]]) -> None:
    for name in SPECS:
        for metric, value in part[name].items():
            total[name][metric] += int(value)


def _selftest() -> None:
    base = {
        "permno": [101, 101, 101, 101],
        "statpers": pd.to_datetime(["2020-01-15"] * 4),
        "fiscalp": ["ANN"] * 4,
        "fpi": ["1"] * 4,
        "fpedats": pd.to_datetime(["2020-12-31"] * 4),
        "numest": [4, 4, 4, 4],
        "numup": [2, 2, 3, 2],
        "numdown": [1, 1, 1, 1],
        "meanest": [1.0, 1.0, 1.0, 1.0],
        "stdev": [0.2, 0.2, 0.2, 0.2],
        "score": [1, 1, 1, 1],
    }
    got = _count_security(pd.DataFrame(base))["ann_fpi1"]
    assert got["source_rows"] == 4
    assert got["snapshot_groups"] == 1
    assert got["conflicting_snapshot_groups"] == 1
    assert got["conflicting_source_rows"] == 4
    assert got["retained_snapshot_groups"] == 0

    duplicate = pd.DataFrame(base).iloc[[0, 1]].copy()
    got = _count_security(duplicate)["ann_fpi1"]
    assert got["snapshot_groups"] == 1
    assert got["conflicting_snapshot_groups"] == 0
    assert got["identical_duplicate_extra_rows"] == 1
    assert got["retained_snapshot_groups"] == 1

    invalid = pd.DataFrame(base).iloc[[0]].copy()
    invalid.loc[:, "fpedats"] = pd.Timestamp("2019-12-31")
    got = _count_security(invalid)["ann_fpi1"]
    assert got["source_rows"] == 1
    assert got["valid_date_rows"] == 0
    assert got["snapshot_groups"] == 0
    print("H10 conflict audit synthetic tests: PASS", flush=True)


def run() -> None:
    _selftest()
    totals = {name: _empty_counts() for name in SPECS}
    scan_rows = 0
    securities = 0
    active_id: int | None = None
    carry: list[pd.DataFrame] = []

    def consume(security_rows: list[pd.DataFrame]) -> None:
        nonlocal securities
        if not security_rows:
            return
        frame = pd.concat(security_rows, ignore_index=True)
        _merge_counts(totals, _count_security(frame))
        securities += 1

    for chunk in iter_parquet_slice(
        SOURCE, columns=COLUMNS, date_column="statpers", start=START, end=END,
        batch_size=BATCH_SIZE,
    ):
        scan_rows += len(chunk)
        if chunk["permno"].isna().any():
            raise ValueError("IBES source contains missing permno in the bounded scan")
        if not chunk["permno"].is_monotonic_increasing:
            raise ValueError("IBES input is not ordered by permno")
        if active_id is not None and int(chunk["permno"].iloc[0]) < active_id:
            raise ValueError("IBES permno order reversed across batches")
        for security, group in chunk.groupby("permno", sort=False):
            security = int(security)
            if active_id is not None and security != active_id:
                consume(carry)
                carry.clear()
            active_id = security
            carry.append(group)
    consume(carry)

    rows = []
    for name, metrics in totals.items():
        rows.append({"spec": name, "scan_start": START, "scan_end": END,
                     "source_scan_rows": scan_rows,
                     "securities_scanned": securities, **metrics})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"scanned_rows={scan_rows}; securities={securities}; output={OUT}", flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
