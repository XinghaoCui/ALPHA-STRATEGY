"""H10 fixed-I/B/E/S-FPI revision breadth with fiscal-period-reset smoothing.

Uses one CRSP process, bounded scans, no stock-level research output, and frozen
H8 total-capital controls. Run only after an independent targeted code review.
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIVE = ROOT / "results" / "fiveleg_improvement_20261201"
MARKET = ROOT / "results" / "market_outperformance_20261127"
OUT = ROOT / "results" / "new_data_alpha_20261208"
H8_MONTHLY = OUT / "h8_replacement_monthly.csv"
H8_COUNTS = OUT / "h8_replacement_counts.csv"
H7_COUNTS = OUT / "h7_target_counts.csv"
H8_C1 = FIVE / "c1_monthly.csv"
IBES_SOURCE = "AlphaLAB_US_Data/IBES/ibes_eps.parquet"
COST = 0.001
BEGIN, END = pd.Timestamp("2015-01-01"), pd.Timestamp("2025-10-31")
EXPECTED_MONTHS = 130
SPECS = {
    "ann_fpi1": ("ANN", "1"),
    "ann_fpi2": ("ANN", "2"),
    "qtr_fpi6": ("QTR", "6"),
    "qtr_fpi7": ("QTR", "7"),
}
COLUMNS = ["permno", "statpers", "fiscalp", "fpi", "fpedats", "numest",
           "numup", "numdown", "meanest", "stdev", "score"]

sys.path[:0] = [str(FIVE), str(MARKET)]

import b4_quality_core as b4
import c1_capital_efficient as c1
import p01_baseline as p01
import p03_capital_ledger as p03
import exp_combo_methods as ecm
from benchmark import ff_monthly
from data_loader import iter_parquet_slice
from factors import prepare
from holdings_ledger import Month, combined_net, target_book
from research_ibes_fiveleg_ablation import ibes_target, paired_capital_bootstrap
from research_ibes_insider_h7 import annual_stats
from research_ibes_small_replacement_h8 import fixed_allocations, signal_books

LEGS = tuple(p01.LEGS)


def _one_security_fpi(rows: pd.DataFrame, decisions: dict,
                      fiscalp: str, fpi: str) -> pd.DataFrame:
    """One security's monthly breadth and target-period end for one fixed FPI."""
    q = rows.loc[rows["fiscalp"].astype("string").eq(fiscalp)
                 & rows["fpi"].astype("string").eq(fpi), COLUMNS].copy()
    if q.empty:
        return pd.DataFrame(columns=("signal_month", "source_date", "forecast_period_end",
                                     "revision_breadth", "analyst_count"))
    q["statpers"] = pd.to_datetime(q["statpers"], errors="coerce")
    q["fpedats"] = pd.to_datetime(q["fpedats"], errors="coerce")
    q = q.dropna(subset=["statpers", "fpedats"])
    q = q.loc[q["fpedats"].ge(q["statpers"])]
    if q.empty:
        return pd.DataFrame(columns=("signal_month", "source_date", "forecast_period_end",
                                     "revision_breadth", "analyst_count"))

    keys = ["statpers", "fpedats"]
    values = ["numest", "numup", "numdown", "meanest", "stdev"]
    conflicting = (q.groupby(keys, sort=False)[values].nunique(dropna=False)
                   .gt(1).any(axis=1))
    if conflicting.any():
        row_keys = pd.MultiIndex.from_frame(q[keys])
        bad = conflicting.index[conflicting]
        q = q.loc[~row_keys.isin(bad)]
    q = q.drop_duplicates(keys)
    if q.empty:
        return pd.DataFrame(columns=("signal_month", "source_date", "forecast_period_end",
                                     "revision_breadth", "analyst_count"))

    q["signal_month"] = q["statpers"].dt.to_period("M").map(decisions)
    q = q.loc[q["signal_month"].notna()
              & q["statpers"].lt(q["signal_month"])]
    if q.empty:
        return pd.DataFrame(columns=("signal_month", "source_date", "forecast_period_end",
                                     "revision_breadth", "analyst_count"))
    q = (q.sort_values(["signal_month", "statpers"], ascending=[True, False])
         .drop_duplicates("signal_month", keep="first"))
    n = pd.to_numeric(q["numest"], errors="coerce")
    up = pd.to_numeric(q["numup"], errors="coerce")
    down = pd.to_numeric(q["numdown"], errors="coerce")
    valid = n.ge(2) & n.gt(0) & up.notna() & down.notna()
    breadth = ((up - down) / n).where(valid)
    out = pd.DataFrame({
        "signal_month": q["signal_month"],
        "source_date": q["statpers"],
        "forecast_period_end": q["fpedats"],
        "revision_breadth": breadth,
        "analyst_count": n,
    }).dropna(subset=["revision_breadth"])
    if out["signal_month"].duplicated().any():
        raise AssertionError("fixed FPI produced multiple observations per security-month")
    if not out["source_date"].lt(out["signal_month"]).all():
        raise AssertionError("fixed FPI snapshot is not strictly available before close")
    return out.reset_index(drop=True)


def _same_period_rolling(raw: pd.DataFrame, fpedats: pd.DataFrame,
                         window: int = 6, min_periods: int = 3) -> pd.DataFrame:
    """Mean over the last `window` decision months, resetting at fpedats changes.

    Missing current-month breadth stays missing. Period labels may be carried
    only to identify the active forecast target; signal values are never filled.
    """
    if (window < 1 or min_periods < 1 or min_periods > window
            or not raw.index.equals(fpedats.index)
            or not raw.columns.equals(fpedats.columns)):
        raise ValueError("invalid rolling inputs")
    if raw.empty:
        return raw.copy()
    period = fpedats.ffill()
    segment = period.ne(period.shift()).cumsum().to_numpy(dtype=np.int64)
    values = raw.to_numpy(dtype=float)
    out = np.full(values.shape, np.nan, dtype=float)
    for end in range(len(raw)):
        lo = max(0, end - window + 1)
        same_target = segment[lo:end + 1] == segment[end][None, :]
        block = values[lo:end + 1]
        valid = same_target & np.isfinite(block)
        count = valid.sum(axis=0)
        sums = np.where(valid, block, 0.0).sum(axis=0)
        ok = np.isfinite(values[end]) & (count >= min_periods)
        out[end, ok] = sums[ok] / count[ok]
    return pd.DataFrame(out, index=raw.index, columns=raw.columns)


def build_fpi_matrices(decisions: pd.DatetimeIndex,
                       permnos: list[int], *, batch_size: int = 100_000
                       ) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, int]]:
    """One bounded IBES scan; return one breadth/period matrix per fixed FPI."""
    dates = pd.DatetimeIndex(decisions).normalize().sort_values().unique()
    if len(dates) != len(decisions) or dates.hasnans:
        raise ValueError("decisions must be unique valid monthly trading dates")
    if dates.to_period("M").has_duplicates:
        raise ValueError("one decision close per calendar month is required")
    decision_map = dict(zip(dates.to_period("M"), dates, strict=True))
    raw = {name: pd.DataFrame(np.nan, index=dates, columns=permnos, dtype=float)
           for name in SPECS}
    periods = {name: pd.DataFrame(pd.NaT, index=dates, columns=permnos,
                                  dtype="datetime64[ns]") for name in SPECS}
    audit = {"source_rows": 0, "securities_seen": 0, "valid_months": 0,
             "out_of_universe_securities": 0}
    active_id = None
    carry: list[pd.DataFrame] = []
    columns = COLUMNS

    def consume(security: int, chunks: list[pd.DataFrame]) -> None:
        if security not in raw[next(iter(SPECS))].columns:
            audit["out_of_universe_securities"] += 1
            return
        group = pd.concat(chunks, ignore_index=True)
        audit["securities_seen"] += 1
        for name, (fiscalp, fpi) in SPECS.items():
            feature = _one_security_fpi(group, decision_map, fiscalp, fpi)
            if feature.empty:
                continue
            idx = pd.DatetimeIndex(feature["signal_month"])
            raw[name].loc[idx, security] = feature["revision_breadth"].to_numpy(dtype=float)
            periods[name].loc[idx, security] = pd.to_datetime(feature["forecast_period_end"]).to_numpy()
            audit["valid_months"] += len(feature)

    for chunk in iter_parquet_slice(
        IBES_SOURCE, columns=columns, date_column="statpers",
        start=dates[0], end=dates[-1], permnos=permnos, batch_size=batch_size,
    ):
        audit["source_rows"] += len(chunk)
        if not chunk["permno"].is_monotonic_increasing:
            raise ValueError("IBES input not ordered by permno; streaming group invalid")
        if active_id is not None and int(chunk["permno"].iloc[0]) < active_id:
            raise ValueError("IBES permno order reversed across batches")
        for security, group in chunk.groupby("permno", sort=False):
            security = int(security)
            if active_id is not None and security != active_id:
                consume(active_id, carry)
                carry.clear()
            active_id = security
            carry.append(group)
    if carry:
        consume(int(active_id), carry)
    return raw, periods, audit


def _paired_sharpe_bootstrap_pvalue(a: pd.DataFrame, b: pd.DataFrame,
                                     reps: int = 2_000, block: int = 12,
                                     seed: int = 20261202) -> float:
    """Two-sided paired circular-block bootstrap tail probability for Δ Sharpe."""
    if not a.index.equals(b.index) or not np.array_equal(a.rf.to_numpy(), b.rf.to_numpy()):
        raise AssertionError("bootstrap inputs must have matching dates and rf")
    ea = (a.total_net - a.rf).to_numpy(dtype=float)
    eb = (b.total_net - b.rf).to_numpy(dtype=float)
    n = len(ea)
    if n < block + 2 or not np.isfinite(ea).all() or not np.isfinite(eb).all():
        return float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    ds = np.empty(reps, dtype=float)
    offsets = np.arange(block)[None, :]
    for r in range(reps):
        starts = rng.integers(0, n, size=n_blocks)
        ix = ((starts[:, None] + offsets) % n).ravel()[:n]
        sa = ea[ix]
        sb = eb[ix]
        va, vb = sa.std(ddof=1), sb.std(ddof=1)
        ds[r] = (np.sqrt(12.0) * sa.mean() / va
                 - np.sqrt(12.0) * sb.mean() / vb) if va > 0 and vb > 0 else np.nan
    ds = ds[np.isfinite(ds)]
    if not len(ds):
        return float("nan")
    return float(min(1.0, 2.0 * min(np.mean(ds <= 0.0), np.mean(ds >= 0.0))))


def _holm_adjust(pvalues: pd.Series) -> pd.Series:
    """Holm step-down adjusted p-values, preserving the caller's index."""
    p = pd.to_numeric(pvalues, errors="coerce")
    if p.isna().any() or ((p < 0) | (p > 1)).any():
        raise ValueError("Holm adjustment requires finite p-values in [0,1]")
    order = np.argsort(p.to_numpy(), kind="stable")
    sorted_p = p.to_numpy()[order]
    m = len(sorted_p)
    adjusted_sorted = np.maximum.accumulate((m - np.arange(m)) * sorted_p)
    adjusted_sorted = np.clip(adjusted_sorted, 0.0, 1.0)
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_sorted
    return pd.Series(adjusted, index=p.index, dtype=float)


def fixed_candidate_allocations(w5: pd.DataFrame) -> dict[str, pd.DataFrame]:
    base = w5.assign(ibes=0.0)
    remove = base.copy()
    remove["small"] = 0.0
    replace = remove.copy()
    replace["ibes"] = w5["small"]
    out = {"base5": base, "remove_small_cash": remove,
           "replace_small_ibes6": replace}
    for name, w in out.items():
        if tuple(w.columns) != (*LEGS, "ibes") or not w.index.equals(w5.index):
            raise AssertionError(f"{name}: allocation shape changed")
        if not np.isfinite(w.to_numpy()).all() or w.lt(-1e-12).any().any():
            raise AssertionError(f"{name}: invalid capital weights")
        if w.sum(axis=1).gt(1.0 + 1e-10).any():
            raise AssertionError(f"{name}: invested budget exceeds one")
        for leg in LEGS:
            expected = w5[leg] if name == "base5" or leg != "small" else 0.0
            if not np.array_equal(w[leg].to_numpy(), np.broadcast_to(expected, len(w))):
                raise AssertionError(f"{name}: original leg {leg} weight changed")
        if name == "base5" and w.ibes.ne(0).any():
            raise AssertionError("base5 IBES weight is nonzero")
        if name == "remove_small_cash" and w.ibes.ne(0).any():
            raise AssertionError("cash control allocated budget to IBES")
        if name == "replace_small_ibes6" and not np.array_equal(w.ibes, w5.small):
            raise AssertionError("IBES replacement did not receive frozen small-leg budget")
    return out


def selftest() -> None:
    decisions = pd.to_datetime(["2020-01-31", "2020-02-28", "2020-03-31",
                                "2020-04-30", "2020-05-29", "2020-06-30",
                                "2020-07-31"])
    rows = pd.DataFrame({
        "permno": [1] * 7,
        "statpers": pd.to_datetime(["2020-01-15", "2020-02-15", "2020-03-15",
                                     "2020-04-15", "2020-05-15", "2020-06-15",
                                     "2020-07-15"]),
        "fiscalp": ["ANN"] * 6 + ["QTR"],
        "fpi": ["1"] * 6 + ["6"],
        "fpedats": pd.to_datetime(["2020-12-31"] * 3 + ["2021-12-31"] * 3 + ["2020-09-30"]),
        "numest": [4] * 7, "numup": [3, 3, 3, 1, 1, 1, 4],
        "numdown": [1, 1, 1, 3, 3, 3, 0], "meanest": [1.0] * 7,
        "stdev": [0.1] * 7, "score": [1] * 7,
    })
    dmap = dict(zip(decisions.to_period("M"), decisions, strict=True))
    a = _one_security_fpi(rows, dmap, "ANN", "1")
    assert len(a) == 6 and (a.revision_breadth.iloc[:3] == 0.5).all()
    assert (a.revision_breadth.iloc[3:] == -0.5).all()
    assert a.source_date.lt(a.signal_month).all()
    q = _one_security_fpi(rows, dmap, "QTR", "6")
    assert len(q) == 1 and q.iloc[0].revision_breadth == 1.0

    idx = decisions
    cols = [1]
    raw = pd.DataFrame({1: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]}, index=idx)
    period = pd.DataFrame({1: pd.to_datetime(["2020-12-31"] * 3 + ["2021-12-31"] * 4)}, index=idx)
    got = _same_period_rolling(raw, period, window=6, min_periods=3)
    assert np.isclose(got.iloc[2, 0], 0.2)
    assert np.isnan(got.iloc[3, 0]) and np.isnan(got.iloc[4, 0])
    assert np.isclose(got.iloc[5, 0], 0.5) and np.isclose(got.iloc[6, 0], 0.55)
    missing = raw.copy(); missing.iloc[6, 0] = np.nan
    got_missing = _same_period_rolling(missing, period)
    assert np.isnan(got_missing.iloc[6, 0])
    assert np.allclose(_holm_adjust(pd.Series([0.01, 0.03, 0.04])).to_numpy(),
                       np.array([0.03, 0.06, 0.06]))

    # Mixed source index names must not change orders when the same security is
    # held in distinct execution sessions; this guards pandas level-join behavior.
    ledger_dates = pd.to_datetime(["2020-01-31", "2020-02-28"])
    def toy_month(index_name, clock):
        security_index = pd.Index([11, 12], name=index_name)
        target = pd.Series([0.5, -0.5], index=security_index)
        return Month(0.01, target, target * 1.01, execution_clock=clock)
    canonical_books = {
        "close": {t: toy_month("permno", "close") for t in ledger_dates},
        "open": {t: toy_month("permno", "open") for t in ledger_dates},
    }
    mixed_books = {
        "close": {t: toy_month("permno", "close") for t in ledger_dates},
        "open": {ledger_dates[0]: toy_month("permno", "open"),
                 ledger_dates[1]: toy_month(None, "open")},
    }
    ledger_weights = pd.DataFrame({"close": [0.5, 0.5], "open": [0.5, 0.5]},
                                  index=ledger_dates)
    canonical_ledger = combined_net(canonical_books, ledger_weights, details=True)
    mixed_ledger = combined_net(mixed_books, ledger_weights, details=True)
    pd.testing.assert_frame_equal(mixed_ledger, canonical_ledger)

    duplicate = pd.concat([rows.iloc[[0]], rows.iloc[[0]].assign(numup=4)], ignore_index=True)
    dropped = _one_security_fpi(duplicate, dmap, "ANN", "1")
    assert dropped.empty, "conflicting duplicate snapshot should be excluded"
    print("H10 fixed-FPI synthetic gates: PASS", flush=True)


def run() -> None:
    selftest()
    print("[1/6] reconstruct frozen five-leg books and weights", flush=True)
    legs, candidates, all_books = ecm.build_legs(books=True)
    books = {leg: all_books[leg] for leg in LEGS}
    del legs, candidates, all_books
    gc.collect()
    natural = b4.leg_natural_frame(books, LEGS).loc[p01.LEG_START:].dropna()
    w5 = ecm.rolling_alloc(natural, "iv", warmup=p01.WARMUP,
                           reest=p01.REEST, vol_win=36).loc[BEGIN:END]
    if len(w5) != EXPECTED_MONTHS or w5.isna().any().any():
        raise AssertionError("invalid frozen five-leg 130-month weights")
    del natural
    gc.collect()

    print("[2/6] prepare canonical CRSP panel and frozen H8 IBES6 control", flush=True)
    d = prepare(start="2010-01-01", end="2025-12-31", top_univ=3000)
    if not d.rebal.is_monotonic_increasing or d.rebal.has_duplicates:
        raise AssertionError("CRSP decision calendar is not unique and sorted")
    h8_books, h8_counts = signal_books(d)
    if "ibes6" not in h8_books:
        raise AssertionError("frozen H8 IBES6 book missing")
    h8_ibes6_book = h8_books["ibes6"]
    del h8_books
    gc.collect()

    print("[3/6] one bounded pass for four fixed-FPI signals", flush=True)
    panel_permnos = sorted(int(x) for x in d.close.columns)
    raw, periods, scan_audit = build_fpi_matrices(d.rebal, panel_permnos)
    del panel_permnos
    gc.collect()
    smooth = {name: _same_period_rolling(raw[name], periods[name], 6, 3)
              for name in SPECS}
    del raw, periods
    gc.collect()

    count_rows, candidate_books = [], {}
    for name, mat in smooth.items():
        signal_targets = {}
        for t in d.rebal[:-2]:
            eligible = d.univ.loc[t].astype(bool) & d.mcap.loc[t].gt(0)
            target = ibes_target(mat.loc[t], eligible)
            if target.index.has_duplicates or not np.isfinite(target.to_numpy()).all():
                raise AssertionError(f"{name}/{t}: invalid target book")
            signal_targets[t] = target
            count_rows.append({"formation_date": t, "signal": name,
                               "n_long": int(target.gt(0).sum()),
                               "n_short": int(target.lt(0).sum()),
                               "n_signal": int(mat.loc[t].notna().where(eligible, False).sum())})
        candidate_books[name] = target_book(
            d, lambda t, i, z=signal_targets: z.get(t, pd.Series(dtype=float)),
            d.rebal, COST, execution_prices=d.close, execution_clock="next_close")
        if not all(x.execution_clock == "next_close" for x in candidate_books[name].values()):
            raise AssertionError(f"{name}: execution clock is not next close")
        del signal_targets
        gc.collect()

    legacy = h8_counts.loc[h8_counts.signal.eq("ibes6"),
                           ["formation_date", "n_long", "n_short"]].copy()
    if len(legacy) != len(d.rebal[:-2]):
        raise AssertionError("H8 IBES6 target-count control is incomplete")
    legacy["signal"] = "replace_small_ibes6"
    legacy["n_signal"] = np.nan
    count_rows.extend(legacy.to_dict("records"))
    counts = pd.DataFrame(count_rows)
    expected_count_rows = {name: len(d.rebal[:-2]) for name in SPECS}
    expected_count_rows["replace_small_ibes6"] = len(d.rebal[:-2])
    if (counts.duplicated(["formation_date", "signal"]).any()
            or counts.groupby("signal").size().to_dict() != expected_count_rows):
        raise AssertionError("fixed-FPI target counts are incomplete")
    h7 = pd.read_csv(H7_COUNTS, parse_dates=["formation_date"])
    legacy_h8_counts = h7.loc[h7.signal.eq("ibes6"), ["formation_date", "n_long", "n_short"]]
    legacy_h8_counts = legacy_h8_counts.sort_values("formation_date").reset_index(drop=True)
    if len(legacy_h8_counts) != 190:
        raise AssertionError("frozen H8 six-month signal-count reference missing")
    # The control books are created by the unchanged H8 signal builder, which
    # independently enforces the saved 190-month legacy target-count gate.
    h8_monthly = pd.read_csv(H8_MONTHLY, parse_dates=["formation_date", "realized_month"])
    h8_monthly = h8_monthly.loc[h8_monthly.formation_date.isin(w5.index)]
    expected_h8 = {"base5": "base5", "remove_small_cash": "remove_small_cash",
                   "replace_small_ibes6": "replace_small_ibes6"}
    if any((h8_monthly.variant.eq(v).sum() != EXPECTED_MONTHS) for v in expected_h8):
        raise AssertionError("frozen H8 comparison paths are incomplete")

    print("[4/6] evaluate fixed-budget PB total-capital books", flush=True)
    allocations = fixed_candidate_allocations(w5)
    all_alloc = dict(allocations)
    for name in SPECS:
        a = w5.copy().assign(ibes=0.0)
        a["small"] = 0.0
        a["ibes"] = w5["small"]
        all_alloc[name] = a
    ibes_source_books = {"replace_small_ibes6": h8_ibes6_book, **candidate_books}
    rf_m = p01.rf_monthly(p01.load_rf_daily())
    market, _ = ff_monthly()
    cfg = c1.load_cap_configs()["PB"]
    month_rows, recon_rows = [], []
    for name, allocation in all_alloc.items():
        ibes_book = ibes_source_books.get(name, h8_ibes6_book)
        use = {**books, "ibes": ibes_book}
        exposure, detail = p03.exposure_from_books(use, allocation, cost=COST,
                                                   return_details=True)
        if not exposure.index.equals(w5.index):
            raise AssertionError(f"{name}: PB exposure calendar differs")
        mix = c1.measured_short_mix(use, allocation, d.mcap, d.univ,
                                    dates=exposure.index)
        exposure = c1.attach_measured_mix(exposure, mix)
        ledger, check = p03.build_ledger(exposure, rf_m, cfg)
        if check["n_margin_violations"] or not ledger.index.equals(w5.index):
            raise AssertionError(f"{name}: invalid PB capital ledger")
        if not np.allclose(detail.net, ledger.ls_net, rtol=0, atol=1e-12):
            raise AssertionError(f"{name}: stock and PB net P&L differ")
        if name in expected_h8:
            old = h8_monthly.loc[h8_monthly.variant.eq(name)].sort_values("formation_date")
            got = ledger.reindex(w5.index)
            if (len(old) != EXPECTED_MONTHS
                    or not np.array_equal(old.formation_date.to_numpy(dtype="datetime64[ns]"),
                                          w5.index.to_numpy(dtype="datetime64[ns]"))
                    or not np.allclose(old.net.to_numpy(), got.total_net.to_numpy(),
                                       rtol=0, atol=1e-10)):
                raise AssertionError(f"{name}: H8 frozen total-capital returns did not reproduce")
        for t, row in ledger.iterrows():
            realized = row.realized_month
            if realized not in market.index:
                raise AssertionError(f"{name}: market realization month missing")
            nrow = counts.loc[counts.formation_date.eq(t) & counts.signal.eq(name)]
            nl, ns = ((int(nrow.n_long.iloc[0]), int(nrow.n_short.iloc[0]))
                      if len(nrow) else (0, 0))
            month_rows.append({
                "formation_date": t, "realized_month": realized, "variant": name,
                "net": row.total_net, "rf": row.rf, "mkt": market.loc[realized],
                "ls_net": row.ls_net, "long_notional": row.long_notional,
                "short_notional": row.short_notional, "cash_interest": row.cash_interest,
                "financing_cost": row.financing_cost, "borrow_fee": row.borrow_fee,
                "unborrowable_cost": row.unborrowable_cost,
                "futures_basis_roll_cost": row.futures_basis_roll_cost,
                "trade_cost": detail.loc[t, "cost"], "turnover": detail.loc[t, "turnover"],
                "fallback_uniform": bool(mix.loc[t, "fallback_uniform"]),
                "n_long": nl, "n_short": ns,
            })
        recon_rows.append({"variant": name, **check,
                           "fallback_months": int(mix.fallback_uniform.sum())})
        del use, exposure, detail, mix, ledger
        gc.collect()
        print(f"  {name}: {EXPECTED_MONTHS} months", flush=True)

    print("[5/6] reconcile frozen C1 PB baseline and compute intervals", flush=True)
    monthly = pd.DataFrame(month_rows)
    if (monthly.duplicated(["formation_date", "variant"]).any()
            or monthly.groupby("variant").size().to_dict()
            != dict.fromkeys(all_alloc, EXPECTED_MONTHS)):
        raise AssertionError("duplicate or incomplete monthly PB results")
    ref = monthly.loc[monthly.variant.eq("base5")].sort_values("formation_date")
    for name, group in monthly.groupby("variant", sort=False):
        x = group.sort_values("formation_date")
        if (not np.array_equal(x.formation_date.to_numpy(dtype="datetime64[ns]"),
                               ref.formation_date.to_numpy(dtype="datetime64[ns]"))
                or not np.array_equal(x.realized_month.to_numpy(dtype="datetime64[ns]"),
                                      ref.realized_month.to_numpy(dtype="datetime64[ns]"))
                or not np.array_equal(x.rf.to_numpy(), ref.rf.to_numpy())):
            raise AssertionError(f"{name}: realization dates/rf differ")
    c1_ref = pd.read_csv(H8_C1, parse_dates=["formation_date"])
    c1_ref = c1_ref.loc[c1_ref.subset.eq("base5") & c1_ref.mix_mode.eq("measured")
                        & c1_ref.cap_tag.eq("PB")].set_index("formation_date").reindex(w5.index)
    base = monthly.loc[monthly.variant.eq("base5")].sort_values("formation_date")
    if c1_ref.total_net.isna().any() or not np.allclose(
            base.net.to_numpy(), c1_ref.total_net.to_numpy(), rtol=0, atol=1e-10):
        raise AssertionError("H10 base5 did not reproduce frozen C1 PB baseline")

    summary = annual_stats(monthly, "base5", capital=True)
    indexed = {name: g.set_index("formation_date").sort_index().rename(columns={"net": "total_net"})
               for name, g in monthly.groupby("variant")}
    comparisons = []
    for name in SPECS:
        for benchmark in ("base5", "remove_small_cash", "replace_small_ibes6"):
            candidate, comparator = indexed[name], indexed[benchmark]
            comparisons.append({"variant": name, "comparator": benchmark,
                                **paired_capital_bootstrap(candidate, comparator),
                                "p_sharpe_bootstrap_raw": _paired_sharpe_bootstrap_pvalue(
                                    candidate, comparator)})
    bootstrap = pd.DataFrame(comparisons)
    bootstrap["p_sharpe_bootstrap_holm"] = _holm_adjust(
        bootstrap["p_sharpe_bootstrap_raw"])
    bootstrap["holm_family_size"] = len(bootstrap)
    bootstrap["holm_reject_05"] = bootstrap["p_sharpe_bootstrap_holm"].le(0.05)
    yearly = []
    by_variant = {name: g.set_index("formation_date").sort_index()
                  for name, g in monthly.groupby("variant")}
    base5 = by_variant["base5"]
    remove_cash = by_variant["remove_small_cash"]
    for name, group in by_variant.items():
        for year, sub in group.groupby(group.realized_month.dt.year):
            ix = sub.index
            yearly.append({"variant": name, "realized_year": int(year), "months": len(sub),
                           "total_net_compound": float(np.prod(1 + sub.net) - 1),
                           "rf_compound": float(np.prod(1 + sub.rf) - 1),
                           "active_sum_vs_base5": float((sub.net - base5.loc[ix, "net"]).sum()),
                           "active_sum_vs_remove_small_cash": float(
                               (sub.net - remove_cash.loc[ix, "net"]).sum())})

    print("[6/6] save aggregate-only outputs", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(OUT / "h10_fpi_monthly.csv", index=False)
    summary.to_csv(OUT / "h10_fpi_summary.csv", index=False)
    bootstrap.to_csv(OUT / "h10_fpi_bootstrap.csv", index=False)
    pd.DataFrame(yearly).to_csv(OUT / "h10_fpi_yearly.csv", index=False)
    counts.to_csv(OUT / "h10_fpi_counts.csv", index=False)
    pd.DataFrame(recon_rows).to_csv(OUT / "h10_fpi_reconciliation.csv", index=False)
    pd.DataFrame([{"metric": key, "value": value}
                  for key, value in scan_audit.items()]).to_csv(
                      OUT / "h10_fpi_scan_audit.csv", index=False)
    print(summary.loc[summary.period.eq("all"),
                      ["variant", "net_cagr", "sharpe_rf", "active_ann", "mdd"]]
          .to_string(index=False), flush=True)
    print(bootstrap.to_string(index=False), flush=True)
    del d, books, w5, smooth, candidate_books, h8_ibes6_book
    gc.collect()


if __name__ == "__main__":
    run()
