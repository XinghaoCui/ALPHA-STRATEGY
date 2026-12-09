"""H9 insider history mechanisms in the frozen five-leg PB capital ledger.

The research is inspired by, but is not a replication of, Cohen, Malloy, and
Pomorski. Run only after independent code review. One CRSP process; licensed
transaction rows are streamed and never written to disk.
"""
from __future__ import annotations

import gc
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date
from math import isfinite
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIVE = ROOT / "results" / "fiveleg_improvement_20261201"
MARKET = ROOT / "results" / "market_outperformance_20261127"
OUT = ROOT / "results" / "new_data_alpha_20261208"
H6_COUNTS = OUT / "insider_h6_counts.csv"
H8_MONTHLY = OUT / "h8_replacement_monthly.csv"
H8_COUNTS = OUT / "h8_replacement_counts.csv"
H8_C1 = FIVE / "c1_monthly.csv"
INSIDER_OUT = OUT / "h9_insider_opportunistic_monthly.csv"
COST = 0.001
BEGIN, END = pd.Timestamp("2015-01-01"), pd.Timestamp("2025-10-31")
EXPECTED_MONTHS = 130

# Keep the vendor/source field order in sync with research_insider_alpha.
from data_loader import iter_parquet_slice
from research_insider_alpha import COLS, INSIDER_PATH
from holdings_ledger import Month, target_book

OUTPUT_COLS = (
    "permno", "signal_month", "buy_count", "sell_count",
    "opportunistic_buy_count", "routine_buy_count", "unclassified_buy_count",
    "frozen_opportunistic_buy_count", "frozen_routine_buy_count",
    "frozen_unclassified_buy_count", "opportunistic_buyer_count",
    "routine_buyer_count", "unclassified_buyer_count", "last_avail",
)
FIVE_LEGS: tuple[str, ...] = ()


def _event_available(row: tuple) -> pd.Timestamp | None:
    secdate, trandate, _, fdate, cdate = row[1:6]
    if any(pd.isna(x) for x in (secdate, trandate, fdate, cdate)):
        return None
    secdate, trandate, fdate, cdate = (
        pd.Timestamp(x).normalize() for x in (secdate, trandate, fdate, cdate)
    )
    if trandate > secdate or trandate > fdate:
        return None
    return max(secdate, fdate, cdate)


def _filter_deduplicate_source_order(
    rows: Sequence[tuple], audit: Counter, max_lag_days: int,
) -> list[tuple[tuple, pd.Timestamp]]:
    """Apply H6 validity rules and keep the first valid source-order duplicate."""
    seen_doc: set[tuple] = set()
    seen_economic: set[tuple] = set()
    valid: list[tuple[tuple, pd.Timestamp]] = []
    for row in rows:
        (_, secdate, trandate, sigdate, fdate, cdate, dcn, seqnum,
         formtype, personid, role1, role2, role3, role4, code,
         acqdisp, shares, tprice, amend) = row
        if pd.notna(amend):
            audit["amended_excluded"] += 1
            continue
        if formtype != "4" or code not in ("P", "S"):
            audit["direction_invalid"] += 1
            continue
        if acqdisp != ("A" if code == "P" else "D"):
            audit["direction_invalid"] += 1
            continue
        available = _event_available(row)
        if available is None:
            audit["date_missing_or_inconsistent"] += 1
            continue
        if pd.notna(sigdate) and pd.Timestamp(sigdate).normalize() > available:
            audit["signature_after_availability"] += 1
            continue
        trade_date = pd.Timestamp(trandate).normalize()
        lag = (available - trade_date).days
        if lag < 0 or lag > max_lag_days:
            audit["stale_excluded"] += 1
            continue
        if (pd.isna(shares) or pd.isna(tprice)
                or not isfinite(shares) or not isfinite(tprice)
                or shares <= 0 or tprice <= 0
                or not isfinite(float(shares) * float(tprice))):
            audit["amount_invalid"] += 1
            continue
        doc_key = ((str(dcn), float(seqnum))
                   if pd.notna(dcn) and pd.notna(seqnum) else None)
        economic_key = (str(personid) if pd.notna(personid) else None,
                        trandate, code, float(shares), float(tprice))
        if ((doc_key is not None and doc_key in seen_doc)
                or economic_key in seen_economic):
            audit["duplicates_excluded"] += 1
            continue
        if doc_key is not None:
            seen_doc.add(doc_key)
        seen_economic.add(economic_key)
        valid.append((row, available))
    return valid


def _history_years(event_year: int) -> tuple[int, int, int]:
    """Three prior completed transaction years for the rolling main label."""
    return (event_year - 3, event_year - 2, event_year - 1)


def _history_scan_start(first_decision: pd.Timestamp,
                        max_lag_days: int) -> date:
    """Earliest filing-date scan needed to retain three complete trade years.

    The source scan is on fdate. Valid H6 rows require fdate >= trandate, so a
    max-lag filing can spill forward over New Year but cannot hide an earlier
    transaction from the Jan-1 boundary of event year Y-3. Scan from Jan 1 of
    Y-3 (not a rolling 36-month anniversary); the lag tail is included naturally
    because the scan continues through the final decision date.
    """
    if isinstance(max_lag_days, bool) or not isinstance(max_lag_days, int) or max_lag_days < 0:
        raise ValueError("max_lag_days must be a nonnegative integer")
    first = pd.Timestamp(first_decision)
    if pd.isna(first) or first.tz is not None:
        raise ValueError("first_decision must be a finite naive timestamp")
    return date(first.year - 3, 1, 1)


def _rolling_class(prior: dict[int, set[int]], event_year: int) -> str:
    """Classify only from prior transactions already available at this event."""
    years = _history_years(event_year)
    if not all(prior.get(year) for year in years):
        return "unclassified"
    common_months = set.intersection(*(prior[year] for year in years))
    return "routine" if common_months else "opportunistic"


def _slot() -> dict:
    return {
        "buy_count": 0, "sell_count": 0,
        "opportunistic_buy_count": 0, "routine_buy_count": 0,
        "unclassified_buy_count": 0,
        "frozen_opportunistic_buy_count": 0,
        "frozen_routine_buy_count": 0,
        "frozen_unclassified_buy_count": 0,
        "opportunistic_buyers": set(), "routine_buyers": set(),
        "unclassified_buyers": set(), "last_avail": None,
    }


def selftest_source_order_dedup() -> None:
    """A late source-first duplicate must retain its later signal month."""
    trade = pd.Timestamp("2010-05-10")

    def row(available: str, doc: str) -> tuple:
        avail = pd.Timestamp(available)
        return (10001, trade, trade, pd.NaT, avail, avail, doc, 1, "4",
                "person-1", "CEO", None, None, None, "P", "A", 10.0, 5.0, None)

    audit: Counter = Counter()
    kept = _filter_deduplicate_source_order(
        [row("2010-06-08", "late-copy"), row("2010-05-11", "early-copy")],
        audit, 30,
    )
    decisions = pd.DatetimeIndex(["2010-05-31", "2010-06-30", "2010-07-30"])
    if len(kept) != 1 or kept[0][1] != pd.Timestamp("2010-06-08"):
        raise AssertionError("duplicate winner did not follow H6 source-order rule")
    actual = decisions[bisect_right(list(decisions.date), kept[0][1].date())]
    if actual != pd.Timestamp("2010-06-30"):
        raise AssertionError("late duplicate was assigned to the wrong signal month")


def selftest_history_warmup() -> None:
    """Protect Jan-1 boundaries and the year-end max-lag history tail."""
    first = pd.Timestamp("2010-01-29")
    if _history_years(first.year) != (2007, 2008, 2009):
        raise AssertionError("first signal year does not use three complete prior years")
    if _history_scan_start(first, 30) != date(2007, 1, 1):
        raise AssertionError("history scan omitted the first day of event year Y-3")
    # A Dec-31 2009 trade filed Jan-20 2010 passes a 30-day lag and remains
    # in the scan; the filing date crosses the calendar year while trade year
    # still correctly contributes to the 2009 history bucket.
    trade_date, filing_date = pd.Timestamp("2009-12-31"), pd.Timestamp("2010-01-20")
    if (trade_date.year not in _history_years(first.year)
            or not 0 <= (filing_date - trade_date).days <= 30
            or not (_history_scan_start(first, 30) <= filing_date.date() < first.date())):
        raise AssertionError("cross-year max-lag transaction was omitted from history warmup")
    prior = {2007: {2}, 2008: {2}, 2009: {2}}
    if _rolling_class(prior, 2010) != "routine":
        raise AssertionError("same-calendar-month prior history should be routine")
    prior[2009] = {3}
    if _rolling_class(prior, 2010) != "opportunistic":
        raise AssertionError("disjoint prior trade months should be opportunistic")
    if _rolling_class({2008: {2}, 2009: {2}}, 2010) != "unclassified":
        raise AssertionError("incomplete three-year history should be unclassified")


def selftest_date_object_normalization() -> None:
    """Parquet Date columns may arrive as datetime.date rather than Timestamp."""
    raw_date = date(2010, 5, 10)
    row = (10001, date(2010, 5, 11), raw_date, None,
           date(2010, 5, 12), date(2010, 5, 13), "date-object", 1,
           "4", "person-date", "CEO", None, None, None,
           "P", "A", 10.0, 5.0, None)
    kept = _filter_deduplicate_source_order([row], Counter(), 30)
    if len(kept) != 1 or not isinstance(kept[0][1], pd.Timestamp):
        raise AssertionError("availability date was not normalized to Timestamp")
    decisions = pd.DatetimeIndex(["2010-05-31", "2010-06-30"])
    assigned = decisions[bisect_right(list(decisions.date), kept[0][1].date())]
    if assigned != pd.Timestamp("2010-05-31"):
        raise AssertionError("date-object event was assigned to the wrong signal month")


def assert_h6_ordinary_counts(
    frame: pd.DataFrame, universe: pd.DataFrame, h6_screen: pd.DataFrame,
    *, expected_months: int = 190,
) -> pd.DataFrame:
    """Match frozen H6 30-day P/S active/control counts in the top-3000 universe."""
    required = {"formation_date", "lag", "feature", "direction", "n_active", "n_control"}
    missing = required.difference(h6_screen.columns)
    if missing:
        raise AssertionError(f"H6 reference missing columns: {sorted(missing)}")
    if not isinstance(universe.index, pd.DatetimeIndex) or universe.index.has_duplicates:
        raise AssertionError("H6 universe must have a unique DatetimeIndex")
    if frame.duplicated(["permno", "signal_month"]).any():
        raise AssertionError("H9 source contains duplicate security-month rows")
    expected = h6_screen.loc[
        pd.to_numeric(h6_screen.lag, errors="coerce").eq(30)
        & h6_screen.feature.isin(("buy_count", "sell_count"))
    ].copy()
    if expected.empty:
        raise AssertionError("frozen H6 lag-30 buy/sell rows are absent")
    expected["formation_date"] = pd.to_datetime(expected.formation_date)
    expected_direction = expected.feature.map({"buy_count": 1, "sell_count": -1})
    actual_direction = pd.to_numeric(expected.direction, errors="coerce")
    if actual_direction.isna().any() or not actual_direction.eq(expected_direction).all():
        raise AssertionError("H6 ordinary signal direction differs from preregistration")
    checks = []
    observed = frame if not frame.empty else pd.DataFrame(
        columns=["permno", "signal_month", "buy_count", "sell_count"])
    for feature in ("buy_count", "sell_count"):
        exp = expected.loc[expected.feature.eq(feature)].sort_values("formation_date")
        if (len(exp) != expected_months
                or exp.formation_date.duplicated().any()):
            raise AssertionError(f"H6 {feature}: expected {expected_months} unique lag-30 months")
        got_dates = pd.DatetimeIndex(exp.formation_date)
        if not got_dates.isin(universe.index).all():
            raise AssertionError(f"H6 {feature}: reference formation date absent from universe")
        for ref in exp.itertuples(index=False):
            t = pd.Timestamp(ref.formation_date)
            elig = universe.loc[t].fillna(False).astype(bool)
            active_col = feature
            month = observed.loc[observed.signal_month.eq(t)]
            active_names = set(month.loc[month[active_col].gt(0), "permno"].astype(int))
            any_event = set(month.loc[
                month.buy_count.gt(0) | month.sell_count.gt(0), "permno"
            ].astype(int))
            eligible_ids = set(elig.index[elig].astype(int))
            n_active = len(eligible_ids.intersection(active_names))
            n_control = len(eligible_ids.difference(any_event))
            if (n_active != int(ref.n_active)
                    or n_control != int(ref.n_control)):
                raise AssertionError(
                    f"H6 {feature} mismatch at {t.date()}: active/control "
                    f"{n_active}/{n_control} != {ref.n_active}/{ref.n_control}")
            checks.append({"formation_date": t, "lag": 30, "feature": feature,
                           "expected_n_active": int(ref.n_active),
                           "observed_n_active": n_active,
                           "expected_n_control": int(ref.n_control),
                           "observed_n_control": n_control, "status": "passed"})
    return pd.DataFrame(checks)


def build_opportunistic_monthly(
    rebal_dates: Sequence[pd.Timestamp], *, path: str | Path = INSIDER_PATH,
    max_lag_days: int = 30, batch_size: int = 100_000,
) -> tuple[pd.DataFrame, dict]:
    """Stream point-in-time rolling and first-definitive insider labels.

    Filtering and duplicate removal follow original Parquet source order. Kept
    events are then stably ordered by availability. Events with identical
    availability are classified against the same prior history before any are
    added. Person history is keyed by (permno, personid), not globally.
    """
    if isinstance(max_lag_days, bool) or not isinstance(max_lag_days, int) or max_lag_days < 0:
        raise ValueError("max_lag_days must be a nonnegative integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    rebal = pd.DatetimeIndex(rebal_dates)
    if (len(rebal) < 2 or rebal.tz is not None or rebal.hasnans
            or not rebal.is_monotonic_increasing or not rebal.is_unique
            or not (rebal == rebal.normalize()).all()):
        raise ValueError("rebal_dates must be unique increasing naive trading dates")
    days = list(rebal.date)
    scan_start = _history_scan_start(rebal[0], max_lag_days)
    audit: Counter = Counter()
    year_counts: Counter = Counter()
    output = []
    person_owners: dict[str, int] = {}
    cross_firm_people: set[str] = set()
    current_permno = None
    carry: list[tuple] = []

    def flush() -> None:
        if current_permno is None:
            return
        valid = _filter_deduplicate_source_order(carry, audit, max_lag_days)
        valid.sort(key=lambda item: item[1])  # stable: source order breaks ties
        history: dict[tuple[int, str], dict[int, set[int]]] = defaultdict(dict)
        frozen_status: dict[tuple[int, str], str] = {}
        slots: dict[pd.Timestamp, dict] = {}
        pos = 0
        while pos < len(valid):
            stop = pos + 1
            while stop < len(valid) and valid[stop][1] == valid[pos][1]:
                stop += 1
            available = valid[pos][1]
            pending = []
            seed_candidates: dict[tuple[int, str], list[tuple[pd.Timestamp, int, str]]] = defaultdict(list)
            for row, _ in valid[pos:stop]:
                (permno, secdate, trandate, sigdate, fdate, cdate,
                 dcn, seqnum, formtype, personid, role1, role2, role3, role4,
                 code, acqdisp, shares, tprice, amend) = row
                audit["qualifying_unique_trades"] += 1
                ident = str(personid) if pd.notna(personid) else None
                year = trandate.year
                key = None
                if ident is None:
                    dynamic_tag = "unclassified"
                else:
                    owner = person_owners.setdefault(ident, int(permno))
                    if owner != int(permno):
                        cross_firm_people.add(ident)
                    key = (int(permno), ident)
                    dynamic_tag = _rolling_class(history[key], year)
                    if (key not in frozen_status and dynamic_tag != "unclassified"):
                        seed_candidates[key].append((trandate, len(pending), dynamic_tag))
                pending.append((row, dynamic_tag, ident, year, key))
            # If several years for one person become visible on the same day,
            # assign the frozen sensitivity from the earliest definitive trade
            # date, independent of source-row ordering.
            for key, candidates in seed_candidates.items():
                if key not in frozen_status:
                    frozen_status[key] = min(candidates, key=lambda item: (item[0], item[1]))[2]
            batch = [(row, dynamic_tag,
                      frozen_status.get(key, "unclassified") if key is not None else "unclassified",
                      ident, year)
                     for row, dynamic_tag, ident, year, key in pending]
            # Same-availability disclosures do not classify one another.
            for row, _, _, ident, year in batch:
                if ident is not None:
                    history[(int(row[0]), ident)].setdefault(year, set()).add(row[2].month)
            decision = bisect_right(days, available.date())
            if decision == 0 or decision == len(days):
                audit["history_only_or_outside_decisions"] += len(batch)
            else:
                month = rebal[decision]
                if not available.date() < days[decision]:
                    raise AssertionError("same-day filing entered a signal")
                slot = slots.setdefault(month, _slot())
                slot["last_avail"] = (max(slot["last_avail"], available)
                                       if slot["last_avail"] else available)
                for row, dynamic_tag, frozen_tag, ident, year in batch:
                    if row[14] == "P":
                        slot["buy_count"] += 1
                        slot[f"{dynamic_tag}_buy_count"] += 1
                        slot[f"frozen_{frozen_tag}_buy_count"] += 1
                        if ident is not None:
                            slot[f"{dynamic_tag}_buyers"].add(ident)
                        year_counts[(month.year, dynamic_tag)] += 1
                    else:
                        slot["sell_count"] += 1
            pos = stop
        for month, slot in slots.items():
            output.append({
                "permno": current_permno, "signal_month": month,
                "buy_count": slot["buy_count"], "sell_count": slot["sell_count"],
                "opportunistic_buy_count": slot["opportunistic_buy_count"],
                "routine_buy_count": slot["routine_buy_count"],
                "unclassified_buy_count": slot["unclassified_buy_count"],
                "frozen_opportunistic_buy_count": slot["frozen_opportunistic_buy_count"],
                "frozen_routine_buy_count": slot["frozen_routine_buy_count"],
                "frozen_unclassified_buy_count": slot["frozen_unclassified_buy_count"],
                "opportunistic_buyer_count": len(slot["opportunistic_buyers"]),
                "routine_buyer_count": len(slot["routine_buyers"]),
                "unclassified_buyer_count": len(slot["unclassified_buyers"]),
                "last_avail": slot["last_avail"],
            })

    for part in iter_parquet_slice(
        path, columns=COLS, date_column="fdate", start=scan_start,
        end=days[-1], batch_size=batch_size,
    ):
        audit["rows_scanned"] += len(part)
        candidate = part.loc[
            part.formtype.eq("4") & part.trancode.isin(("P", "S")), COLS,
        ]
        audit["form4_ps_rows"] += len(candidate)
        for row in candidate.itertuples(index=False, name=None):
            permno = row[0]
            if current_permno is not None and permno < current_permno:
                raise ValueError("insider data not sorted by permno")
            if permno != current_permno:
                flush()
                carry.clear()
                current_permno = permno
            carry.append(row)
    flush()
    frame = pd.DataFrame.from_records(output, columns=OUTPUT_COLS)
    if not frame.empty:
        frame["signal_month"] = pd.to_datetime(frame["signal_month"])
        frame["last_avail"] = pd.to_datetime(frame["last_avail"])
        if frame.duplicated(["permno", "signal_month"]).any():
            raise AssertionError("duplicate stock-month output")
        if not frame.last_avail.lt(frame.signal_month).all():
            raise AssertionError("future or same-day disclosure")
        dynamic = (frame.opportunistic_buy_count + frame.routine_buy_count
                   + frame.unclassified_buy_count)
        frozen = (frame.frozen_opportunistic_buy_count
                  + frame.frozen_routine_buy_count
                  + frame.frozen_unclassified_buy_count)
        if not frame.buy_count.eq(dynamic).all() or not frame.buy_count.eq(frozen).all():
            raise AssertionError("buy classifications do not partition all buys")
    return frame, {
        **dict(audit), "scan_start": str(scan_start),
        "distinct_personids": len(person_owners),
        "personids_across_firms": len(cross_firm_people),
        "buy_events_by_decision_year_class": [
            {"decision_year": int(y), "class": tag, "n": int(n)}
            for (y, tag), n in sorted(year_counts.items())
        ],
    }


def _h6_event_target(ids: pd.Index, caps: pd.Series, buy: pd.Series,
                     sell: pd.Series, feature: pd.Series) -> tuple[pd.Series, dict]:
    """Frozen H6 five-size-bin matched event target; returns two $1 sides."""
    b = buy.reindex(ids).fillna(0.0)
    s = sell.reindex(ids).fillna(0.0)
    active = feature.reindex(ids).fillna(0.0).ge(1)
    control = b.eq(0) & s.eq(0)
    na, nc = int(active.sum()), int(control.sum())
    weights = pd.Series(dtype=float)
    used = 0
    if na >= 15 and nc >= 100:
        bins = pd.qcut(caps.reindex(ids).rank(method="first"), 5, labels=False)
        aw, cw = {}, {}
        for k in range(5):
            group = bins.eq(k)
            a_ids, c_ids = ids[group & active], ids[group & control]
            if len(a_ids) and len(c_ids) >= 10:
                used += len(a_ids)
                aw.update({stock: 1.0 / na for stock in a_ids})
                cw.update({stock: len(a_ids) / na / len(c_ids) for stock in c_ids})
        if sum(aw.values()) >= 0.8 and sum(cw.values()) >= 0.8:
            a, c = pd.Series(aw, dtype=float), pd.Series(cw, dtype=float)
            a /= a.sum()
            c /= c.sum()
            weights = pd.concat((a, -c))
    if weights.index.has_duplicates or (len(weights) and
            (not np.isclose(weights.clip(lower=0).sum(), 1.0, atol=1e-12)
             or not np.isclose(-weights.clip(upper=0).sum(), 1.0, atol=1e-12))):
        raise AssertionError("matched H6 event target is invalid")
    return weights, {"n_active": na, "n_control": nc,
                     "n_matched_active": used,
                     "n_long": int(weights.gt(0).sum()),
                     "n_short": int(weights.lt(0).sum())}


def _target_series_for_signal(
    source: pd.DataFrame, d, feature: str, *, require_no_sell: bool,
    signal_name: str,
) -> tuple[dict[pd.Timestamp, pd.Series], pd.DataFrame]:
    """Build one preregistered H6-matched stock target over all decision months."""
    by_month = {pd.Timestamp(t): g.set_index("permno", drop=False)
                for t, g in source.groupby("signal_month", sort=False)}
    targets: dict[pd.Timestamp, pd.Series] = {}
    rows = []
    for t in d.rebal[:-2]:
        eligible = d.univ.loc[t].astype(bool) & d.mcap.loc[t].gt(0)
        ids = eligible.index[eligible]
        caps = d.mcap.loc[t]
        month = by_month.get(pd.Timestamp(t))
        if month is None:
            buy = sell = feature_values = pd.Series(0.0, index=ids)
        else:
            buy = month.buy_count.reindex(ids).fillna(0.0)
            sell = month.sell_count.reindex(ids).fillna(0.0)
            feature_values = month[feature].reindex(ids).fillna(0.0)
        if require_no_sell:
            feature_values = feature_values.where(sell.eq(0), 0.0)
        target, count = _h6_event_target(ids, caps, buy, sell, feature_values)
        targets[pd.Timestamp(t)] = target
        rows.append({"formation_date": t, "signal": signal_name,
                     "feature": feature, "requires_no_sell": require_no_sell,
                     **count})
    counts = pd.DataFrame(rows)
    if len(counts) != 190 or counts.formation_date.duplicated().any():
        raise AssertionError(f"{signal_name}: expected 190 unique formation months")
    return targets, counts


def _build_target_book(d, targets: dict[pd.Timestamp, pd.Series], cost: float):

    empty = pd.Series(dtype=float)
    active_months = pd.DatetimeIndex(d.rebal[:-2])
    book = target_book(d, lambda t, i: targets.get(pd.Timestamp(t), empty),
                       d.rebal, cost, execution_prices=d.close,
                       execution_clock="next_close")
    book = {pd.Timestamp(t): month for t, month in book.items()}
    outside_rebal = set(book).difference(pd.DatetimeIndex(d.rebal))
    if outside_rebal:
        raise AssertionError(f"candidate book has dates outside CRSP calendar: {sorted(outside_rebal)[:3]}")
    # target_book can emit a trailing month after the requested signal window;
    # keep only the preregistered complete months before filling cash months.
    book = {t: book[t] for t in active_months if t in book}
    for t in active_months:
        if t not in book:
            # No target during this month means the allocated sleeve stayed in cash.
            book[t] = Month(0.0, empty.copy(), empty.copy(),
                            execution_clock="next_close")
    book = {t: book[t] for t in active_months}
    if not all(m.execution_clock == "next_close" for m in book.values()):
        raise AssertionError("candidate execution is not next-close")
    return book

def selftest_empty_months() -> None:
    """Allocated candidate sleeves must represent inactive months as cash."""
    dates = pd.DatetimeIndex(["2010-01-29", "2010-02-26", "2010-03-31",
                              "2010-04-30", "2010-05-31"])
    close = pd.DataFrame({12345: [10.0, 10.2, 10.4, 10.6, 10.8]}, index=dates)
    ret = pd.DataFrame({12345: [0.0, 0.02, 0.02, 0.02, 0.02]}, index=dates)
    d = type("ToyData", (), {})()
    d.close, d.ret, d.rebal = close, ret, dates
    target = pd.Series({12345: 1.0})
    book = _build_target_book(d, {dates[2]: target}, 0.001)
    if list(book) != list(dates[:-2]):
        raise AssertionError("candidate book omitted inactive months or changed month order")
    for t in dates[:2]:
        month = book[t]
        if month.gross != 0.0 or not month.target.empty or not month.end_value.empty:
            raise AssertionError("inactive candidate month was not represented as cash")
    if book[dates[2]].target.get(12345) != 1.0:
        raise AssertionError("active candidate month target was changed")


def _fixed_weights(w5: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if w5.isna().any().any():
        raise AssertionError("frozen five-leg allocation contains missing values")
    base = w5.assign(ibes=0.0, insider=0.0)
    cash = base.copy()
    cash["small"] = 0.0
    rep3 = cash.copy()
    rep3["ibes"] = w5.small
    rep6 = rep3.copy()
    out = {"base5": base, "remove_small_cash": cash,
           "replace_small_ibes3": rep3, "replace_small_ibes6": rep6}
    for name, weights in out.items():
        if not weights.index.equals(w5.index) or weights.isna().any().any():
            raise AssertionError(f"{name}: invalid allocation dates")
        if (weights.to_numpy() < -1e-12).any() or weights.sum(axis=1).gt(1 + 1e-12).any():
            raise AssertionError(f"{name}: invalid capital budget")
        for leg in FIVE_LEGS:
            if leg != "small" and not np.array_equal(weights[leg], w5[leg]):
                raise AssertionError(f"{name}: changed frozen leg {leg}")
    if not np.array_equal(rep3.ibes.to_numpy(), w5.small.to_numpy()):
        raise AssertionError("IBES3 did not receive the frozen small-leg budget")
    if not np.array_equal(rep6.ibes.to_numpy(), w5.small.to_numpy()):
        raise AssertionError("IBES6 did not receive the frozen small-leg budget")
    return out


def _insider_sleeve_weights(w5: pd.DataFrame, *, replace_small: bool = False) -> pd.DataFrame:
    if replace_small:
        out = w5.assign(ibes=0.0, insider=w5.small)
        out["small"] = 0.0
    else:
        out = w5.mul(0.90).assign(ibes=0.0, insider=0.10)
    if not out.index.equals(w5.index) or out.isna().any().any():
        raise AssertionError("invalid insider sleeve allocation")
    if out.sum(axis=1).gt(1 + 1e-12).any() or (out.to_numpy() < -1e-12).any():
        raise AssertionError("insider sleeve violates fixed capital budget")
    return out


def _guard_ibes6_targets(
    targets: dict[pd.Timestamp, pd.Series], source: pd.DataFrame,
    feature: str, rebal: pd.DatetimeIndex,
) -> tuple[dict[pd.Timestamp, pd.Series], pd.DataFrame]:
    """Protect only the frozen IBES6 short names with current classified buys."""
    by_month = {pd.Timestamp(t): g.set_index("permno", drop=False)
                for t, g in source.groupby("signal_month", sort=False)}
    guarded, rows = {}, []
    for t in rebal[:-2]:
        t = pd.Timestamp(t)
        base = targets.get(t, pd.Series(dtype=float))
        month = by_month.get(t)
        blocked_ids: set[int] = set()
        if month is not None:
            event = month.loc[month[feature].gt(0) & month.sell_count.eq(0)]
            blocked_ids = set(event.permno.astype(int))
        long = base.loc[base.gt(0)].copy()
        short = base.loc[base.lt(0)].copy()
        n_short_before = len(short)
        short = short.loc[~short.index.astype(int).isin(blocked_ids)]
        n_short_after = len(short)
        changed = n_short_after != n_short_before
        candidate = pd.Series(dtype=float)
        if n_short_after >= 20 and len(long) >= 20:
            long = long / long.sum()
            short = short / (-short.sum())
            candidate = pd.concat((long, short))
        if candidate.index.has_duplicates or (len(candidate) and
                (not np.isfinite(candidate.to_numpy()).all()
                 or not np.isclose(candidate.clip(lower=0).sum(), 1.0, atol=1e-12)
                 or not np.isclose(-candidate.clip(upper=0).sum(), 1.0, atol=1e-12))):
            raise AssertionError(f"IBES6 {feature} guard produced invalid weights at {t}")
        guarded[t] = candidate
        rows.append({"formation_date": t, "signal": f"guard_ibes6_{feature}",
                     "n_event_buys": len(blocked_ids),
                     "n_short_before": n_short_before,
                     "n_short_blocked": n_short_before - n_short_after,
                     "n_short_after": n_short_after,
                     "candidate_changed": bool(changed),
                     "candidate_tradeable": bool(len(candidate) > 0),
                     "n_long": int(candidate.gt(0).sum()),
                     "n_short": int(candidate.lt(0).sum())})
    return guarded, pd.DataFrame(rows)


def _nw_t(values: pd.Series, lags: int = 6) -> float:
    y = pd.Series(values).dropna().to_numpy(dtype=float)
    n = len(y)
    if n <= lags + 1:
        return float("nan")
    u = y - y.mean()
    var = float(np.dot(u, u) / n)
    for k in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - k / (lags + 1)) * float(np.dot(u[k:], u[:-k]) / n)
    return float(y.mean() / np.sqrt(var / n)) if var > 0 else float("nan")


def _max_drawdown(returns: np.ndarray) -> float:
    nav = np.r_[1.0, np.cumprod(1.0 + np.asarray(returns, dtype=float))]
    return float(np.min(nav / np.maximum.accumulate(nav) - 1.0))


def _summarize(monthly: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for period, frame in (("all", monthly),
                          ("early", monthly.loc[monthly.realized_month.lt("2020-01-01")]),
                          ("late", monthly.loc[monthly.realized_month.ge("2020-01-01")])):
        base = frame.loc[frame.variant.eq("base5")].set_index("formation_date").sort_index()
        if base.empty:
            raise AssertionError(f"missing base5 for {period}")
        m = base.mkt.to_numpy(dtype=float)
        rf_base = base.rf
        for name, group in frame.groupby("variant", sort=False):
            x = group.set_index("formation_date").sort_index().reindex(base.index)
            if (len(x) != len(base) or x.total_net.isna().any()
                    or not x.rf.equals(rf_base) or not x.mkt.equals(base.mkt)):
                raise AssertionError(f"unaligned monthly capital returns: {period}/{name}")
            r = x.total_net.to_numpy(dtype=float)
            rf = x.rf.to_numpy(dtype=float)
            excess = r - rf
            vol = float(excess.std(ddof=1))
            active = x.total_net - base.total_net
            market_excess = m - rf
            beta = (float(np.cov(excess, market_excess, ddof=1)[0, 1]
                          / np.var(market_excess, ddof=1))
                    if np.var(market_excess, ddof=1) > 0 else np.nan)
            n = len(r)
            cagr = float(np.prod(1 + r) ** (12 / n) - 1)
            rf_cagr = float(np.prod(1 + rf) ** (12 / n) - 1)
            rows.append({
                "period": period, "variant": name, "months": n,
                "net_cagr": cagr, "rf_cagr": rf_cagr,
                "geometric_excess_cagr": cagr - rf_cagr,
                "sharpe_excess_rf": (float(np.sqrt(12) * excess.mean() / vol)
                                      if vol > 0 else np.nan),
                "excess_ann_arithmetic": float(12 * excess.mean()),
                "active_ann_vs_base5": float(12 * active.mean()),
                "active_nw6_t": _nw_t(active),
                "market_beta_excess": beta,
                "mdd": _max_drawdown(r),
                "mean_turnover": float(x.turnover.mean()),
                "mean_trade_cost": float(x.trade_cost.mean()),
                "mean_borrow_fee": float(x.borrow_fee.mean()),
                "candidate_trade_months": int((x.n_long.gt(0) & x.n_short.gt(0)).sum()),
                "mean_candidate_long_names": float(x.n_long.mean()),
                "mean_candidate_short_names": float(x.n_short.mean()),
                "adoption_status": ("not_adopted_development_history"
                                    if name.startswith(("rolling_", "frozen_", "replace_small_opportunistic",
                                                        "replace_small_ibes6_guard_"))
                                    else "frozen_control"),
                "interpretation_rule": ("Retain as a research candidate; 2015+ is reused history; an interval crossing zero or a weak subperiod alone does not reject the mechanism; no path is promoted from this run."
                                        if name.startswith(("rolling_", "frozen_", "replace_small_opportunistic",
                                                            "replace_small_ibes6_guard_"))
                                        else "Frozen H8 comparison path."),
            })
    return pd.DataFrame(rows)


def _paired_bootstrap_table(monthly: pd.DataFrame) -> pd.DataFrame:
    from research_ibes_fiveleg_ablation import paired_capital_bootstrap

    indexed = {name: g.set_index("formation_date").sort_index()
               for name, g in monthly.groupby("variant")}
    required = ("base5", "remove_small_cash", "replace_small_ibes6")
    if any(name not in indexed for name in required):
        raise AssertionError("H8 paired controls are missing")
    rows = []
    for variant in indexed:
        if variant in required:
            continue
        for comparator in ("base5", "remove_small_cash", "replace_small_ibes6"):
            rows.append({"variant": variant, "comparator": comparator,
                         **paired_capital_bootstrap(indexed[variant], indexed[comparator])})
    return pd.DataFrame(rows)


def _yearly_table(monthly: pd.DataFrame) -> pd.DataFrame:
    base = monthly.loc[monthly.variant.eq("base5")].set_index("formation_date")
    rows = []
    for name, group in monthly.groupby("variant", sort=False):
        indexed = group.set_index("formation_date")
        for year, sub in indexed.groupby(indexed.realized_month.dt.year):
            ix = sub.index
            rows.append({"variant": name, "realized_year": int(year),
                         "months": len(sub),
                         "total_net_compound": float(np.prod(1 + sub.total_net) - 1),
                         "rf_compound": float(np.prod(1 + sub.rf) - 1),
                         "active_sum_vs_base5": float((sub.total_net - base.loc[ix, "total_net"]).sum()),
                         "mean_candidate_long_names": float(sub.n_long.mean()),
                         "mean_candidate_short_names": float(sub.n_short.mean())})
    return pd.DataFrame(rows)


def _write_audit(audit: dict, out: Path) -> None:
    rows = []
    yearly = audit.get("buy_events_by_decision_year_class", [])
    for key, value in audit.items():
        if key == "buy_events_by_decision_year_class":
            continue
        rows.append({"metric": key, "value": value})
    pd.DataFrame(rows).to_csv(out / "h9_insider_opportunistic_audit.csv", index=False)
    pd.DataFrame(yearly).to_csv(out / "h9_insider_opportunistic_history_yearly.csv", index=False)


def run(shared: dict | None = None) -> None:
    """Run only after independent review; use one CRSP process and aggregate outputs."""
    selftest_source_order_dedup()
    selftest_history_warmup()
    selftest_empty_months()
    print("[1/6] reconstruct or reuse frozen five-leg books", flush=True)
    sys.path[:0] = [str(FIVE), str(MARKET)]
    import b4_quality_core as b4
    import c1_capital_efficient as c1
    import p01_baseline as p01
    import p03_capital_ledger as p03
    import exp_combo_methods as ecm
    from benchmark import ff_monthly
    from factors import prepare
    from research_ibes_alpha import build_ibes_monthly
    from research_ibes_fiveleg_ablation import ibes_target
    from research_new_data_alpha import _signal_matrix

    global FIVE_LEGS
    FIVE_LEGS = tuple(p01.LEGS)
    if shared is None:
        legs_all, cand, holdings = ecm.build_legs(books=True)
        books = {name: holdings[name] for name in FIVE_LEGS}
        del legs_all, cand, holdings
        gc.collect()
        leg_frame = b4.leg_natural_frame(books, FIVE_LEGS).loc[p01.LEG_START:].dropna()
        w5 = ecm.rolling_alloc(leg_frame, "iv", warmup=p01.WARMUP,
                               reest=p01.REEST, vol_win=36)
        w5 = w5.loc[(w5.index >= BEGIN) & (w5.index <= END)]
        del leg_frame
        gc.collect()
        d = None
    else:
        books = {name: shared["books"][name] for name in FIVE_LEGS}
        w5 = shared["w5"]
        d = shared["data"]
    if len(w5) != EXPECTED_MONTHS or w5.isna().any().any():
        raise AssertionError("frozen five-leg window is not 130 complete months")
    weights = _fixed_weights(w5)

    print("[2/6] reuse or load CRSP panel and run H6 source/count gates", flush=True)
    if d is None:
        d = prepare(start="2010-01-01", end="2025-12-31", top_univ=3000)
    if not d.rebal.is_monotonic_increasing or d.rebal.has_duplicates:
        raise AssertionError("CRSP rebalance dates are not unique and ordered")
    universe = d.univ.astype(bool) & d.mcap.gt(0)
    source, audit = build_opportunistic_monthly(d.rebal, max_lag_days=30)
    if source.empty:
        raise AssertionError("opportunistic insider source is empty")
    h6_screen = pd.read_csv(H6_COUNTS, parse_dates=["formation_date"])
    h6_reconciliation = assert_h6_ordinary_counts(source, universe, h6_screen)
    del h6_screen
    gc.collect()

    print("[3/6] prepare frozen H8 controls and IBES3/IBES6 books", flush=True)
    h8_old = (shared["frozen_h8_monthly"].copy() if shared is not None else
              pd.read_csv(H8_MONTHLY, parse_dates=["formation_date", "realized_month"]))
    h8_old = h8_old.loc[h8_old.formation_date.isin(w5.index)]
    h8_refs = {"base5": "base5", "remove_small_cash": "remove_small_cash",
               "replace_small_ibes3": "replace_small_ibes3",
               "replace_small_ibes6": "replace_small_ibes6"}
    if h8_old.groupby("variant").size().to_dict() != dict.fromkeys(h8_refs, EXPECTED_MONTHS):
        raise AssertionError("frozen H8 output is not four complete 130-month paths")
    rf_m = p01.rf_monthly(p01.load_rf_daily())
    market, _ = ff_monthly()
    cfg = c1.load_cap_configs()["PB"]
    month_rows, recon_rows, target_count_rows = [], [], []

    def evaluate(name: str, allocation: pd.DataFrame,
                 extra_books: dict[str, dict] | None = None,
                 count_frame: pd.DataFrame | None = None) -> None:
        use = dict(books)
        if extra_books:
            use.update(extra_books)
        exp, detail = p03.exposure_from_books(
            use, allocation, cost=COST, return_details=True)
        if not exp.index.equals(w5.index):
            raise AssertionError(f"{name}: exposure months differ from frozen window")
        mix = c1.measured_short_mix(use, allocation, d.mcap, d.univ,
                                    dates=exp.index)
        exp = c1.attach_measured_mix(exp, mix)
        ledger, check = p03.build_ledger(exp, rf_m, cfg)
        if (check["n_margin_violations"] or not ledger.index.equals(w5.index)
                or check["max_resid_identity"] > 1e-8
                or check["max_resid_equity"] > 1e-8):
            raise AssertionError(f"{name}: PB ledger check failed")
        if not np.allclose(detail.net, ledger.ls_net, rtol=0, atol=1e-12):
            raise AssertionError(f"{name}: stock and PB capital P&L differ")
        if not np.isfinite(mix.short_notional.to_numpy(dtype=float)).all():
            raise AssertionError(f"{name}: nonfinite borrow mix short notional")
        count_index = (count_frame.set_index("formation_date")
                       if count_frame is not None and not count_frame.empty else None)
        for t, row in ledger.iterrows():
            realized = row.realized_month
            if realized not in market.index:
                raise AssertionError(f"{name}: market realization month missing")
            count = count_index.loc[t] if count_index is not None and t in count_index.index else None
            month_rows.append({
                "formation_date": t, "realized_month": realized, "variant": name,
                "total_net": row.total_net, "rf": row.rf, "mkt": market.loc[realized],
                "ls_net": row.ls_net, "long_notional": row.long_notional,
                "short_notional": row.short_notional,
                "cash_interest": row.cash_interest,
                "financing_cost": row.financing_cost,
                "borrow_fee": row.borrow_fee,
                "unborrowable_cost": row.unborrowable_cost,
                "futures_basis_roll_cost": row.futures_basis_roll_cost,
                "trade_cost": detail.loc[t, "cost"],
                "turnover": detail.loc[t, "turnover"],
                "fallback_uniform": bool(mix.loc[t, "fallback_uniform"]),
                "n_event": (int(count.n_active) if count is not None and hasattr(count, "n_active") else 0),
                "n_control": (int(count.n_control) if count is not None and hasattr(count, "n_control") else 0),
                "n_long": (int(count.n_long) if count is not None and hasattr(count, "n_long") else 0),
                "n_short": (int(count.n_short) if count is not None and hasattr(count, "n_short") else 0),
            })
        recon_rows.append({"variant": name, **check,
                           "fallback_months": int(mix.fallback_uniform.sum())})
        del use, exp, mix, ledger, detail
        gc.collect()
        print(f"  {name}: {EXPECTED_MONTHS} months", flush=True)

    def compare_h8(name: str) -> None:
        got = pd.DataFrame(month_rows)
        got = got.loc[got.variant.eq(name)].sort_values("formation_date")
        expected = h8_old.loc[h8_old.variant.eq(name)].sort_values("formation_date")
        if (len(got) != EXPECTED_MONTHS or len(expected) != EXPECTED_MONTHS
                or not np.array_equal(got.formation_date.to_numpy(dtype="datetime64[ns]"),
                                      expected.formation_date.to_numpy(dtype="datetime64[ns]"))
                or not np.array_equal(got.realized_month.to_numpy(dtype="datetime64[ns]"),
                                      expected.realized_month.to_numpy(dtype="datetime64[ns]"))
                or not np.allclose(got.total_net, expected.net, rtol=0, atol=1e-10)):
            raise AssertionError(f"{name}: frozen H8 monthly capital result did not reproduce")

    def compare_c1_base() -> None:
        frozen = pd.read_csv(H8_C1, parse_dates=["formation_date"])
        frozen = frozen.loc[(frozen.subset.eq("base5"))
                            & frozen.mix_mode.eq("measured")
                            & frozen.cap_tag.eq("PB")]
        frozen = frozen.set_index("formation_date").reindex(w5.index)
        got = pd.DataFrame(month_rows)
        got = got.loc[got.variant.eq("base5")].set_index("formation_date").reindex(w5.index)
        if frozen.total_net.isna().any() or got.total_net.isna().any() or not np.allclose(
                got.total_net, frozen.total_net, rtol=0, atol=1e-10):
            raise AssertionError("H9 base5 does not reproduce frozen C1 PB baseline")

    print("[4/6] rebuild and verify H8 four frozen ledger paths", flush=True)
    evaluate("base5", weights["base5"])
    compare_c1_base()
    compare_h8("base5")
    evaluate("remove_small_cash", weights["remove_small_cash"])
    compare_h8("remove_small_cash")

    ibes_source = build_ibes_monthly(d.rebal)
    if ibes_source.empty or not ibes_source.source_date.lt(ibes_source.signal_month).all():
        raise AssertionError("IBES snapshot availability gate failed")
    raw = _signal_matrix(ibes_source, "revision_breadth", d.rebal, d.univ.columns)
    del ibes_source
    gc.collect()
    smooth = {3: raw.rolling(3, min_periods=2).mean().where(raw.notna()),
              6: raw.rolling(6, min_periods=3).mean().where(raw.notna())}
    del raw
    frozen_h8_counts = (shared["frozen_h8_counts"].copy() if shared is not None else
                        pd.read_csv(H8_COUNTS, parse_dates=["formation_date"]))
    frozen_h8_books: dict = {}
    for window in (3, 6):
        signal = smooth[window]
        targets, rows = {}, []
        for t in d.rebal[:-2]:
            eligible = d.univ.loc[t].astype(bool) & d.mcap.loc[t].gt(0)
            targets[pd.Timestamp(t)] = ibes_target(signal.loc[t], eligible)
            target = targets[pd.Timestamp(t)]
            rows.append({"formation_date": t, "signal": f"ibes{window}",
                         "n_long": int(target.gt(0).sum()),
                         "n_short": int(target.lt(0).sum())})
        counts = pd.DataFrame(rows)
        frozen_counts = frozen_h8_counts.loc[frozen_h8_counts.signal.eq(f"ibes{window}")]
        actual = counts.sort_values("formation_date").reset_index(drop=True)
        expected = frozen_counts.sort_values("formation_date").reset_index(drop=True)
        if (len(actual) != 190 or len(expected) != 190
                or not np.array_equal(actual.formation_date.to_numpy(dtype="datetime64[ns]"),
                                      expected.formation_date.to_numpy(dtype="datetime64[ns]"))
                or not np.array_equal(actual[["n_long", "n_short"]].to_numpy(),
                                      expected[["n_long", "n_short"]].to_numpy())):
            raise AssertionError(f"IBES{window}: H8 frozen monthly names/counts differ")
        target_count_rows.append(counts.assign(model="H8"))
        book = _build_target_book(d, targets, COST)
        if window == 3:
            evaluate("replace_small_ibes3", weights["replace_small_ibes3"],
                     {"ibes": book}, counts.rename(columns={"n_long": "n_long", "n_short": "n_short"}))
            compare_h8("replace_small_ibes3")
            del book
        else:
            evaluate("replace_small_ibes6", weights["replace_small_ibes6"],
                     {"ibes": book}, counts)
            compare_h8("replace_small_ibes6")
            frozen_h8_books[6] = targets
        del signal, targets, counts, actual, expected
        gc.collect()
    del smooth, frozen_h8_counts
    gc.collect()

    print("[5/6] build rolling/frozen H9 insider mechanisms and IBES6 protections", flush=True)
    signal_specs = [
        ("rolling_buy", "buy_count", False),
        ("rolling_pure_buy", "buy_count", True),
        ("rolling_opportunistic", "opportunistic_buy_count", True),
        ("rolling_routine", "routine_buy_count", True),
        ("rolling_unclassified", "unclassified_buy_count", True),
        ("frozen_opportunistic", "frozen_opportunistic_buy_count", True),
        ("frozen_routine", "frozen_routine_buy_count", True),
        ("frozen_unclassified", "frozen_unclassified_buy_count", True),
    ]
    for name, feature, require_no_sell in signal_specs:
        targets, counts = _target_series_for_signal(
            source, d, feature, require_no_sell=require_no_sell,
            signal_name=name,
        )
        counts = counts.assign(model="rolling" if name.startswith("rolling") else "frozen")
        target_count_rows.append(counts)
        book = _build_target_book(d, targets, COST)
        alloc = _insider_sleeve_weights(w5)
        evaluate(f"{name}_10", alloc, {"insider": book}, counts)
        if name == "rolling_opportunistic":
            replace_alloc = _insider_sleeve_weights(w5, replace_small=True)
            evaluate("replace_small_opportunistic", replace_alloc,
                     {"insider": book}, counts)
        del targets, counts, book, alloc
        gc.collect()

    ibes6_targets = frozen_h8_books[6]
    guard_alloc = weights["replace_small_ibes6"]
    for feature in ("opportunistic_buy_count", "routine_buy_count",
                    "unclassified_buy_count"):
        guarded, guard_counts = _guard_ibes6_targets(
            ibes6_targets, source, feature, d.rebal)
        target_count_rows.append(guard_counts.assign(model="IBES6_guard"))
        guard_book = _build_target_book(d, guarded, COST)
        guard_eval_counts = guard_counts.assign(
            n_active=guard_counts.n_short_blocked, n_control=0)
        evaluate(f"replace_small_ibes6_guard_{feature.removesuffix('_buy_count')}",
                 guard_alloc, {"ibes": guard_book}, guard_eval_counts)
        del guarded, guard_counts, guard_book
        gc.collect()
    del ibes6_targets, frozen_h8_books
    del source, d, universe, books, w5, weights
    gc.collect()

    print("[6/6] verify complete common sample and write aggregate outputs", flush=True)
    monthly = pd.DataFrame(month_rows)
    if (monthly.duplicated(["formation_date", "variant"]).any()
            or monthly.groupby("variant").size().to_dict()
            != dict.fromkeys(monthly.variant.unique(), EXPECTED_MONTHS)):
        raise AssertionError("duplicate or incomplete monthly PB paths")
    ref_months = monthly.loc[monthly.variant.eq("base5"),
                              ["formation_date", "realized_month", "rf"]].sort_values("formation_date")
    for variant, group in monthly.groupby("variant", sort=False):
        aligned = group.sort_values("formation_date")
        if (not np.array_equal(aligned.formation_date.to_numpy(dtype="datetime64[ns]"),
                               ref_months.formation_date.to_numpy(dtype="datetime64[ns]"))
                or not np.array_equal(aligned.realized_month.to_numpy(dtype="datetime64[ns]"),
                                      ref_months.realized_month.to_numpy(dtype="datetime64[ns]"))
                or not np.allclose(aligned.rf.to_numpy(), ref_months.rf.to_numpy(), rtol=0, atol=0)):
            raise AssertionError(f"{variant}: realized months or rf do not match base5")
    stats = _summarize(monthly)
    bootstrap = _paired_bootstrap_table(monthly)
    yearly = _yearly_table(monthly)
    counts = pd.concat(target_count_rows, ignore_index=True, sort=False)
    recon = pd.DataFrame(recon_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(INSIDER_OUT, index=False)
    stats.to_csv(OUT / "h9_insider_opportunistic_summary.csv", index=False)
    bootstrap.to_csv(OUT / "h9_insider_opportunistic_bootstrap.csv", index=False)
    yearly.to_csv(OUT / "h9_insider_opportunistic_yearly.csv", index=False)
    counts.to_csv(OUT / "h9_insider_opportunistic_counts.csv", index=False)
    h6_reconciliation.to_csv(OUT / "h9_insider_opportunistic_h6_reconciliation.csv", index=False)
    recon.to_csv(OUT / "h9_insider_opportunistic_pb_reconciliation.csv", index=False)
    _write_audit(audit, OUT)
    print(stats.loc[stats.period.eq("all"),
                    ["variant", "net_cagr", "sharpe_excess_rf",
                     "active_ann_vs_base5", "mdd"]].to_string(index=False), flush=True)
    print(bootstrap.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
