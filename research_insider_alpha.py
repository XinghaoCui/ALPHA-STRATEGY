"""Point-in-time insider Form 4 transaction features, without loading all rows.

The source contains transaction dates, SEC dates, vendor file/ingestion dates
and change dates. We only expose an event at the FIRST rebalance strictly after
all recorded dates. A date-only filing on the rebalance day is treated as too
late for that day's closing signal. Delayed historical vendor backfills are
excluded using the maximum transaction-to-availability lag.

The output is SPARSE: missing stock-month rows mean no qualifying reported
trade, not necessarily zero coverage. In a reasonably covered period (check
``audit['events_by_year']``), callers may fill no-event rows with zero within
the CRSP universe. Never fill early years when vendor history is absent.

This builds candidate features, not returns or an adopted trading strategy.
Raw shares * tprice is a reported nominal amount; the file lacks a currency
field. Size-neutralize or divide by PIT market capitalization before ranking.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from datetime import date, timedelta
from math import isfinite, log1p
from pathlib import Path
from typing import Sequence

import pandas as pd

from data_loader import ROOT, iter_parquet_slice

INSIDER_PATH = ROOT / "AlphaLAB_US_Data" / "Insiders" / "insider_trades.parquet"
COLS = [
    "permno", "secdate", "trandate", "sigdate", "fdate", "cdate",
    "dcn", "seqnum", "formtype", "personid", "rolecode1", "rolecode2",
    "rolecode3", "rolecode4", "trancode", "acqdisp", "shares", "tprice",
    "amend",
]
OUTPUT_COLS = [
    "permno", "signal_month", "buy_notional", "sell_notional",
    "net_log_notional", "buy_log_notional", "sell_log_notional",
    "buy_count", "sell_count", "buyer_count", "seller_count",
    "exec_buy_notional", "exec_buy_count", "first_avail", "last_avail",
    "min_trade_date", "max_trade_date",
]


def _empty_slot() -> dict:
    return {
        "buy_notional": 0.0, "sell_notional": 0.0,
        "buy_count": 0, "sell_count": 0, "exec_buy_notional": 0.0,
        "exec_buy_count": 0, "buyers": set(), "sellers": set(),
        "first_avail": None, "last_avail": None,
        "min_trade_date": None, "max_trade_date": None,
    }


def build_insider_monthly(
    rebal_dates: Sequence[pd.Timestamp],
    *,
    path: str | Path = INSIDER_PATH,
    max_lag_days: int = 30,
    batch_size: int = 100_000,
) -> tuple[pd.DataFrame, dict]:
    """Return sparse ``(permno, signal_month)`` features and audit counts.

    ``rebal_dates`` must include one boundary month before the first tested
    month. Events available on/before that boundary are deliberately omitted.
    A record is usable on ``max(secdate, fdate, cdate)``; it reaches the first
    strictly LATER rebalance. These date-only fields have no time-of-day.

    Keep only original Form 4 open-market P/A and S/D, positive finite shares
    and prices, valid transaction date, and lag <= ``max_lag_days``. Amended
    filings are excluded; original filings may later prove inaccurate.
    Duplicates are removed per stock both by document+sequence and by the
    person/date/code/shares/price economic tuple. The latter can conservatively
    collapse two genuinely identical same-day trades. The file is sorted by
    permno; an ordering violation raises rather than silently double counts.

    Prespecified candidates: more independent buyers, larger PIT-size-normalized
    purchases and CEO/CFO purchases are positive; sells are a separate weaker
    negative hypothesis. Test 7/30-day lag sensitivity and avoid treating all
    activity as informative purchases (option exercises/gifts are excluded).
    """
    if isinstance(max_lag_days, bool) or not isinstance(max_lag_days, int) or max_lag_days < 0:
        raise ValueError("max_lag_days must be a non-negative integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    rebal = pd.DatetimeIndex(rebal_dates)
    if (len(rebal) < 2 or rebal.tz is not None or rebal.hasnans
            or not rebal.is_monotonic_increasing or not rebal.is_unique
            or not (rebal == rebal.normalize()).all()):
        raise ValueError("rebal_dates must be >=2 unique, increasing, naive trading dates")
    days = list(rebal.date)
    scan_start = days[0] - timedelta(days=max_lag_days)
    audit = Counter()
    by_year = Counter()
    rows = []
    current_permno = None
    months: dict[pd.Timestamp, dict] = {}
    seen_doc: set[tuple] = set()
    seen_economic: set[tuple] = set()

    def flush() -> None:
        if current_permno is None:
            return
        for month, slot in months.items():
            buy, sell = slot["buy_notional"], slot["sell_notional"]
            rows.append({
                "permno": current_permno, "signal_month": month,
                "buy_notional": buy, "sell_notional": sell,
                "net_log_notional": log1p(buy) - log1p(sell),
                "buy_log_notional": log1p(buy), "sell_log_notional": log1p(sell),
                "buy_count": slot["buy_count"], "sell_count": slot["sell_count"],
                "buyer_count": len(slot["buyers"]),
                "seller_count": len(slot["sellers"]),
                "exec_buy_notional": slot["exec_buy_notional"],
                "exec_buy_count": slot["exec_buy_count"],
                "first_avail": slot["first_avail"],
                "last_avail": slot["last_avail"],
                "min_trade_date": slot["min_trade_date"],
                "max_trade_date": slot["max_trade_date"],
            })

    for part in iter_parquet_slice(
        path, columns=COLS, date_column="fdate", start=scan_start,
        end=days[-1], batch_size=batch_size,
    ):
        audit["rows_scanned"] += len(part)
        candidate = part.loc[
            part["formtype"].eq("4") & part["trancode"].isin(("P", "S")), COLS,
        ]
        audit["form4_ps_rows"] += len(candidate)
        for (permno, secdate, trandate, sigdate, fdate, cdate,
             dcn, seqnum, formtype, personid, role1, role2, role3, role4,
             code, acqdisp, shares, tprice, amend) in candidate.itertuples(index=False, name=None):
            if current_permno is not None and permno < current_permno:
                raise ValueError("Insider file is not sorted by permno; streaming dedup invalid")
            if permno != current_permno:
                flush()
                months.clear()
                seen_doc.clear()
                seen_economic.clear()
                current_permno = permno
            if pd.notna(amend):
                # Any amendment indicator is treated conservatively as amended.
                audit["amended_excluded"] += 1
                continue
            if acqdisp != ("A" if code == "P" else "D"):
                audit["direction_invalid"] += 1
                continue
            if any(pd.isna(x) for x in (secdate, trandate, fdate, cdate)):
                audit["date_missing"] += 1
                continue
            if trandate > secdate or trandate > fdate:
                audit["date_inconsistent"] += 1
                continue
            available = max(secdate, fdate, cdate)
            if pd.notna(sigdate) and sigdate > available:
                audit["signature_after_availability"] += 1
                continue
            lag = (available - trandate).days
            if lag < 0 or lag > max_lag_days:
                audit["stale_excluded"] += 1
                continue
            if (pd.isna(shares) or pd.isna(tprice)
                    or not isfinite(shares) or not isfinite(tprice)
                    or shares <= 0 or tprice <= 0):
                audit["amount_invalid"] += 1
                continue
            notional = float(shares) * float(tprice)
            if not isfinite(notional):
                audit["amount_invalid"] += 1
                continue
            decision = bisect_right(days, available)
            if decision == 0 or decision == len(days):
                audit["outside_decisions"] += 1
                continue
            month = rebal[decision]
            if not available < days[decision]:
                raise AssertionError("filing availability not strictly before signal date")
            # A filing id/sequence may repeat. A natural transaction key also
            # prevents a duplicate re-export under a different document id.
            doc_key = (str(dcn), float(seqnum)) if pd.notna(dcn) and pd.notna(seqnum) else None
            econ_key = (str(personid) if pd.notna(personid) else None,
                        trandate, code, float(shares), float(tprice))
            if ((doc_key is not None and doc_key in seen_doc)
                    or econ_key in seen_economic):
                audit["duplicates_excluded"] += 1
                continue
            if doc_key is not None:
                seen_doc.add(doc_key)
            seen_economic.add(econ_key)
            slot = months.setdefault(month, _empty_slot())
            leg = "buy" if code == "P" else "sell"
            slot[f"{leg}_notional"] += notional
            slot[f"{leg}_count"] += 1
            if pd.notna(personid):
                slot["buyers" if leg == "buy" else "sellers"].add(str(personid))
            if code == "P" and any(x in ("CEO", "CFO") for x in (role1, role2, role3, role4)):
                slot["exec_buy_notional"] += notional
                slot["exec_buy_count"] += 1
            slot["first_avail"] = min(slot["first_avail"], available) if slot["first_avail"] else available
            slot["last_avail"] = max(slot["last_avail"], available) if slot["last_avail"] else available
            slot["min_trade_date"] = min(slot["min_trade_date"], trandate) if slot["min_trade_date"] else trandate
            slot["max_trade_date"] = max(slot["max_trade_date"], trandate) if slot["max_trade_date"] else trandate
            audit["qualifying_unique_trades"] += 1
            by_year[month.year] += 1
    flush()
    frame = pd.DataFrame.from_records(rows, columns=OUTPUT_COLS)
    if not frame.empty:
        frame["signal_month"] = pd.to_datetime(frame["signal_month"])
        for name in ("first_avail", "last_avail", "min_trade_date", "max_trade_date"):
            frame[name] = pd.to_datetime(frame[name])
        if frame.duplicated(["permno", "signal_month"]).any():
            raise AssertionError("duplicate stock-month feature rows")
        if not (frame["last_avail"] < frame["signal_month"]).all():
            raise AssertionError("insider information arrived after decision date")
    return frame, {**dict(audit), "events_by_year": dict(sorted(by_year.items()))}
