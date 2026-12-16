"""Frozen diagnostic: do public Form 4 buys flag larger losses on net shorts?

Use production equity targets already summed across the five sleeves on a
common capital base as of formation, before any next-close price or fill
screen. Analyze negative net targets only. Gross weights are in the caller's
capital units. This is a target diagnostic, not drifted inventory.

Exposure is H9's qualifying Form 4 P/A buy with no S/D sell in the formation
signal month. Reuse its cleaning and duplicate keys, but keep the earliest
eligible disclosure rather than the first row in the Parquet file. The max
of SEC, vendor file and change dates must strictly precede the decision,
with at most 30 calendar days from trade to availability. P/A does not establish
venue. Both arms must have a qualifying P/S filing seen at an earlier
decision and available within 365 days of formation. A control is such a
prior reporter with no qualifying P/S this signal month. This proxy does
not certify current issuer feed completeness and selects recent reporters.

Match one control per buy, with replacement, in the same historical SIC2
when the buy has an unambiguous classification inside an effective CRSP
interval. Do not relax a known industry. If it is unknown, match on size
and volatility only. In both modes minimize the sum of absolute log gaps
scaled by calipers (2x size, 1.5x volatility), ties by ascending PERMNO.
Use lagged market cap and sample SD over the past 60 sessions through the
formation close (at least 40 valid CRSP total returns).

Primary outcome: 20 sessions after next-close entry, capped at the next
scheduled rebalance execution (including carry to that close). Secondary:
5 sessions. Keep the same pairs for both. Freeze matches before checking
both entry prices and realized returns; drop unavailable pairs, no rematch.
Compound CRSP total returns including delistings; bridge NaN sessions at
zero as in the ledger, but all-missing labels are unknown. A positive stock
return is a short loss. Apply the treated gross weight to both pair members.
This is a descriptive gross P&L diagnostic, before borrow and fees, with no
RF subtraction, causal inference or strategy adoption claim.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable

import numpy as np
import pandas as pd

from data_loader import ROOT, iter_parquet_slice
from research_insider_alpha import COLS as INSIDER_COLS, INSIDER_PATH
from research_insider_opportunistic_h9 import _event_available, _filter_deduplicate_source_order


SECINFO = ROOT / "Data" / "Compustat" / "raw" / "crsp_secinfo.parquet"
FEED_START = pd.Timestamp("2010-01-01")
FEED_END = pd.Timestamp("2025-12-31")
REPORT_LOOKBACK = pd.Timedelta(days=365)
MAX_FILING_LAG = 30
CALIPERS = np.log([2.0, 1.5])
HORIZONS = (5, 20)


def _earliest_eligible_trades(rows: Iterable[tuple], as_of: pd.Timestamp) -> list[tuple[pd.Timestamp, str]]:
    """Return retained (availability, P/S code) from raw INSIDER_COLS tuples for one PERMNO.

    Contract: cdate is the recorded vendor change/revision date. It is
    required, and each supplied row's values are usable no earlier than
    max(secdate, fdate, cdate). Do not impute cdate, move a revised row back
    to the original SEC date, or let an ineligible row claim duplicate keys.
    As in H9, exclude filings marked amended and use a strict date cutoff.

    Exact-as-of invariance: with the same scanned history, a prefix produced
    at any decision t equals the rows with availability < t from a run with
    a later cutoff. Adding/removing rows available on or after t or changing
    physical row order cannot change that prefix. This is conditional on
    the original rows being retained and timestamps being truthful; an
    overwritten/deleted vendor vintage cannot be recovered from this file.

    >>> T = pd.Timestamp
    >>> early = (1, T('2015-01-28'), T('2015-01-26'), None, T('2015-01-28'),
    ...          T('2015-01-28'), 'doc', 1, '4', 'owner', None, None, None, None,
    ...          'P', 'A', 10., 20., None)
    >>> late = early[:5] + (T('2015-02-02'),) + early[6:]
    >>> expected = [(T('2015-01-28'), 'P')]
    >>> _earliest_eligible_trades([late, early], T('2015-01-30')) == expected
    True
    >>> _earliest_eligible_trades([late, early], T('2015-02-27')) == expected
    True
    >>> _earliest_eligible_trades([early], T('2015-01-28')) == []
    True
    """
    cutoff = pd.Timestamp(as_of)
    if pd.isna(cutoff) or cutoff.tz is not None or cutoff != cutoff.normalize():
        raise ValueError("Insider cutoff must be a finite naive decision date")
    ordered = []
    first_permno = None
    for row in rows:
        if first_permno is None:
            first_permno = row[0]
        elif row[0] != first_permno:
            raise ValueError("Insider deduplication requires one PERMNO at a time")
        available = _event_available(row)
        if available is not None and available < cutoff:
            ordered.append((available, row))
    # Content-based tie, independent of file order and scan batch boundaries.
    # The existing H9 filter greedily claims both keys only for eligible rows.
    ordered.sort(key=lambda pair: (pair[0], tuple(map(repr, pair[1][1:]))))
    kept = _filter_deduplicate_source_order([row for _, row in ordered], Counter(), MAX_FILING_LAG)
    return [(available, row[14]) for row, available in kept]


def _insider_asof_counts(decisions: pd.DatetimeIndex, permnos: set) -> dict:
    """Scan relevant names once, buffering raw rows for at most one PERMNO."""
    dates = list(decisions)
    by_date = defaultdict(list)
    permno, rows = None, []

    def flush() -> None:
        if not rows:
            return
        counts = {}
        for available, code in _earliest_eligible_trades(rows, dates[-1]):
            k = bisect_right(dates, available)
            # Pre-boundary filings can claim duplicate keys but emit no signal.
            if k == 0:
                continue
            if k >= len(dates) or available >= dates[k]:
                raise AssertionError("Disclosure is not strictly earlier than its decision")
            cell = counts.setdefault(k, [0, 0, available])
            cell[0 if code == "P" else 1] += 1
            cell[2] = available  # Retained rows are ordered by availability.
        for k, (buy, sell, last) in counts.items():
            by_date[dates[k]].append((permno, buy, sell, last))

    # With the 30-day eligibility rule this warmup includes earlier copies
    # of an economic transaction first appearing at the opening boundary.
    for batch in iter_parquet_slice(
        INSIDER_PATH, columns=INSIDER_COLS, date_column="fdate",
        start=dates[0] - pd.Timedelta(days=MAX_FILING_LAG), end=dates[-1],
        permnos=sorted(permnos),
    ):
        selected = batch.loc[batch.formtype.eq("4") & batch.trancode.isin(("P", "S")), INSIDER_COLS]
        for row in selected.itertuples(index=False, name=None):
            if permno is None or row[0] != permno:
                if permno is not None and row[0] < permno:
                    raise ValueError("Insider file is not sorted by PERMNO")
                flush()
                rows.clear()
                permno = row[0]
            rows.append(row)
    flush()
    columns = ["permno", "buy_count", "sell_count", "last_avail"]
    return {t: pd.DataFrame(items, columns=columns).set_index("permno", verify_integrity=True)
            for t, items in by_date.items()}


def _sic_by_month(shorts: dict[pd.Timestamp, pd.Series]) -> dict:
    keys = ["formation_date", "permno"]
    short_keys = [(t, p) for t, w in shorts.items() for p in w.index]
    if not short_keys or not SECINFO.is_file():
        return {}
    wanted = pd.DataFrame(short_keys, columns=keys)
    source = pd.read_parquet(
        SECINFO, columns=["permno", "siccd", "secinfostartdt", "secinfoenddt"],
        filters=[("permno", "in", sorted(map(int, wanted.permno.unique())))],
    )
    source["secinfostartdt"] = pd.to_datetime(source.secinfostartdt)
    source["secinfoenddt"] = pd.to_datetime(source.secinfoenddt)
    matched = wanted.merge(source, on="permno", how="inner")
    active = (matched.secinfostartdt.le(matched.formation_date)
              & matched.secinfoenddt.ge(matched.formation_date))
    sic = pd.to_numeric(matched.siccd)
    matched["sic2"] = (sic // 100).where(sic.between(100, 9899))
    effective = matched.loc[active, keys + ["sic2"]].drop_duplicates()
    # Conflicting overlaps are unknown; do not resolve by file order.
    effective = effective.loc[~effective.duplicated(keys, keep=False)].dropna(subset=["sic2"])
    return {t: g.set_index("permno").sic2 for t, g in effective.groupby("formation_date")}


def _features(d, i: int, ids: pd.Index) -> np.ndarray:
    returns = d.ret.iloc[max(0, i - 59):i + 1].reindex(columns=ids).to_numpy(dtype=float)
    valid = np.isfinite(returns) & (returns >= -1)
    vol = np.full(len(ids), np.nan)
    enough = valid.sum(axis=0) >= 40
    if enough.any():
        sample = np.where(valid[:, enough], returns[:, enough], np.nan)
        vol[enough] = np.nanstd(sample, axis=0, ddof=1)
    values = np.column_stack((d.mcap.iloc[i].reindex(ids).to_numpy(dtype=float), vol))
    return np.log(np.where(np.isfinite(values) & (values > 0), values, np.nan))


def _match(features, sector, treated, control) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.isfinite(features).all(axis=1)
    pool = np.flatnonzero(control & valid)
    a, b = [], []
    for idx in np.flatnonzero(treated & valid):
        candidates = pool[sector[pool] == sector[idx]] if np.isfinite(sector[idx]) else pool
        gap = np.abs(features[candidates] - features[idx]) / CALIPERS
        admissible = (gap <= 1.0 + 1e-12).all(axis=1)
        if admissible.any():
            a.append(idx)
            b.append(candidates[admissible][gap[admissible].sum(axis=1).argmin()])
    return np.asarray(a, dtype=np.intp), np.asarray(b, dtype=np.intp), valid


def _label(path: np.ndarray) -> np.ndarray:
    missing = np.isnan(path)
    valid = (~missing).any(axis=0) & (missing | (np.isfinite(path) & (path >= -1))).all(axis=0)
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.prod(1.0 + np.where(missing, 0.0, path), axis=0) - 1.0
    return np.where(valid & np.isfinite(result), result, np.nan)


def _measure(d, days, next_pos, i, ids, gross, sector, a, b, row) -> None:
    entry = i + 1
    # Old inventory earns the next execution day's return before the close trade.
    n20 = min(20, next_pos + 1 - entry) if next_pos is not None else 0
    usable = n20 >= 5 and entry + n20 < len(days)
    row["entry_date"] = days[entry] if entry < len(days) else pd.NaT
    row["end_5d"] = days[entry + 5] if usable else pd.NaT
    row["end_20d"] = days[entry + n20] if usable else pd.NaT
    row["sessions_20d"] = n20 if usable else 0
    row["calendar_usable"] = usable
    row["n_pairs_calendar_unavailable"] = 0 if usable else len(a)
    row["gross_pairs_calendar_unavailable"] = 0.0 if usable else float(gross[a].sum())
    common = np.zeros(len(a), dtype=bool)
    missing_entry = np.zeros_like(common)
    missing_label = np.zeros_like(common)
    bridged = np.zeros_like(common)
    if usable and len(a):
        used, offsets = np.unique(np.r_[a, b], return_inverse=True)
        ai, bi = offsets[:len(a)], offsets[len(a):]
        selected = ids[used]
        prices = d.close.iloc[entry].reindex(selected).to_numpy(dtype=float)
        priced = np.isfinite(prices) & (prices > 0)
        missing_entry = ~(priced[ai] & priced[bi])
        path = d.ret.iloc[entry + 1:entry + n20 + 1].reindex(columns=selected).to_numpy(dtype=float)
        labels = {5: _label(path[:5]), 20: _label(path)}
        label_ok = np.isfinite(labels[5]) & np.isfinite(labels[20])
        missing_label = ~missing_entry & ~(label_ok[ai] & label_ok[bi])
        common = ~(missing_entry | missing_label)
        bridge = np.isnan(path).any(axis=0)
        bridged = common & (bridge[ai] | bridge[bi])

    for name, mask in (("pairs_missing_entry", missing_entry), ("pairs_missing_label", missing_label),
                       ("common_pairs", common), ("common_sic_pairs", common & np.isfinite(sector[a])),
                       ("common_bridged_pairs", bridged)):
        row[f"n_{name}"] = int(mask.sum())
        row[f"gross_{name}"] = float(gross[a[mask]].sum())
    unique_controls = np.unique(b[common])
    row["n_unique_common_controls"] = len(unique_controls)
    row["gross_unique_common_controls_actual"] = float(gross[unique_controls].sum())
    for h in HORIZONS:
        if common.any():
            event, ctrl, w = labels[h][ai[common]], labels[h][bi[common]], gross[a[common]]
            stats = (np.average(event, weights=w), np.average(ctrl, weights=w),
                     np.average(event - ctrl, weights=w), np.average(event > 0, weights=w),
                     np.average(ctrl > 0, weights=w))
        else:
            stats = (np.nan,) * 5
        for name, value in zip(("buy_short_loss", "control_short_loss", "short_loss_diff",
                                "buy_loss_rate", "control_loss_rate"), stats):
            row[f"{name}_{h}d"] = float(value)


def _summary(monthly: pd.DataFrame) -> pd.DataFrame:
    common = monthly.loc[monthly.n_common_pairs.gt(0)]
    rows = []
    for h in HORIZONS:
        diff = common[f"short_loss_diff_{h}d"]
        rows.append({
            "horizon_sessions": h, "primary": h == 20,
            "n_months": len(monthly), "n_common_months": len(common),
            "n_net_short_stock_months": int(monthly.n_net_shorts.sum()),
            "n_prior_reporter_stock_months": int(monthly.n_prior_reporter_shorts.sum()),
            "n_buy_flag_stock_months": int(monthly.n_buy_flag_shorts.sum()),
            "n_treated_stock_months": int(monthly.n_treated_shorts.sum()),
            "n_no_match": int(monthly.n_no_match.sum()),
            "n_matched_pairs": int(monthly.n_matched_pairs.sum()),
            "n_common_pairs": int(common.n_common_pairs.sum()),
            "n_common_sic_pairs": int(common.n_common_sic_pairs.sum()),
            "gross_treated_stock_months": float(monthly.gross_treated_shorts.sum()),
            "gross_common_pairs": float(common.gross_common_pairs.sum()),
            "mean_actual_sessions": (common.sessions_20d.mean() if h == 20
                                     else (5.0 if len(common) else np.nan)),
            "mean_monthly_buy_short_loss": common[f"buy_short_loss_{h}d"].mean(),
            "mean_monthly_control_short_loss": common[f"control_short_loss_{h}d"].mean(),
            "mean_monthly_short_loss_diff": diff.mean(),
            "pooled_gross_weighted_short_loss_diff": (np.average(diff, weights=common.gross_common_pairs)
                                                      if len(common) else np.nan),
            "mean_monthly_buy_loss_rate": common[f"buy_loss_rate_{h}d"].mean(),
            "mean_monthly_control_loss_rate": common[f"control_loss_rate_{h}d"].mean(),
        })
    return pd.DataFrame(rows)


def diagnose(d, net_targets: dict[pd.Timestamp, pd.Series]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return one aggregate row per formation and one summary per horizon.

    Supply the already prepared FactorData and a nonempty mapping from monthly
    formation dates in d.rebal to summed signed equity target weights by
    PERMNO. Supply as-of formation targets before screening for next-close
    execution prices or fills; both entry prices are checked after matching.
    No CRSP daily data loads, security/event outputs or writes here. Positive
    loss differences mean the buy-flagged shorts lost more gross.
    """
    days, rebal = pd.DatetimeIndex(d.close.index), pd.DatetimeIndex(d.rebal)
    targets = {pd.Timestamp(t): w for t, w in net_targets.items()}
    if (not targets or len(targets) != len(net_targets) or not rebal.is_unique
            or not rebal.is_monotonic_increasing or not rebal.isin(days).all()
            or rebal.tz is not None or not rebal.to_period("M").is_unique
            or not (rebal == rebal.normalize()).all()
            or not pd.DatetimeIndex(list(targets)).isin(rebal).all()):
        raise ValueError("Net target dates must be unique naive monthly formation dates on d.rebal")
    if (not days.is_unique or not days.is_monotonic_increasing or days.tz is not None
            or not days.equals(d.ret.index) or not days.equals(d.mcap.index)):
        raise ValueError("Daily return, close and market cap panels must share one ordered calendar")
    shorts = {}
    for t, w in sorted(targets.items()):
        if (not isinstance(w, pd.Series) or not w.index.is_unique
                or not w.index.isin(d.close.columns).all()
                or not w.index.isin(d.ret.columns).all()
                or not w.index.isin(d.mcap.columns).all()):
            raise ValueError(f"Invalid net target securities at {t.date()}")
        w = w.astype(float)
        if not np.isfinite(w.to_numpy()).all():
            raise ValueError(f"Invalid net target weight at {t.date()}")
        shorts[t] = -w.loc[w.lt(0)].sort_index()

    sic = _sic_by_month(shorts)
    # Preserve H9's full recorded calendar up to the final requested date.
    final = max(shorts)
    scan = rebal[(rebal >= FEED_START) & (rebal <= min(final, FEED_END))]
    short_ids = {p for w in shorts.values() for p in w.index}
    by_date = _insider_asof_counts(scan, short_ids) if len(scan) >= 2 and short_ids else {}

    last_report, rows = {}, []
    empty = pd.Series(dtype=float)
    for k, t in enumerate(rebal):
        if t > final:
            break
        events_t = by_date.get(t)
        if t in shorts:
            gross_series = shorts[t]
            ids, gross = gross_series.index, gross_series.to_numpy(dtype=float)
            history_start = t - REPORT_LOOKBACK
            history_ready = bool(len(scan) >= 2 and scan[0] <= history_start and t <= FEED_END)
            prior = np.fromiter((history_ready and last_report.get(p, pd.Timestamp.min) >= history_start
                                 for p in ids), dtype=bool, count=len(ids))
            if events_t is None:
                current = buy_flag = np.zeros(len(ids), dtype=bool)
            else:
                current = ids.isin(events_t.index)
                buy = events_t.buy_count.reindex(ids, fill_value=0).to_numpy()
                sell = events_t.sell_count.reindex(ids, fill_value=0).to_numpy()
                buy_flag = (buy > 0) & (sell == 0)
            treated, control = prior & buy_flag, prior & ~current
            sector = sic.get(t, empty).reindex(ids).to_numpy(dtype=float, na_value=np.nan)
            i = days.get_loc(t)
            next_pos = days.get_loc(rebal[k + 1]) if k + 1 < len(rebal) else None
            eligible = np.flatnonzero(treated | control)
            features = np.full((len(ids), 2), np.nan)
            if treated.any():
                features[eligible] = _features(d, i, ids[eligible])
            a, b, valid = _match(features, sector, treated, control)
            matched = np.zeros(len(ids), dtype=bool)
            matched[a] = True
            no_match = treated & ~matched
            row = {"formation_date": t, "history_window_available": history_ready}
            for name, mask in (("net_shorts", np.ones(len(ids), dtype=bool)),
                               ("prior_reporter_shorts", prior), ("buy_flag_shorts", buy_flag),
                               ("buy_flag_without_prior_reporting", buy_flag & ~prior),
                               ("treated_shorts", treated), ("control_shorts", control),
                               ("no_match", no_match), ("no_match_missing_features", no_match & ~valid),
                               ("no_match_no_admissible_control", no_match & valid),
                               ("matched_pairs", matched), ("matched_sic_pairs", matched & np.isfinite(sector))):
                row[f"n_{name}"] = int(mask.sum())
                row[f"gross_{name}"] = float(gross[mask].sum())
            _measure(d, days, next_pos, i, ids, gross, sector, a, b, row)
            rows.append(row)
        if events_t is not None:
            # This month's filings cannot establish prior reporting for this month's match.
            last_report.update(events_t.last_avail.items())
    monthly = pd.DataFrame(rows)
    return monthly, _summary(monthly)
