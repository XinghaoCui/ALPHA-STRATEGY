"""Prespecified, point-in-time discovery screen for new IBES and insider data.

Research-only stock-month tests. Signals are available by the actual CRSP
formation close; returns begin after the NEXT close. The signal builders are
reviewed separately. This screen never selects stocks by future return
availability. Pure long-short P&L is not mechanically charged risk-free rate.
A positive screen warrants a separate holdings/capital-ledger validation.
"""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from factors import prepare
from factor_eval import COST, forward_returns_delayed
from research_ibes_alpha import build_ibes_monthly
from research_insider_alpha import build_insider_monthly

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "new_data_alpha_20261208"
START = "2010-01-01"
END = "2025-12-31"
TEST_START = pd.Timestamp("2015-01-01")


def _signal_matrix(frame: pd.DataFrame, feature: str, rebal: pd.DatetimeIndex,
                   permnos: pd.Index) -> pd.DataFrame:
    cols = ["permno", "signal_month", feature]
    src = frame[cols]
    if src.duplicated(cols[:2]).any():
        raise ValueError(f"duplicate security-month in {feature}")
    mat = src.pivot(index="signal_month", columns="permno", values=feature)
    return mat.reindex(index=rebal, columns=permnos)


def _turnover(old: pd.Series, new: pd.Series) -> float:
    """One-way notional change per unit capital, including entry and exit."""
    if old.empty and new.empty:
        return 0.0
    idx = old.index.union(new.index)
    return float((new.reindex(idx, fill_value=0.0)
                  - old.reindex(idx, fill_value=0.0)).abs().sum())


def _nw_t(values: pd.Series, lags: int = 6) -> float:
    y = values.dropna().to_numpy(dtype=float)
    n = len(y)
    if n <= lags + 1:
        return float("nan")
    u = y - y.mean()
    var = float(np.dot(u, u) / n)
    for k in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - k / (lags + 1)) * float(np.dot(u[k:], u[:-k]) / n)
    return float(y.mean() / np.sqrt(var / n)) if var > 0 else float("nan")


def _monthly_rows(d, fwd, signal: pd.DataFrame, name: str, direction: int,
                  kind: str, buy: pd.DataFrame | None = None,
                  sell: pd.DataFrame | None = None,
                  event_min: int = 1) -> pd.DataFrame:
    """Long-short by predetermined direction; size-match sparse event controls."""
    if direction not in (-1, 1):
        raise ValueError("direction must be an economic prior (+1 or -1)")
    records = []
    prev_long = pd.Series(dtype=float)
    prev_short = pd.Series(dtype=float)
    for t in d.rebal[:-1]:
        universe = d.univ.loc[t].astype(bool) & d.mcap.loc[t].gt(0)
        ids = universe.index[universe]
        v = signal.loc[t].reindex(ids)
        x = fwd.loc[t].reindex(ids)
        if x.notna().sum() == 0:
            # The final formation lacks the next-close exit observation.
            if t == d.rebal[-2]:
                continue
            raise AssertionError(f"missing entire next-close outcome at {t}")
        n_missing_future = int(x.isna().sum())
        # The CRSP total return includes available delisting returns; when
        # no next-close label exists, the unfilled position is a cash bridge.
        x = x.fillna(0.0)
        long_w = pd.Series(dtype=float)
        short_w = pd.Series(dtype=float)
        ic = float("nan")
        n_active = 0
        n_control = 0
        if kind == "continuous":
            v = v.dropna()
            if len(v) >= 100 and v.nunique() >= 5:
                lo, hi = v.quantile([0.20, 0.80])
                low, high = v.index[v.lt(lo)], v.index[v.gt(hi)]
                if len(low) >= 20 and len(high) >= 20:
                    long_ids, short_ids = (high, low) if direction == 1 else (low, high)
                    long_w = pd.Series(1.0 / len(long_ids), index=long_ids)
                    short_w = pd.Series(1.0 / len(short_ids), index=short_ids)
                    ic = float(v.corr(x.reindex(v.index), method="spearman"))
                    n_active = len(v)
                    n_control = len(low) + len(high)
        elif kind == "event":
            if buy is None or sell is None:
                raise ValueError("event screen requires buy and sell activity panels")
            b = buy.loc[t].reindex(ids).fillna(0.0)
            s = sell.loc[t].reindex(ids).fillna(0.0)
            active = v.fillna(0.0).ge(event_min)
            control = b.eq(0) & s.eq(0)
            n_active, n_control = int(active.sum()), int(control.sum())
            if n_active >= 15 and n_control >= 100:
                sizes = d.mcap.loc[t].reindex(ids)
                bins = pd.qcut(sizes.rank(method="first"), 5, labels=False)
                aw, cw = {}, {}
                for k in range(5):
                    group = bins.eq(k)
                    active_ids = ids[group & active]
                    control_ids = ids[group & control]
                    if len(active_ids) and len(control_ids) >= 10:
                        for stock in active_ids:
                            aw[stock] = 1.0 / n_active
                        for stock in control_ids:
                            cw[stock] = len(active_ids) / n_active / len(control_ids)
                if sum(aw.values()) >= 0.8 and sum(cw.values()) >= 0.8:
                    # Renormalize both legs after excluding bins with no controls.
                    a = pd.Series(aw, dtype=float)
                    c = pd.Series(cw, dtype=float)
                    a /= a.sum()
                    c /= c.sum()
                    long_w, short_w = (a, c) if direction == 1 else (c, a)
        else:
            raise ValueError(f"unknown screen type: {kind}")
        gross = (float((x.reindex(long_w.index) * long_w).sum())
                 - float((x.reindex(short_w.index) * short_w).sum()))
        traded = _turnover(prev_long, long_w) + _turnover(prev_short, short_w)
        cost = COST * traded
        records.append({"formation_date": t, "signal": name, "gross": gross,
                        "cost": cost, "net": gross - cost, "turnover": traded,
                        "ic": ic, "n_active": n_active, "n_control": n_control,
                        "n_universe": len(ids), "n_future_missing": n_missing_future,
                        "n_long": len(long_w), "n_short": len(short_w)})
        prev_long, prev_short = long_w, short_w
    return pd.DataFrame(records)


def _summary(rows: pd.DataFrame, period: str, base: pd.Series) -> dict:
    x = rows.set_index("formation_date")
    if period == "development":
        x = x.loc[x.index < TEST_START]
    else:
        x = x.loc[x.index >= TEST_START]
    net = x["net"]
    vol = net.std(ddof=1)
    common = net.index.intersection(base.index)
    return {"signal": rows["signal"].iloc[0], "period": period,
            "months": len(net), "trade_months": int((x.n_long > 0).sum()),
            "avg_coverage": float((x.n_active / x.n_universe).mean()),
            "avg_future_missing": float((x.n_future_missing / x.n_universe).mean()),
            "gross_ann": float(x.gross.mean() * 12),
            "net_ann": float(net.mean() * 12),
            "net_diagnostic_sharpe": float(net.mean() / vol * np.sqrt(12)) if vol > 0 else np.nan,
            "net_NW_t6": _nw_t(net),
            "mean_turnover": float(x.turnover.mean()),
            "mean_IC": float(x.ic.mean()),
            "IC_NW_t6": _nw_t(x.ic),
            "corr_existing_fiveleg_pnl": float(net.reindex(common).corr(base.reindex(common)))
            if len(common) >= 24 else np.nan}


def run() -> None:
    # This is the only high-memory CRSP task; feature builders run serially.
    d = prepare(start=START, end=END, top_univ=3000)
    fwd = forward_returns_delayed(d, execution_lag=1)
    base = pd.read_csv(ROOT / "results/fiveleg_improvement_20261201/p03_pb/p03_ledger_monthly.csv",
                       parse_dates=["formation_date"]).set_index("formation_date")["ls_net"]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    ibes = build_ibes_monthly(d.rebal)
    if not ibes.empty:
        if not (ibes.source_date < ibes.signal_month).all():
            raise AssertionError("same-day or future IBES snapshot entered screen")
        for feature in ("revision_breadth", "neg_dispersion"):
            signal = _signal_matrix(ibes, feature, d.rebal, d.univ.columns)
            rows.append(_monthly_rows(d, fwd, signal, feature, 1, "continuous"))
            del signal
    del ibes
    gc.collect()
    insider, audit = build_insider_monthly(d.rebal)
    if not insider.empty:
        if not (insider.last_avail < insider.signal_month).all():
            raise AssertionError("same-day or future insider filing entered screen")
        buy = _signal_matrix(insider, "buy_count", d.rebal, d.univ.columns)
        sell = _signal_matrix(insider, "sell_count", d.rebal, d.univ.columns)
        for feature, direction, min_count in (("buy_count", 1, 1),
                                              ("buyer_count", 1, 2),
                                              ("exec_buy_count", 1, 1),
                                              ("sell_count", -1, 1)):
            sig = _signal_matrix(insider, feature, d.rebal, d.univ.columns)
            rows.append(_monthly_rows(d, fwd, sig, feature, direction, "event",
                                      buy, sell, event_min=min_count))
            del sig
        del buy, sell
    del insider
    gc.collect()
    if not rows:
        raise RuntimeError("no eligible signal-month observations")
    out = pd.concat(rows, ignore_index=True)
    summaries = pd.DataFrame([_summary(a, period, base) for a in rows
                              for period in ("development", "test")])
    # Aggregates only; no licensed security-level data leave the local Data tree.
    out.to_csv(OUT / "monthly_screen.csv", index=False)
    summaries.to_csv(OUT / "summary.csv", index=False)
    pd.Series({k: v for k, v in audit.items() if k != "events_by_year"}).to_csv(OUT / "insider_audit.csv")
    pd.Series(audit["events_by_year"]).to_csv(OUT / "insider_events_by_year.csv")
    print(summaries.to_string(index=False, float_format=lambda z: f"{z:.4f}"))


if __name__ == "__main__":
    run()
