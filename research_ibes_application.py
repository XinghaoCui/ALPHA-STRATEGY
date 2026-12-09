"""Pre-registered link-quality and long-only application of IBES revisions.

One CRSP process, bounded IBES scans, frozen signal controls, and an existing
continuous-inventory ledger. The 2015+ interval is reused development history.
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MARKET = ROOT / "results" / "market_outperformance_20261127"
sys.path.insert(0, str(MARKET))

from benchmark import cagr, ff_monthly, long_only_ledger, mdd, sharpe_excess
from factor_eval import forward_returns_delayed
from factor_fundamentals_ext import load_industry_map
from factors import prepare
from index_enhance import tilt_weights, within_group_z
from research_ibes_alpha import build_ibes_monthly
from research_new_data_alpha import OUT, _monthly_rows, _nw_t, _signal_matrix

START = "2010-01-01"
END = "2025-12-31"
TEST_START = pd.Timestamp("2015-01-01")
COST = 0.001
TILT = 0.5
NAMES = ("benchmark", "revision_raw", "revision_3m", "revision_3m_score1")


def _check_frozen(rows: pd.DataFrame, frozen: pd.DataFrame) -> None:
    if not np.array_equal(rows.formation_date.to_numpy(dtype="datetime64[ns]"),
                          frozen.formation_date.to_numpy(dtype="datetime64[ns]")):
        raise AssertionError("formation dates differ from frozen signal screen")
    for col in ("gross", "cost", "net", "turnover", "ic", "n_long", "n_short"):
        if not np.allclose(rows[col], frozen[col], rtol=0, atol=1e-9,
                           equal_nan=True):
            raise AssertionError(f"frozen {rows.signal.iloc[0]} {col} mismatch")


def _period_stats(rows: pd.DataFrame, period: str) -> list[dict]:
    x = rows.loc[rows.formation_date.lt(TEST_START)
                 if period == "development" else
                 rows.formation_date.ge(TEST_START)]
    dates = x.loc[x.variant.eq("benchmark"), "formation_date"]
    base = x.loc[x.variant.eq("benchmark")].set_index("formation_date")
    if not dates.is_unique:
        raise AssertionError("duplicate benchmark months")
    out = []
    for name in NAMES:
        a = x.loc[x.variant.eq(name)].set_index("formation_date").reindex(base.index)
        if a.net.isna().any() or len(a) != len(base):
            raise AssertionError(f"unaligned {name} monthly capital returns")
        active = a.net - base.net
        vol = active.std(ddof=1)
        mkt = a.mkt
        beta = float(np.cov(a.net, mkt, ddof=1)[0, 1]
                     / np.var(mkt, ddof=1))
        out.append({
            "period": period, "variant": name, "months": len(a),
            "net_cagr": cagr(a.net), "market_cagr": cagr(mkt),
            "base_cagr": cagr(base.net),
            "cagr_gap_market": cagr(a.net) - cagr(mkt),
            "cagr_gap_base": cagr(a.net) - cagr(base.net),
            "sharpe_excess_rf": sharpe_excess(a.net, a.rf),
            "active_ann": float(12 * active.mean()),
            "active_NW_t6": _nw_t(active),
            "active_IR": float(np.sqrt(12) * active.mean() / vol)
            if vol > 0 else np.nan,
            "tracking_error": float(np.sqrt(12) * vol),
            "market_beta": beta, "max_drawdown": mdd(a.net),
            "mean_turnover": float(a.turnover.mean()),
            "bridge_per_1000_targets": float(1000 * a.n_bridge.sum()
                                              / a.n_target.sum()),
        })
    return out


def run() -> None:
    d = prepare(start=START, end=END, top_univ=3000)
    fwd = forward_returns_delayed(d, execution_lag=1)
    all_rows = build_ibes_monthly(d.rebal)
    if all_rows.empty or not (all_rows.source_date < all_rows.signal_month).all():
        raise AssertionError("invalid IBES availability")
    raw = _signal_matrix(all_rows, "revision_breadth", d.rebal, d.univ.columns)
    del all_rows
    gc.collect()
    smooth = raw.rolling(3, min_periods=2).mean().where(raw.notna())
    frozen = pd.read_csv(OUT / "ibes_mechanism_monthly.csv",
                         parse_dates=["formation_date"])
    for name, mat in (("revision_breadth", raw),
                      ("revision_breadth_3m", smooth)):
        rows = _monthly_rows(d, fwd, mat, name, 1, "continuous")
        expected = frozen.loc[frozen.signal.eq(name)].reset_index(drop=True)
        _check_frozen(rows, expected)
    del frozen
    gc.collect()

    score1_rows = build_ibes_monthly(d.rebal, max_link_score=1)
    if score1_rows.empty or not (score1_rows.source_date < score1_rows.signal_month).all():
        raise AssertionError("invalid score-1 IBES availability")
    raw1 = _signal_matrix(score1_rows, "revision_breadth", d.rebal, d.univ.columns)
    del score1_rows
    gc.collect()
    smooth1 = raw1.rolling(3, min_periods=2).mean().where(raw1.notna())
    score1_ls = _monthly_rows(d, fwd, smooth1, "revision_breadth_3m_score1",
                              1, "continuous")
    del fwd, raw1
    gc.collect()

    ind = load_industry_map(d.close.columns, d.rebal)
    mc = (d.mcap.loc[d.rebal].where(d.univ, 0.0).clip(lower=0)
          .fillna(0.0).astype("float64"))
    total = mc.sum(axis=1)
    if not total.gt(0).all():
        raise AssertionError("zero investable market capitalization")
    base = mc.div(total, axis=0)
    zero = tilt_weights(base, pd.DataFrame(np.nan, index=base.index,
                                           columns=base.columns), TILT)
    if not np.allclose(zero.to_numpy(), base.to_numpy(), rtol=0, atol=1e-12):
        raise AssertionError("zero-active target differs from baseline")
    variants = {"benchmark": base, "zero_active": zero}
    for name, sig in (("revision_raw", raw), ("revision_3m", smooth),
                      ("revision_3m_score1", smooth1)):
        z = within_group_z(sig.where(d.univ), ind, d.mcap, d.univ)
        variants[name] = tilt_weights(base, z, TILT)
        del z
    del raw, smooth, smooth1, ind, mc, zero
    gc.collect()

    forming = d.rebal[:-2]
    books = {}
    mkt, rf = ff_monthly()
    for name, weight in variants.items():
        book = long_only_ledger(weight, d.ret, d.rebal, COST,
                                execution_lag=1).loc[forming]
        book["n_target"] = weight.loc[forming].gt(0).sum(axis=1)
        books[name] = book
        del weight
        gc.collect()
    if not np.allclose(books["benchmark"].net, books["zero_active"].net,
                       rtol=0, atol=1e-12):
        raise AssertionError("zero-active ledger differs from benchmark")
    del variants, d
    gc.collect()

    base_net = books["benchmark"].net
    monthly = []
    for name in NAMES:
        book = books[name]
        for t, row in book.iterrows():
            realized = (t.to_period("M") + 1).to_timestamp(how="end")
            if realized not in mkt.index or realized not in rf.index:
                raise AssertionError(f"missing benchmark month {realized}")
            monthly.append({
                "formation_date": t, "realized_month": realized, "variant": name,
                "gross": row.gross, "net": row.net, "turnover": row.turnover,
                "n_bridge": int(row.n_bridge), "n_target": int(row.n_target),
                "base_net": base_net.loc[t], "mkt": mkt.loc[realized],
                "rf": rf.loc[realized],
            })
    out = pd.DataFrame(monthly)
    if len(out) != 4 * 190 or out.duplicated(["formation_date", "variant"]).any():
        raise AssertionError("unexpected or duplicate output months")
    if not np.allclose(out.loc[out.variant.eq("benchmark"), "net"],
                       out.loc[out.variant.eq("benchmark"), "base_net"]):
        raise AssertionError("benchmark self-reconciliation failed")
    summary = pd.DataFrame([record for period in ("development", "test")
                            for record in _period_stats(out, period)])
    years = (out.assign(year=out.realized_month.dt.year,
                        active=out.net - out.base_net)
             .groupby(["variant", "year"], as_index=False)
             .agg(months=("active", "size"), active_sum=("active", "sum"),
                  total_cost_turnover=("turnover", "sum")))

    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "ibes_application_monthly.csv", index=False)
    summary.to_csv(OUT / "ibes_application_summary.csv", index=False)
    years.to_csv(OUT / "ibes_application_yearly.csv", index=False)
    score1_ls.to_csv(OUT / "ibes_score1_monthly.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    for period in ("development", "test"):
        x = score1_ls.loc[score1_ls.formation_date.lt(TEST_START)
                          if period == "development" else
                          score1_ls.formation_date.ge(TEST_START)]
        vol = x.net.std(ddof=1)
        print(f"score1 LS {period}: n={len(x)} net_ann={12*x.net.mean():.5f} "
              f"diagnostic_sharpe={np.sqrt(12)*x.net.mean()/vol:.4f} "
              f"NW6={_nw_t(x.net):.3f} coverage={(x.n_active/x.n_universe).mean():.3f}")


if __name__ == "__main__":
    run()
