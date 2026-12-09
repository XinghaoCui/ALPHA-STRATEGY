"""Pre-registered H5: IBES revision sleeve in the five-leg capital ledger.

Run only after independent review. One CRSP process; no raw licensed rows saved.
The 2015+ window is reused development history, not independent OOS evidence.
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
sys.path[:0] = [str(FIVE), str(MARKET)]

import b4_quality_core as b4
import c1_capital_efficient as c1
import p01_baseline as p01
import p03_capital_ledger as p03
from benchmark import ff_monthly
from factors import prepare
from holdings_ledger import target_book
from research_ibes_alpha import build_ibes_monthly
from research_new_data_alpha import _nw_t, _signal_matrix

FIVE_LEGS = tuple(p01.LEGS)
IBES = "ibes"
COST = 0.001
FORM_START = pd.Timestamp("2015-01-01")
FORM_END = pd.Timestamp("2025-10-31")
EXPECTED_MONTHS = 130


def ibes_target(signal: pd.Series, eligible: pd.Series) -> pd.Series:
    """Match H1 strict 20/80 quantile selection without future-return filtering."""
    v = signal.loc[eligible[eligible].index].dropna()
    if len(v) < 100 or v.nunique() < 5:
        return pd.Series(dtype=float)
    lo, hi = v.quantile([0.20, 0.80])
    low, high = v.index[v.lt(lo)], v.index[v.gt(hi)]
    if len(low) < 20 or len(high) < 20:
        return pd.Series(dtype=float)
    return pd.concat((pd.Series(1.0 / len(high), index=high),
                      pd.Series(-1.0 / len(low), index=low)))


def ibes_book(d) -> dict:
    source = build_ibes_monthly(d.rebal)
    if source.empty or not source.source_date.lt(source.signal_month).all():
        raise AssertionError("IBES availability gate failed")
    raw = _signal_matrix(source, "revision_breadth", d.rebal, d.close.columns)
    del source
    smooth = raw.rolling(3, min_periods=2).mean().where(raw.notna())
    del raw
    frozen = pd.read_csv(OUT / "ibes_mechanism_monthly.csv",
                         parse_dates=["formation_date"])
    frozen = frozen.loc[frozen.signal.eq("revision_breadth_3m")]
    if len(frozen) != 190 or frozen.formation_date.duplicated().any():
        raise AssertionError("H1 frozen months are missing or duplicated")
    targets = {}
    counts = []
    for t in d.rebal[:-2]:
        eligible = d.univ.loc[t].astype(bool) & d.mcap.loc[t].gt(0)
        target = ibes_target(smooth.loc[t], eligible)
        targets[t] = target
        counts.append((t, int(target.gt(0).sum()), int(target.lt(0).sum())))
    actual = pd.DataFrame(counts, columns=["formation_date", "n_long", "n_short"])
    expected = frozen[["formation_date", "n_long", "n_short"]].reset_index(drop=True)
    dates_match = np.array_equal(actual.formation_date.to_numpy(dtype="datetime64[ns]"),
                                 expected.formation_date.to_numpy(dtype="datetime64[ns]"))
    counts_match = np.array_equal(actual[["n_long", "n_short"]].to_numpy(),
                                  expected[["n_long", "n_short"]].to_numpy())
    if not dates_match or not counts_match:
        raise AssertionError("IBES H1 target counts differ from frozen screen")
    del smooth, frozen, actual, expected
    gc.collect()
    empty = pd.Series(dtype=float)
    book = target_book(d, lambda t, i: targets.get(t, empty), d.rebal, COST,
                       execution_prices=d.close, execution_clock="next_close")
    if not all(m.execution_clock == "next_close" for m in book.values()):
        raise AssertionError("IBES execution clock is not next close")
    return book


def variants(base: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """All allocations are decided before observing the H5 returns."""
    if tuple(base.columns) != FIVE_LEGS or base.isna().any().any():
        raise ValueError("invalid frozen five-leg weights")
    full = base.mul(0.9).assign(**{IBES: 0.10})
    cash = full.copy()
    cash[IBES] = 0.0
    out = {"base5": base.assign(**{IBES: 0.0}),
           "cash10": cash,
           "full6_05": base.mul(0.95).assign(**{IBES: 0.05}),
           "full6_10": full,
           "drop_ibes": cash.copy()}
    for leg in FIVE_LEGS:
        w = full.copy()
        w[leg] = 0.0
        out[f"drop_{leg}"] = w
    for leg in ("small", "neissQ"):
        w = base.assign(**{IBES: base[leg]})
        w[leg] = 0.0
        out[f"replace_{leg}"] = w
    for name, w in out.items():
        if not w.index.equals(base.index) or not np.isfinite(w.to_numpy()).all():
            raise AssertionError(f"invalid {name} weights")
        if (w.to_numpy() < 0).any() or w.sum(axis=1).gt(1.0 + 1e-12).any():
            raise AssertionError(f"invalid {name} allocation budget")
    return out


def paired_capital_bootstrap(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """One paired draw: excess Sharpe difference and total-return CAGR difference."""
    if not a.index.equals(b.index) or not np.allclose(a.rf, b.rf, rtol=0, atol=0):
        raise AssertionError("bootstrap months or risk-free returns differ")
    excess_a, excess_b = a.total_net - a.rf, b.total_net - b.rf
    sh = c1.paired_block_bootstrap(excess_a, excess_b)
    cg = c1.paired_block_bootstrap(a.total_net, b.total_net)
    if sh["n"] != cg["n"]:
        raise AssertionError("bootstrap sample lengths differ")
    return {k: sh[k] for k in ("n", "d_sharpe", "d_sharpe_lo", "d_sharpe_hi",
                              "sig_sharpe")} | {
        k: cg[k] for k in ("d_cagr", "d_cagr_lo", "d_cagr_hi")}


def max_drawdown(returns: np.ndarray) -> float:
    nav = np.r_[1.0, np.cumprod(1.0 + np.asarray(returns, dtype=float))]
    return float(np.min(nav / np.maximum.accumulate(nav) - 1.0))


def _period_metrics(frame: pd.DataFrame, label: str) -> list[dict]:
    base = frame.loc[frame.variant.eq("base5")].set_index("formation_date")
    market = frame.loc[frame.variant.eq("full6_10")].set_index("formation_date")["mkt"]
    rows = []
    for name, group in frame.groupby("variant", sort=False):
        x = group.set_index("formation_date").reindex(base.index)
        if x.total_net.isna().any() or not x.rf.equals(base.rf):
            raise AssertionError(f"unaligned {label}/{name}")
        r = x.total_net.to_numpy(dtype=float)
        rf = x.rf.to_numpy(dtype=float)
        active = x.total_net - base.total_net
        m = market.to_numpy(dtype=float)
        rows.append({
            "period": label, "variant": name, "months": len(x),
            "net_cagr": float(np.prod(1 + r) ** (12 / len(r)) - 1),
            "base_cagr": float(np.prod(1 + base.total_net.to_numpy()) ** (12 / len(r)) - 1),
            "market_cagr": float(np.prod(1 + m) ** (12 / len(r)) - 1),
            "sharpe_excess_rf": float(np.sqrt(12) * (r-rf).mean() / (r-rf).std(ddof=1)),
            "excess_ann": float(12 * (r-rf).mean()),
            "active_ann_vs_base5": float(12 * active.mean()),
            "active_NW6_t": _nw_t(active),
            "market_beta": float(np.cov(r, m, ddof=1)[0, 1] / np.var(m, ddof=1)),
            "mdd": max_drawdown(r),
            "mean_turnover": float(x.turnover.mean()),
            "mean_trade_cost": float(x.trade_cost.mean()),
            "mean_borrow_fee": float(x.borrow_fee.mean()),
        })
    return rows


def run() -> None:
    import exp_combo_methods as ecm

    print("[1/5] production five-leg books", flush=True)
    legs_all, cand, holdings = ecm.build_legs(books=True)
    books = {name: holdings[name] for name in FIVE_LEGS}
    del legs_all, cand, holdings
    gc.collect()
    l5 = b4.leg_natural_frame(books, FIVE_LEGS).loc[p01.LEG_START:].dropna()
    w5 = ecm.rolling_alloc(l5, "iv", warmup=p01.WARMUP,
                           reest=p01.REEST, vol_win=36)
    w5 = w5.loc[(w5.index >= FORM_START) & (w5.index <= FORM_END)]
    if len(w5) != EXPECTED_MONTHS or w5.isna().any().any():
        raise AssertionError("five-leg common window is not 130 complete months")

    print("[2/5] bounded IBES scan and next-close book", flush=True)
    d = prepare(start="2010-01-01", end="2025-12-31", top_univ=3000)
    books[IBES] = ibes_book(d)
    if not w5.index.isin(books[IBES]).all():
        raise AssertionError("IBES book missing a five-leg month")
    mcap, univ = d.mcap, d.univ
    del d
    gc.collect()

    rf_m = p01.rf_monthly(p01.load_rf_daily())
    mkt, _ = ff_monthly()
    cfg = c1.load_cap_configs()["PB"]
    weights = variants(w5)
    monthly, recon = [], []
    base_check = pd.read_csv(FIVE / "c1_monthly.csv", parse_dates=["formation_date"])
    base_check = base_check.loc[(base_check.subset.eq("base5"))
                                & (base_check.mix_mode.eq("measured"))
                                & (base_check.cap_tag.eq("PB"))]
    base_check = base_check.set_index("formation_date").reindex(w5.index)
    if base_check.total_net.isna().any():
        raise AssertionError("frozen C1 base5 months missing")

    print("[3/5] netted inventory, measured borrow mix, PB capital ledger", flush=True)
    for name, w in weights.items():
        exp = p03.exposure_from_books(books, w, cost=COST)
        if not exp.index.equals(w5.index):
            raise AssertionError(f"{name} exposure months differ")
        mix = c1.measured_short_mix(books, w, mcap, univ, dates=exp.index)
        exp = c1.attach_measured_mix(exp, mix)
        led, check = p03.build_ledger(exp, rf_m, cfg)
        if check["n_margin_violations"] or not led.index.equals(w5.index):
            raise AssertionError(f"{name} invalid capital ledger")
        if name == "base5" and not np.allclose(led.total_net, base_check.total_net,
                                               rtol=0, atol=1e-10):
            raise AssertionError("base5 does not reproduce frozen C1 monthly PB")
        det = p03.combined_net(books, w, cost=COST, details=True)
        if not np.allclose(det.net, led.ls_net, rtol=0, atol=1e-12):
            raise AssertionError(f"{name} stock and capital P&L differ")
        for t, row in led.iterrows():
            real = row.realized_month
            if real not in mkt.index:
                raise AssertionError(f"missing market month {real}")
            monthly.append({"formation_date": t, "realized_month": real,
                            "variant": name, "total_net": row.total_net, "rf": row.rf,
                            "mkt": mkt.loc[real], "ls_net": row.ls_net,
                            "long_notional": row.long_notional,
                            "short_notional": row.short_notional,
                            "borrow_fee": row.borrow_fee,
                            "trade_cost": det.loc[t, "cost"],
                            "turnover": det.loc[t, "turnover"],
                            "n_short_names": mix.loc[t, "n_short_names"],
                            "cash_interest": row.cash_interest,
                            "financing_cost": row.financing_cost})
        recon.append({"variant": name, **check,
                      "fallback_months": int(mix.fallback_uniform.sum())})
        print(f"  {name}: {len(led)} months", flush=True)
        del exp, mix, det, led
        gc.collect()
    del books, mcap, univ
    gc.collect()

    mon = pd.DataFrame(monthly)
    pivot = mon.pivot(index="formation_date", columns="variant", values="total_net")
    if mon.duplicated(["formation_date", "variant"]).any() or pivot.isna().any().any():
        raise AssertionError("duplicate or missing monthly variant")
    if not np.allclose(pivot.cash10, pivot.drop_ibes, rtol=0, atol=1e-12):
        raise AssertionError("IBES ablation differs from cash control")
    stats = []
    for period, frame in (("all", mon),
                          ("early", mon.loc[mon.formation_date.lt("2020-01-01")]),
                          ("late", mon.loc[mon.formation_date.ge("2020-01-01")])):
        stats.extend(_period_metrics(frame, period))
    capital = {name: group.set_index("formation_date").sort_index()
               for name, group in mon.groupby("variant")}
    boot = pd.DataFrame([{"compare": f"full6_10-minus-{name}",
                          **paired_capital_bootstrap(capital["full6_10"], capital[name])}
                         for name in ("cash10", "base5")])
    OUT.mkdir(parents=True, exist_ok=True)
    mon.to_csv(OUT / "ibes_fiveleg_monthly.csv", index=False)
    pd.DataFrame(stats).to_csv(OUT / "ibes_fiveleg_summary.csv", index=False)
    boot.to_csv(OUT / "ibes_fiveleg_bootstrap.csv", index=False)
    pd.DataFrame(recon).to_csv(OUT / "ibes_fiveleg_reconciliation.csv", index=False)
    print(pd.DataFrame(stats).query("period == 'all'").to_string(index=False), flush=True)
    print(boot.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
