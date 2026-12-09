"""H6 prespecified Form 4 event controls in the frozen five-leg PB capital ledger.

Run after independent code review. Exactly one CRSP process and no licensed rows saved.
The repeatedly studied 2015+ window is development history, not fresh OOS.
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
from research_ibes_fiveleg_ablation import max_drawdown, paired_capital_bootstrap
from research_insider_alpha import build_insider_monthly
from research_new_data_alpha import _nw_t, _signal_matrix

COST = 0.001
START, END = pd.Timestamp("2015-01-01"), pd.Timestamp("2025-10-31")
FIVE_LEGS = tuple(p01.LEGS)
SPECS = (("buy", "buy_count", 1, 1),
         ("cluster", "buyer_count", 1, 2),
         ("exec", "exec_buy_count", 1, 1),
         ("sell", "sell_count", -1, 1))


def event_target(ids: pd.Index, caps: pd.Series, buy: pd.Series, sell: pd.Series,
                 feature: pd.Series, direction: int, threshold: int) -> tuple[pd.Series, dict]:
    """Replicate the frozen size-quintile matched event screen, without outcomes."""
    b = buy.reindex(ids).fillna(0.0)
    s = sell.reindex(ids).fillna(0.0)
    active = feature.reindex(ids).fillna(0.0).ge(threshold)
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
            weights = pd.concat((a, -c)) if direction == 1 else pd.concat((c, -a))
    if weights.index.has_duplicates or (len(weights) and
            (not np.isclose(weights.clip(lower=0).sum(), 1.0, atol=1e-12)
             or not np.isclose(-weights.clip(upper=0).sum(), 1.0, atol=1e-12))):
        raise AssertionError("matched event target is invalid")
    return weights, {"n_active": na, "n_control": nc, "n_matched_active": used,
                     "n_long": int(weights.gt(0).sum()),
                     "n_short": int(weights.lt(0).sum())}


def event_targets(d, source: pd.DataFrame, feature: str, direction: int,
                  threshold: int, lag: int) -> tuple[dict, pd.DataFrame]:
    if not source.empty and not source.last_avail.lt(source.signal_month).all():
        raise AssertionError("same-day Form 4 filing reached decision")
    buy = _signal_matrix(source, "buy_count", d.rebal, d.univ.columns)
    sell = _signal_matrix(source, "sell_count", d.rebal, d.univ.columns)
    sig = _signal_matrix(source, feature, d.rebal, d.univ.columns)
    targets, counts = {}, []
    for t in d.rebal[:-2]:
        eligible = d.univ.loc[t].astype(bool) & d.mcap.loc[t].gt(0)
        ids = eligible.index[eligible]
        w, count = event_target(ids, d.mcap.loc[t], buy.loc[t], sell.loc[t],
                                sig.loc[t], direction, threshold)
        targets[t] = w
        counts.append({"formation_date": t, "lag": lag, "feature": feature,
                       "direction": direction, **count})
    del buy, sell, sig
    gc.collect()
    return targets, pd.DataFrame(counts)


def check_frozen_counts(counts: pd.DataFrame) -> None:
    old = pd.read_csv(OUT / "monthly_screen.csv", parse_dates=["formation_date"])
    old = old.loc[old.signal.eq(counts.feature.iloc[0])]
    old = old[["formation_date", "n_active", "n_control", "n_long", "n_short"]].reset_index(drop=True)
    now = counts[old.columns].reset_index(drop=True)
    if len(now) != 190 or len(old) != 190:
        raise AssertionError("frozen Form 4 screen is incomplete")
    if not np.array_equal(now.formation_date.to_numpy(dtype="datetime64[ns]"),
                          old.formation_date.to_numpy(dtype="datetime64[ns]")):
        raise AssertionError("frozen Form 4 formation dates differ")
    cols = ["n_active", "n_control", "n_long", "n_short"]
    if not np.array_equal(now[cols].to_numpy(), old[cols].to_numpy()):
        raise AssertionError("frozen Form 4 group counts differ")


def allocation(base: pd.DataFrame, name: str) -> pd.DataFrame:
    if base.isna().any().any() or tuple(base.columns) != FIVE_LEGS:
        raise AssertionError("invalid frozen five-leg allocation")
    frac = 0.0 if name == "base5" else (0.05 if name.endswith("_05") else 0.10)
    if name == "base5":
        w = base.assign(insider=0.0)
    elif name == "cash10":
        w = base.mul(0.9).assign(insider=0.0)
    elif name.startswith("replace_small_"):
        w = base.assign(insider=base.small.copy())
        w["small"] = 0.0
    else:
        w = base.mul(1.0 - frac).assign(insider=frac)
    if not np.isfinite(w.to_numpy()).all() or (w < 0).any().any() or (w.sum(axis=1) > 1.0 + 1e-12).any():
        raise AssertionError("invalid capital weights")
    return w


def summarize(mon: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for period, frame in (("all", mon),
                          ("early", mon.loc[mon.formation_date.lt("2020-01-01")]),
                          ("late", mon.loc[mon.formation_date.ge("2020-01-01")])):
        base = frame.loc[frame.variant.eq("base5")].set_index("formation_date").sort_index()
        market = base.mkt.to_numpy(dtype=float)
        for name, group in frame.groupby("variant", sort=False):
            x = group.set_index("formation_date").sort_index().reindex(base.index)
            if x.total_net.isna().any() or not x.rf.equals(base.rf) or not x.mkt.equals(base.mkt):
                raise AssertionError(f"unaligned {period}/{name}")
            r, rf = x.total_net.to_numpy(dtype=float), x.rf.to_numpy(dtype=float)
            active = x.total_net - base.total_net
            rows.append({"period": period, "variant": name, "months": len(x),
                         "net_cagr": float(np.prod(1 + r)**(12/len(r)) - 1),
                         "rf_cagr": float(np.prod(1 + rf)**(12/len(r)) - 1),
                         "market_cagr": float(np.prod(1 + market)**(12/len(r)) - 1),
                         "sharpe_excess_rf": float(np.sqrt(12)*(r-rf).mean()/(r-rf).std(ddof=1)),
                         "excess_ann": float(12*(r-rf).mean()),
                         "active_ann_vs_base5": float(12*active.mean()),
                         "active_NW6_t": _nw_t(active),
                         "market_beta": float(np.cov(r, market, ddof=1)[0, 1]/np.var(market, ddof=1)),
                         "mdd": max_drawdown(r),
                         "mean_turnover": float(x.turnover.mean()),
                         "mean_trade_cost": float(x.trade_cost.mean()),
                         "mean_borrow_fee": float(x.borrow_fee.mean()),
                         "trade_months": int((x.n_long.gt(0) & x.n_short.gt(0)).sum())})
    return pd.DataFrame(rows)


def run() -> None:
    import exp_combo_methods as ecm

    print("[1/4] reconstruct frozen five-leg books", flush=True)
    legs_all, cand, holdings = ecm.build_legs(books=True)
    books = {name: holdings[name] for name in FIVE_LEGS}
    del legs_all, cand, holdings
    gc.collect()
    leg_frame = b4.leg_natural_frame(books, FIVE_LEGS).loc[p01.LEG_START:].dropna()
    base = ecm.rolling_alloc(leg_frame, "iv", warmup=p01.WARMUP,
                             reest=p01.REEST, vol_win=36)
    base = base.loc[(base.index >= START) & (base.index <= END)]
    if len(base) != 130 or base.isna().any().any():
        raise AssertionError("five-leg window is not 130 complete months")
    del leg_frame
    gc.collect()
    print("[2/4] load single CRSP panel, then stream 30d and 7d Form 4", flush=True)
    d = prepare(start="2010-01-01", end="2025-12-31", top_univ=3000)
    rf_m = p01.rf_monthly(p01.load_rf_daily())
    market, _ = ff_monthly()
    cfg = c1.load_cap_configs()["PB"]
    frozen = pd.read_csv(FIVE / "c1_monthly.csv", parse_dates=["formation_date"])
    frozen = frozen.loc[frozen.subset.eq("base5") & frozen.mix_mode.eq("measured") & frozen.cap_tag.eq("PB")]
    frozen = frozen.set_index("formation_date").reindex(base.index)
    if frozen.total_net.isna().any():
        raise AssertionError("frozen C1 baseline missing months")
    month_rows, recon, target_rows, audits = [], [], [], []

    def evaluate(name: str, insider_book: dict | None, counts: pd.DataFrame | None) -> None:
        w = allocation(base, name)
        use = books if insider_book is None else {**books, "insider": insider_book}
        exp = p03.exposure_from_books(use, w, cost=COST)
        if not exp.index.equals(base.index):
            raise AssertionError(f"{name}: missing exposure months")
        mix = c1.measured_short_mix(use, w, d.mcap, d.univ, dates=exp.index)
        exp = c1.attach_measured_mix(exp, mix)
        ledger, check = p03.build_ledger(exp, rf_m, cfg)
        if check["n_margin_violations"] or not ledger.index.equals(base.index):
            raise AssertionError(f"{name}: margin or month mismatch")
        if name == "base5" and not np.allclose(ledger.total_net, frozen.total_net, rtol=0, atol=1e-10):
            raise AssertionError("base5 does not reproduce frozen C1 PB")
        details = p03.combined_net(use, w, cost=COST, details=True)
        if not np.allclose(details.net, ledger.ls_net, rtol=0, atol=1e-12):
            raise AssertionError(f"{name}: stock/capital P&L differs")
        cnt = counts.set_index("formation_date") if counts is not None else None
        for t, row in ledger.iterrows():
            real = row.realized_month
            if real not in market.index:
                raise AssertionError(f"{name}: market month missing")
            month_rows.append({"formation_date": t, "realized_month": real,
                               "variant": name, "total_net": row.total_net, "rf": row.rf,
                               "mkt": market.loc[real], "ls_net": row.ls_net,
                               "long_notional": row.long_notional,
                               "short_notional": row.short_notional,
                               "cash_interest": row.cash_interest,
                               "financing_cost": row.financing_cost,
                               "borrow_fee": row.borrow_fee,
                               "trade_cost": details.loc[t, "cost"],
                               "turnover": details.loc[t, "turnover"],
                               "n_event": int(cnt.loc[t, "n_active"]) if cnt is not None else 0,
                               "n_long": int(cnt.loc[t, "n_long"]) if cnt is not None else 0,
                               "n_short": int(cnt.loc[t, "n_short"]) if cnt is not None else 0})
        recon.append({"variant": name, **check, "fallback_months": int(mix.fallback_uniform.sum())})
        print(f"  {name}: {len(ledger)} months", flush=True)
        del exp, mix, ledger, details
        gc.collect()

    print("[3/4] baseline and matched-event capital experiments", flush=True)
    evaluate("base5", None, None)
    evaluate("cash10", None, None)
    for lag in (30, 7):
        source, audit = build_insider_monthly(d.rebal, max_lag_days=lag)
        audits.append({"lag_days": lag, **{k: v for k, v in audit.items() if k != "events_by_year"}})
        if source.empty:
            raise AssertionError(f"no Form 4 features at lag={lag}")
        for tag, feature, direction, threshold in SPECS:
            targets, counts = event_targets(d, source, feature, direction, threshold, lag)
            if lag == 30:
                check_frozen_counts(counts)
            target_rows.append(counts)
            empty = pd.Series(dtype=float)
            book = target_book(d, lambda t, i: targets.get(t, empty), d.rebal, COST,
                               execution_prices=d.close, execution_clock="next_close")
            if not base.index.isin(book).all() or not all(m.execution_clock == "next_close" for m in book.values()):
                raise AssertionError(f"{tag}/{lag}: incomplete next-close book")
            variants = [f"ins_{tag}{lag}_10"]
            if lag == 30 and tag in ("buy", "cluster"):
                variants.append(f"ins_{tag}{lag}_05")
            if lag == 30 and tag in ("buy", "cluster", "exec"):
                variants.append(f"replace_small_{tag}{lag}")
            for name in variants:
                evaluate(name, book, counts)
            if lag == 30 and tag == "buy":
                reverse_book = target_book(d, lambda t, i: -targets.get(t, empty),
                                           d.rebal, COST, execution_prices=d.close,
                                           execution_clock="next_close")
                if not base.index.isin(reverse_book).all():
                    raise AssertionError("reverse buy missing next-close months")
                evaluate("ins_reverse_buy30_10", reverse_book, counts)
                del reverse_book
            del targets, counts, book
            gc.collect()
        del source
        gc.collect()
    del books, d
    gc.collect()
    monthly = pd.DataFrame(month_rows)
    pivot = monthly.pivot(index="formation_date", columns="variant", values="total_net")
    if monthly.duplicated(["formation_date", "variant"]).any() or pivot.isna().any().any():
        raise AssertionError("duplicate or missing path months")
    h5 = pd.read_csv(OUT / "ibes_fiveleg_monthly.csv",
                     parse_dates=["formation_date", "realized_month"])
    for name in ("base5", "cash10"):
        actual = monthly.loc[monthly.variant.eq(name)].sort_values("formation_date")
        expected = h5.loc[h5.variant.eq(name)].sort_values("formation_date")
        if len(actual) != 130 or len(expected) != 130:
            raise AssertionError(f"H5 {name} has an incomplete window")
        for col in ("formation_date", "realized_month"):
            a = actual[col].to_numpy(dtype="datetime64[ns]")
            b = expected[col].to_numpy(dtype="datetime64[ns]")
            if not np.array_equal(a, b):
                raise AssertionError(f"H5 {name} {col} differs")
        if not np.allclose(actual.total_net, expected.total_net, rtol=0, atol=1e-10):
            raise AssertionError(f"H5 {name} monthly capital return differs")
    stats = summarize(monthly)
    caps = {name: g.set_index("formation_date").sort_index()
            for name, g in monthly.groupby("variant")}
    pairs = []
    for name in caps:
        if name in ("base5", "cash10"):
            continue
        for comparator in ("base5", "cash10"):
            pairs.append({"variant": name, "comparator": comparator,
                          **paired_capital_bootstrap(caps[name], caps[comparator])})
    print("[4/4] writing aggregate monthly outputs", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(OUT / "insider_h6_monthly.csv", index=False)
    stats.to_csv(OUT / "insider_h6_summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "insider_h6_bootstrap.csv", index=False)
    pd.concat(target_rows, ignore_index=True).to_csv(OUT / "insider_h6_counts.csv", index=False)
    pd.DataFrame(recon).to_csv(OUT / "insider_h6_reconciliation.csv", index=False)
    pd.DataFrame(audits).to_csv(OUT / "insider_h6_audit.csv", index=False)
    print(stats.loc[stats.period.eq("all")].to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
