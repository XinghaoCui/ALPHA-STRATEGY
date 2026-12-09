"""H8 frozen small-leg replacement: cash removal, three/six-month IBES.

Reused 2015-2025 development history. Run only after independent code review.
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
from research_ibes_fiveleg_ablation import ibes_target, paired_capital_bootstrap
from research_ibes_insider_h7 import annual_stats
from research_new_data_alpha import _signal_matrix

COST = 0.001
BEGIN, END = pd.Timestamp("2015-01-01"), pd.Timestamp("2025-10-31")
LEGS = tuple(p01.LEGS)
VARIANTS = ("base5", "remove_small_cash", "replace_small_ibes3", "replace_small_ibes6")


def fixed_allocations(w5: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Transfer only the frozen small allocation; no refit or normalization."""
    if tuple(w5.columns) != LEGS or w5.isna().any().any():
        raise AssertionError("invalid frozen five-leg weights")
    base = w5.assign(ibes=0.0)
    remove = base.copy()
    remove["small"] = 0.0
    replace = remove.copy()
    replace["ibes"] = w5["small"]
    variants = {"base5": base, "remove_small_cash": remove,
                "replace_small_ibes3": replace,
                "replace_small_ibes6": replace.copy()}
    for name, weights in variants.items():
        if not weights.index.equals(w5.index) or not np.isfinite(weights.to_numpy()).all():
            raise AssertionError(f"{name}: missing or invalid weights")
        if weights.lt(-1e-12).any().any() or weights.sum(axis=1).gt(1.0 + 1e-10).any():
            raise AssertionError(f"{name}: invalid budget")
        for leg in LEGS:
            if leg != "small" and not np.array_equal(weights[leg].to_numpy(), w5[leg].to_numpy()):
                raise AssertionError(f"{name}: an original non-small leg changed")
        if name == "base5":
            if not np.array_equal(weights["small"].to_numpy(), w5["small"].to_numpy()) or weights.ibes.ne(0).any():
                raise AssertionError("base5 changed")
        elif weights.small.ne(0).any() or (name == "remove_small_cash" and weights.ibes.ne(0).any()):
            raise AssertionError(f"{name}: small was not removed into cash")
        elif name.startswith("replace") and not np.array_equal(weights.ibes.to_numpy(), w5.small.to_numpy()):
            raise AssertionError(f"{name}: original small budget was not transferred")
    return variants


def signal_books(d, frozen_counts: dict[int, pd.DataFrame] | None = None) -> tuple[dict[str, dict], pd.DataFrame]:
    source = build_ibes_monthly(d.rebal)
    if source.empty or not source.source_date.lt(source.signal_month).all():
        raise AssertionError("IBES snapshot availability failed")
    raw = _signal_matrix(source, "revision_breadth", d.rebal, d.univ.columns)
    del source
    gc.collect()
    signals = {3: raw.rolling(3, min_periods=2).mean().where(raw.notna()),
               6: raw.rolling(6, min_periods=3).mean().where(raw.notna())}
    del raw
    gc.collect()
    books, count_rows = {}, []
    for window, signal in signals.items():
        targets = {}
        for t in d.rebal[:-2]:
            eligible = d.univ.loc[t].astype(bool) & d.mcap.loc[t].gt(0)
            target = ibes_target(signal.loc[t], eligible)
            if target.index.has_duplicates or not np.isfinite(target.to_numpy()).all():
                raise AssertionError(f"IBES{window}/{t}: invalid target")
            targets[t] = target
            count_rows.append({"formation_date": t, "signal": f"ibes{window}",
                               "n_long": int(target.gt(0).sum()),
                               "n_short": int(target.lt(0).sum())})
        if frozen_counts is None:
            frozen_file = "ibes_mechanism_monthly.csv" if window == 3 else "h7_target_counts.csv"
            frozen = pd.read_csv(OUT / frozen_file, parse_dates=["formation_date"])
        else:
            frozen = frozen_counts[window].copy()
        frozen = frozen.loc[frozen.signal.eq("revision_breadth_3m" if window == 3 else "ibes6")]
        actual = pd.DataFrame(r for r in count_rows if r["signal"] == f"ibes{window}")
        if (len(actual) != 190 or len(frozen) != 190
                or not np.array_equal(actual.formation_date.to_numpy(dtype="datetime64[ns]"),
                                      frozen.formation_date.to_numpy(dtype="datetime64[ns]"))
                or not np.array_equal(actual[["n_long", "n_short"]].to_numpy(),
                                      frozen[["n_long", "n_short"]].to_numpy())):
            raise AssertionError(f"IBES{window}: frozen target counts changed")
        book = target_book(d, lambda t, i, a=targets: a.get(t, pd.Series(dtype=float)),
                           d.rebal, COST, execution_prices=d.close,
                           execution_clock="next_close")
        if not all(m.execution_clock == "next_close" for m in book.values()):
            raise AssertionError("IBES execution is not next close")
        books[f"ibes{window}"] = book
        del signal, targets, frozen, actual, book
        gc.collect()
    return books, pd.DataFrame(count_rows)


def run(shared: dict | None = None) -> None:
    import exp_combo_methods as ecm

    if shared is None:
        print("[1/4] reconstruct frozen five legs", flush=True)
        _, _, all_books = ecm.build_legs(books=True)
        books = {leg: all_books[leg] for leg in LEGS}
        del all_books
        gc.collect()
        l5 = b4.leg_natural_frame(books, LEGS).loc[p01.LEG_START:].dropna()
        w5 = ecm.rolling_alloc(l5, "iv", warmup=p01.WARMUP,
                               reest=p01.REEST, vol_win=36).loc[BEGIN:END]
        if len(w5) != 130 or w5.isna().any().any():
            raise AssertionError("invalid common 130-month window")
        del l5
        gc.collect()
        d = None
    else:
        print("[1/4] reuse shared frozen five legs and CRSP panel", flush=True)
        books = {leg: shared["books"][leg] for leg in LEGS}
        w5 = shared["w5"]
        d = shared["data"]
        if tuple(w5.columns) != LEGS or len(w5) != 130 or w5.isna().any().any():
            raise AssertionError("invalid shared common 130-month window")

    weights = fixed_allocations(w5)
    print("[2/4] IBES three/six-month books", flush=True)
    if d is None:
        d = prepare(start="2010-01-01", end="2025-12-31", top_univ=3000)
    frozen_counts = (shared.get("frozen_ibes_counts")
                     if shared is not None else None)
    ibes_books, counts = signal_books(d, frozen_counts=frozen_counts)
    for name in ibes_books:
        if not w5.index.isin(ibes_books[name]).all():
            raise AssertionError(f"{name}: missing book month")
    mcap, univ = d.mcap, d.univ
    del d
    gc.collect()
    rf_m = p01.rf_monthly(p01.load_rf_daily())
    market, _ = ff_monthly()
    cfg = c1.load_cap_configs()["PB"]
    old = pd.read_csv(OUT / "ibes_fiveleg_monthly.csv",
                      parse_dates=["formation_date", "realized_month"])
    refs = {"base5": "base5", "replace_small_ibes3": "replace_small"}
    month_rows, recon = [], []

    print("[3/4] fixed-budget PB capital ledgers", flush=True)
    for name, w in weights.items():
        candidate = ibes_books["ibes6" if name == "replace_small_ibes6" else "ibes3"]
        use = {**books, "ibes": candidate}
        exp, det = p03.exposure_from_books(use, w, cost=COST, return_details=True)
        if not exp.index.equals(w5.index):
            raise AssertionError(f"{name}: exposure months differ")
        mix = c1.measured_short_mix(use, w, mcap, univ, dates=exp.index)
        exp = c1.attach_measured_mix(exp, mix)
        led, check = p03.build_ledger(exp, rf_m, cfg)
        if check["n_margin_violations"] or not led.index.equals(w5.index):
            raise AssertionError(f"{name}: PB ledger invalid")
        if not np.allclose(det.net, led.ls_net, rtol=0, atol=1e-12):
            raise AssertionError(f"{name}: stock ledger mismatch")
        if name in refs:
            frozen = old.loc[old.variant.eq(refs[name])].sort_values("formation_date")
            if (len(frozen) != len(led)
                    or not np.array_equal(frozen.formation_date.to_numpy(dtype="datetime64[ns]"),
                                          led.index.to_numpy(dtype="datetime64[ns]"))
                    or not np.array_equal(frozen.realized_month.to_numpy(dtype="datetime64[ns]"),
                                          led.realized_month.to_numpy(dtype="datetime64[ns]"))
                    or not np.allclose(frozen.total_net.to_numpy(), led.total_net.to_numpy(),
                                       rtol=0, atol=1e-10)):
                raise AssertionError(f"{name}: frozen H5 regression failed")
        for t, row in led.iterrows():
            if row.realized_month not in market.index:
                raise AssertionError(f"{name}: missing market month")
            month_rows.append({"formation_date": t, "realized_month": row.realized_month,
                               "variant": name, "net": row.total_net, "rf": row.rf,
                               "mkt": market.loc[row.realized_month], "ls_net": row.ls_net,
                               "turnover": det.loc[t, "turnover"],
                               "trade_cost": det.loc[t, "cost"],
                               "borrow_fee": row.borrow_fee,
                               "long_notional": row.long_notional,
                               "short_notional": row.short_notional,
                               "cash_interest": row.cash_interest,
                               "financing_cost": row.financing_cost,
                               "fallback_uniform": bool(mix.loc[t, "fallback_uniform"])})
        recon.append({"variant": name, **check,
                      "fallback_months": int(mix.fallback_uniform.sum())})
        print(f"  {name}: {len(led)} months", flush=True)
        del use, candidate, exp, mix, led, det
        gc.collect()
    del books, ibes_books, mcap, univ
    gc.collect()
    mon = pd.DataFrame(month_rows)
    if (mon.duplicated(["formation_date", "variant"]).any()
            or mon.groupby("variant").size().to_dict() != dict.fromkeys(VARIANTS, 130)):
        raise AssertionError("incomplete or duplicate months")
    mon["n_long"] = 0
    mon["n_short"] = 0
    for variant, signal in (("replace_small_ibes3", "ibes3"),
                            ("replace_small_ibes6", "ibes6")):
        frozen_counts = counts.loc[counts.signal.eq(signal)].set_index("formation_date")
        rows = mon.variant.eq(variant)
        for side in ("n_long", "n_short"):
            values = mon.loc[rows, "formation_date"].map(frozen_counts[side])
            if values.isna().any():
                raise AssertionError(f"{variant}: missing formation counts")
            mon.loc[rows, side] = values.to_numpy(dtype=int)
    stats = annual_stats(mon, "base5", capital=True)
    indexed = {name: g.set_index("formation_date").sort_index().rename(columns={"net": "total_net"})
               for name, g in mon.groupby("variant")}
    comparisons = (("remove_small_cash", "base5"),
                   ("replace_small_ibes3", "base5"),
                   ("replace_small_ibes6", "base5"),
                   ("replace_small_ibes3", "remove_small_cash"),
                   ("replace_small_ibes6", "remove_small_cash"),
                   ("replace_small_ibes6", "replace_small_ibes3"))
    boot = pd.DataFrame([{"variant": a, "comparator": b,
                          **paired_capital_bootstrap(indexed[a], indexed[b])}
                         for a, b in comparisons])
    yearly = []
    base = indexed["base5"]
    for name, g in indexed.items():
        for year, y in g.groupby(g.realized_month.dt.year):
            idx = y.index
            yearly.append({"variant": name, "realized_year": int(year),
                           "months": len(idx), "active_sum_vs_base5": float((y.total_net-base.loc[idx, "total_net"]).sum()),
                           "active_sum_vs_remove": float((y.total_net-indexed["remove_small_cash"].loc[idx, "total_net"]).sum())})
    stress = mon.copy()
    stress["net20_diag"] = stress.net - .002 * stress.turnover
    stress["stress_extra_cost"] = .002 * stress.turnover
    OUT.mkdir(parents=True, exist_ok=True)
    print("[4/4] save monthly aggregates", flush=True)
    mon.to_csv(OUT / "h8_replacement_monthly.csv", index=False)
    stats.to_csv(OUT / "h8_replacement_summary.csv", index=False)
    boot.to_csv(OUT / "h8_replacement_bootstrap.csv", index=False)
    pd.DataFrame(recon).to_csv(OUT / "h8_replacement_reconciliation.csv", index=False)
    pd.DataFrame(yearly).to_csv(OUT / "h8_replacement_yearly.csv", index=False)
    stress.to_csv(OUT / "h8_replacement_cost20_diag.csv", index=False)
    counts.to_csv(OUT / "h8_replacement_counts.csv", index=False)
    print(stats.loc[stats.period.eq("all"),
                    ["variant", "net_cagr", "sharpe_rf", "active_ann", "mdd"]].to_string(index=False), flush=True)
    print(boot.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
