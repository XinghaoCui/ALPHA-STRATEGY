# -*- coding: utf-8 -*-
"""F-H03：small 保留长侧、因果压缩贵空侧（预注册 sharpe_offensive §2）。

从生产 small book 的 target 拆多/空两侧，沿用 next-open 成交；gamma=1 必须逐位
复现生产 small book。gamma_t 只用 t 前已完整实现的 short net（形成月t-2及以前），
近期12月净贡献相对 expanding baseline 下降时连续压缩空头，下限0.5、上限1。
被压缩空头转现金/长偏，不提高长侧杠杆；正式五腿/P03 报告 beta 与资本化指标。
生产 small 多/空每侧 $1 名义，故合并为 B_L + gamma*B_S，借券扣除用 1.0×年费率/12。
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
import sys
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results" / "fiveleg_improvement_20261201"))

import b4_quality_core as b4
import p03_capital_ledger as p03
from holdings_ledger import Month, combined_net
from p01_baseline import load_rf_daily, rf_monthly
from data_loader import load_ff

LEGS = b4.LEGS
COST = b4.COST
LEG_START = b4.LEG_START
LAM = 0.5
GAMMA_LO, GAMMA_HI = 0.5, 1.0
SHORT_WINDOW = 12
MIN_OBS = 12


def market_monthly() -> pd.Series:
    ff = load_ff()
    ff["date"] = pd.to_datetime(ff["date"])
    ff = ff.set_index("date").sort_index()
    m = (1.0 + ff["mkt"]).groupby(ff.index.to_period("M")).prod() - 1.0
    m.index = m.index.to_timestamp(how="end")
    return m


def combine_small_books(long_book: dict, short_book: dict, gamma: pd.Series | float) -> dict:
    """合并多/空 book；gamma=1 必须复现原腿。空头缩放不提高长侧。"""
    if set(long_book) != set(short_book):
        raise RuntimeError("long/short book dates differ")
    if isinstance(gamma, pd.Series):
        if not gamma.index.is_unique or not pd.DatetimeIndex(long_book).isin(gamma.index).all():
            raise RuntimeError("gamma index must uniquely cover all book dates")
        if not np.isfinite(gamma.reindex(pd.DatetimeIndex(long_book)).values).all():
            raise RuntimeError("gamma contains non-finite values")
    elif not np.isfinite(gamma):
        raise RuntimeError("gamma must be finite")
    out = {}
    for t in long_book:
        g = float(gamma.get(t, 1.0)) if isinstance(gamma, pd.Series) else float(gamma)
        lo, sh = long_book[t], short_book[t]
        out[t] = Month(
            gross=float(lo.gross + g * sh.gross),
            target=lo.target.add(g * sh.target, fill_value=0.0),
            end_value=lo.end_value.add(g * sh.end_value, fill_value=0.0),
            internal_cost=float(lo.internal_cost + g * sh.internal_cost),
            internal_turnover=float(lo.internal_turnover + g * sh.internal_turnover),
            overnight_carry=float(lo.overnight_carry + g * sh.overnight_carry),
            execution_clock=lo.execution_clock or sh.execution_clock,
        )
    return out


def assert_book_identity(replica: dict, prod: dict, tol=1e-10,
                         check_natural: bool = False) -> float:
    if set(replica) != set(prod):
        raise RuntimeError("split book dates differ from production")
    worst = 0.0
    for t in prod:
        a, b = replica[t], prod[t]
        tidx = a.target.index.union(b.target.index)
        eidx = a.end_value.index.union(b.end_value.index)
        at = a.target.reindex(tidx, fill_value=0.0).sort_index()
        bt = b.target.reindex(tidx, fill_value=0.0).sort_index()
        ae = a.end_value.reindex(eidx, fill_value=0.0).sort_index()
        be = b.end_value.reindex(eidx, fill_value=0.0).sort_index()
        if not at.isna().equals(bt.isna()) or not ae.isna().equals(be.isna()):
            raise RuntimeError(f"NaN mask mismatch at {t}")
        if a.execution_clock != b.execution_clock:
            raise RuntimeError(f"execution clock mismatch at {t}: {a.execution_clock} vs {b.execution_clock}")
        for x, y in ((at, bt), (ae, be)):
            both = x.notna() & y.notna()
            if not np.isfinite(x[both].values).all() or not np.isfinite(y[both].values).all():
                raise RuntimeError(f"non-finite target/end_value at {t}")
        vals = [float((at - bt).abs().max()),
                float((ae - be).abs().max()),
                abs(a.gross - b.gross), abs(a.internal_cost - b.internal_cost),
                abs(a.internal_turnover - b.internal_turnover),
                abs(a.overnight_carry - b.overnight_carry)]
        if not np.isfinite(vals).all():
            raise RuntimeError(f"non-finite identity diff at {t}")
        worst = max(worst, *vals)
    if check_natural:
        na, nb = b4.leg_natural(replica), b4.leg_natural(prod)
        if not na.index.equals(nb.index):
            raise RuntimeError("natural-month index mismatch")
        for c in ("net", "cost", "turnover"):
            if not na[c].isna().equals(nb[c].isna()):
                raise RuntimeError(f"natural-month NaN mask mismatch: {c}")
            both = na[c].notna() & nb[c].notna()
            if not np.isfinite(na.loc[both, c].values).all() or not np.isfinite(nb.loc[both, c].values).all():
                raise RuntimeError(f"natural-month non-finite: {c}")
            d = float((na.loc[both, c] - nb.loc[both, c]).abs().max())
            if not np.isfinite(d) or d >= tol:
                raise RuntimeError(f"natural-month {c} identity failed max diff={d}")
            worst = max(worst, d)
    if not np.isfinite(worst) or worst >= tol:
        raise RuntimeError(f"split book identity failed max diff={worst}")
    return worst


def causal_gamma(short_net: pd.Series, lam=LAM, window=SHORT_WINDOW,
                 min_obs=MIN_OBS, lo=GAMMA_LO, hi=GAMMA_HI) -> pd.Series:
    """形成月t只用t-2及以前已实现short net；近期低于expanding baseline则缩空。"""
    avail = short_net.shift(2)
    recent = avail.rolling(window, min_periods=min_obs).mean()
    baseline = avail.expanding(min_periods=min_obs).mean()
    denom = baseline.abs().replace(0.0, np.nan)
    g = 1.0 + lam * (recent - baseline) / denom
    valid = np.isfinite(recent) & np.isfinite(baseline) & (baseline.abs() > 1e-6)
    g = g.clip(lower=lo, upper=hi).where(valid, 1.0)
    return g


def toy_books():
    dates = pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31"])
    long = {t: Month(0.02, pd.Series({"a": 0.5}), pd.Series({"a": 0.51}),
                     0.0, 0.0, 0.0, "open") for t in dates}
    short = {t: Month(-0.01, pd.Series({"b": -0.5}), pd.Series({"b": -0.495}),
                      0.0, 0.0, 0.0, "open") for t in dates}
    return long, short


def run_dry():
    long, short = toy_books()
    prod = combine_small_books(long, short, 1.0)
    ident = assert_book_identity(prod, prod)
    half = combine_small_books(long, short, 0.5)
    assert abs(half[pd.Timestamp("2015-01-31")].target["b"] + 0.25) < 1e-12
    s = pd.Series([0.01, 0.02, -0.01, 0.03, -0.02, 0.01],
                  index=pd.period_range("2015-01", periods=6, freq="M").to_timestamp(how="end"))
    g = causal_gamma(s)
    s2 = s.copy(); s2.iloc[-1] = 100.0
    g2 = causal_gamma(s2)
    pd.testing.assert_series_equal(g.iloc[:-1], g2.iloc[:-1])
    print(f"[dry] split identity={ident:.1e}; half-short target PASS; gamma causal PASS")
    print(g.to_string())
    return 0


def run_full(outdir: Path, force: bool):
    outdir.mkdir(parents=True, exist_ok=True)
    names = ["h03_variants.csv", "h03_gamma.csv", "h03_fiveleg.csv", "h03_config.json"]
    if not force and any((outdir / n).exists() for n in names):
        raise FileExistsError("outputs exist; use --force")
    import exp_combo_methods as ecm
    import c1_capital_efficient as c1
    from factors import FactorData, prepare
    from data_loader import load_crsp

    print("[1/8] build_legs(books=True) 生产五腿 + small目标 ...", flush=True)
    legs_all, cand, holdings = ecm.build_legs(books=True)
    prod_small = holdings["small"]
    other = {nm: holdings[nm] for nm in LEGS if nm != "small"}
    del legs_all, cand, holdings
    gc.collect()

    print("[2/8] prepare + adjopen（拆多/空账本重算P&L）...", flush=True)
    d = prepare(None, None, top_univ=3000)
    active = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active], d.dollarvol[active],
                   d.ff, d.rebal, d.univ[active])
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    dates = pd.DatetimeIndex(sorted(prod_small))
    long_targets = {t: prod_small[t].target.clip(lower=0.0) for t in dates}
    short_targets = {t: prod_small[t].target.clip(upper=0.0) for t in dates}
    long_book = ecm._target_sleeve(d, long_targets, dates, op, "next_open")
    short_book = ecm._target_sleeve(d, short_targets, dates, op, "next_open")
    ident = assert_book_identity(combine_small_books(long_book, short_book, 1.0), prod_small,
                                 check_natural=True)
    print(f"      split→production identity max diff={ident:.2e} PASS", flush=True)
    mcap, univ = d.mcap, d.univ
    del d, op, long_targets, short_targets
    gc.collect()

    print("[3/8] short net + 因果 gamma ...", flush=True)
    short_nat = b4.leg_natural(short_book)["net"]
    borrow_path = ROOT / "results" / "fiveleg_improvement_20261201" / "c1_leg_borrow.csv"
    borrow_annual = float(pd.read_csv(borrow_path).set_index("leg").loc["small", "borrow_fee_annual"])
    short_net = short_nat - 1.0 * borrow_annual / 12.0
    gamma = causal_gamma(short_net)
    variants = {"base": prod_small,
                "fixed05": combine_small_books(long_book, short_book, 0.5),
                "dynamic": combine_small_books(long_book, short_book, gamma)}

    rf_m = rf_monthly(load_rf_daily())
    mkt_m = market_monthly()
    cap_cfgs = b4.load_cap_configs() if hasattr(b4, "load_cap_configs") else None
    if cap_cfgs is None:
        cap_cfgs = {}
        for tag, fname in (("regT", "p03_config_regt.json"), ("PB", "p03_config_pb.json")):
            cfg = p03.CapitalConfig()
            p = ROOT / "results" / "fiveleg_improvement_20261201" / fname
            for k, val in json.loads(p.read_text(encoding="utf-8")).items():
                setattr(cfg, k, val)
            cfg.validate(); cap_cfgs[tag] = cfg

    print("[4/8] 三变体共同窗 rolling iv + P03 uniform/measured mix ...", flush=True)
    l5s = {}
    for nm, small_book in variants.items():
        hold = {**other, "small": small_book}
        l5s[nm] = b4.leg_natural_frame(hold, LEGS).loc[LEG_START:]
    common = l5s["base"].dropna().index
    for nm in variants:
        common = common.intersection(l5s[nm].dropna().index)
    for nm in variants:
        l5s[nm] = l5s[nm].reindex(common)
        if l5s[nm].isna().any().any():
            raise RuntimeError(f"common window still has NaN: {nm}")
    rows = []; monthly_rows = []; recon_all = {}
    for nm, small_book in variants.items():
        hold = {**other, "small": small_book}
        W = ecm.rolling_alloc(l5s[nm], "iv", warmup=b4.WARMUP, reest=b4.REEST, vol_win=b4.VOL_WIN)
        port = combined_net(hold, W, cost=COST).dropna()
        met_p, _ = b4.series_metrics(port, rf_m)
        rows.append({"variant": nm, "level": "fiveleg_iv_roll", "caliber": "pure_pnl_DIAGNOSTIC", **met_p})
        exp0 = p03.exposure_from_books(hold, W, cost=COST)
        mix = c1.measured_short_mix(hold, W, mcap, univ, dates=exp0.index)
        exp_measured = c1.attach_measured_mix(exp0, mix)
        gmean = float(gamma.mean()) if nm == "dynamic" else (0.5 if nm == "fixed05" else 1.0)
        gmin = float(gamma.min()) if nm == "dynamic" else (0.5 if nm == "fixed05" else 1.0)
        for mix_mode, exp_use in (("uniform", exp0), ("measured", exp_measured)):
            for tag, cfg in cap_cfgs.items():
                led, recon = p03.build_ledger(exp_use, rf_m, cfg)
                met, sub = b4.capital_metrics(led)
                sr = pd.Series(sub["total_net"].values, index=pd.DatetimeIndex(sub["realized_month"]))
                mr = mkt_m.reindex(sr.index)
                beta = float(np.cov(sr, mr, ddof=0)[0, 1] / np.var(mr, ddof=0)) if np.isfinite(mr).all() and np.var(mr, ddof=0) > 0 else np.nan
                recon_all[f"{nm}_{tag}_{mix_mode}"] = recon
                rows.append({"variant": nm, "level": f"fiveleg_cap_{tag}_{mix_mode}", "caliber": "total_capital",
                             **met, "market_beta": beta, "gamma_mean": gmean, "gamma_min": gmin,
                             "n_margin_violations": int(led["margin_violation"].sum())})
                if tag == "PB" and mix_mode == "measured":
                    for _, r in sub.iterrows():
                        monthly_rows.append({"variant": nm, "formation_date": r.name,
                                             "realized_month": r["realized_month"],
                                             "total_net": r["total_net"], "rf": r["rf"],
                                             "excess": r["excess_total"], "caliber": "total_capital"})
        sh = next(r["sharpe_rf_excess_STANDARD"] for r in rows
                  if r["variant"] == nm and r["level"] == "fiveleg_cap_PB_measured")
        print(f"      {nm}: measured PB Sharpe={sh:.4f} gamma_mean={gmean:.4f} gamma_min={gmin:.4f}", flush=True)

    by_level = {}
    for r in rows:
        by_level.setdefault(r["level"], {})[r["variant"]] = r
    for level, rr in by_level.items():
        base = rr.get("base")
        if base is None:
            continue
        key = "sharpe_rf_excess_STANDARD" if level.startswith("fiveleg_cap_") else "sharpe_pure_pnl_DIAGNOSTIC"
        for nm, r in rr.items():
            r["delta_sharpe_vs_base"] = r[key] - base[key]
            r["delta_cagr_vs_base"] = r["port_cagr"] - base["port_cagr"]
            r["delta_mdd_vs_base"] = r["mdd"] - base["mdd"]

    print("[5/8] 落盘 ...", flush=True)
    def _sha(path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    tables = {"h03_variants.csv": pd.DataFrame(rows),
              "h03_gamma.csv": pd.DataFrame({"formation_date": gamma.index, "gamma": gamma.values,
                                              "short_net": short_net.reindex(gamma.index).values}),
              "h03_fiveleg.csv": pd.DataFrame(monthly_rows)}
    for name, df in tables.items():
        tmp = outdir / (name + ".tmp")
        df.to_csv(tmp, index=False)
        os.replace(tmp, outdir / name)
    config = {"version": "f-h03-v1", "lam": LAM, "gamma_lo": GAMMA_LO, "gamma_hi": GAMMA_HI,
              "short_window": SHORT_WINDOW, "min_obs": MIN_OBS, "cost": COST,
              "small_borrow_annual_ESTIMATE": borrow_annual,
              "borrow_assumption": "FROZEN FULL-WINDOW C1 SCENARIO, NOT PIT; 1.0 short notional × annual/12",
              "split_identity_maxdiff": ident, "common_window": [str(common[0]), str(common[-1]), int(len(common))],
              "capital_configs": {k: asdict(v) for k, v in cap_cfgs.items()},
              "reconciliation": recon_all,
              "input_hashes": {"c1_leg_borrow": _sha(borrow_path),
                               "code": _sha(Path(__file__))},
              "caveats": ["pure P&L diagnostic not net alpha", "borrow rate ESTIMATE",
                          "short compression creates long bias; beta not separately hedged",
                          "2015-2025 development history"]}
    tmp = outdir / "h03_config.json.tmp"
    tmp.write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, outdir / "h03_config.json")
    print(pd.DataFrame(rows)[["variant", "level", "caliber", "sharpe_rf_excess_STANDARD",
                              "sharpe_pure_pnl_DIAGNOSTIC", "port_cagr", "mdd",
                              "delta_sharpe_vs_base"]].to_string(index=False), flush=True)
    print(f"[out] {outdir}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    if args.dry_run:
        return run_dry()
    return run_full(Path(args.outdir) if args.outdir else HERE, args.force)


if __name__ == "__main__":
    raise SystemExit(main())
