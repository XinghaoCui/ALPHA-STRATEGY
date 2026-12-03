# -*- coding: utf-8 -*-
"""F-H08：CFO＋低换手多空腿替换 neissQ（预注册 sharpe_offensive §8）。

复用 I-H10 已验证的 CFO+0.25低换手复合，做成 top3000 行业×规模中性十分位多空；
季度调仓主规格、月频敏感性；next-close；一对一替换 neissQ，其他四腿不变。
P03 uniform/measured mix 并列，配对CI/子期/随机安慰剂由分析脚本补。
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
sys.path.insert(0, str(ROOT / "results" / "market_outperformance_20261127"))

import b4_quality_core as b4
import p03_capital_ledger as p03
import c1_capital_efficient as c1
import i_turnover_factor as ito
from holdings_ledger import combined_net
from p01_baseline import load_rf_daily, rf_monthly
from data_loader import load_crsp
from index_enhance import within_group_z

LEGS = b4.LEGS
COST = b4.COST
LEG_START = b4.LEG_START
TO_WINDOW = 20
TO_MIN = 15


def composite_score(z_cfo, z_to):
    """CFO锚定：CFO必须有效；换手缺失时CFO-only。"""
    return (z_cfo.fillna(0.0) + 0.25 * z_to.fillna(0.0)).where(z_cfo.notna())


def build_signals(d):
    """CFO+0.25低换手组内z；CFO必须有效，换手缺失CFO-only。"""
    rebal, univ = d.rebal, d.univ
    ind = ito.load_industry_map(d.close.columns, rebal)
    px = load_crsp(columns=["permno", "date", "turnover"], float32=True,
                   start=d.close.index.min(), end=d.close.index.max())
    to = px.pivot(index="date", columns="permno", values="turnover").sort_index()
    del px; gc.collect()
    to, n_zero = ito.clean_turnover(to)
    to20, _, _ = ito.turnover_panels(d, to)
    del to; gc.collect()
    from characteristics import fundamental_chars_ext
    fext = fundamental_chars_ext(d)
    cfo = fext["cfo_at"].where(univ)
    del fext; gc.collect()
    s_to = -np.log1p(to20.where(to20 >= 0))
    z_to = within_group_z(s_to, ind, d.mcap, univ)
    z_cfo = within_group_z(cfo, ind, d.mcap, univ)
    comp = composite_score(z_cfo, z_to)
    return comp, ind, n_zero


def build_legs(d, comp, ind):
    """季度/月频/随机安慰剂三本 book；十分位LS、next-close。"""
    import exp_combo_methods as ecm
    me = d.rebal
    quarterly = me[me.month % 3 == 0]
    targets_m = ecm._targets(d, comp, me, "equal")
    targets_q = {t: targets_m[t] for t in quarterly if t in targets_m}
    book_m = ecm._target_sleeve(d, targets_m, me, d.close, "next_close")
    book_q = ecm._target_sleeve(d, targets_q, quarterly, d.close, "next_close")
    rng = np.random.default_rng(20261203)
    comp_rand = comp.copy()
    for j, t in enumerate(comp.index):
        s = comp.loc[t]
        mask = s.notna() & ind.loc[t].notna() & d.mcap.loc[t].notna() & d.univ.loc[t]
        cidx = np.where(mask.values)[0]
        if len(cidx) < 30:
            continue
        mc = d.mcap.loc[t].iloc[cidx]
        sg = pd.qcut(mc.rank(method="first"), 3, labels=False)
        grp = ind.loc[t].iloc[cidx].astype(int).astype(str) + "_" + sg.astype(str)
        vals = s.iloc[cidx].to_numpy(copy=True)
        for g in grp.unique():
            gi = np.where(grp.values == g)[0]
            vals[gi] = rng.permutation(vals[gi])
        comp_rand.iloc[j, cidx] = vals
    targets_r = ecm._targets(d, comp_rand, quarterly, "equal")
    book_r = ecm._target_sleeve(d, targets_r, quarterly, d.close, "next_close")
    return {"replace_q": book_q, "replace_m": book_m, "random_q": book_r}


def assert_dollar_neutral(book, rebal_dates=None):
    """只在调仓日校验净额=0、多空两侧相等；carry月允许漂移不平衡。"""
    check_dates = set(book) if rebal_dates is None else set(pd.DatetimeIndex(rebal_dates))
    worst = 0.0
    for j, (t, m) in enumerate(book.items()):
        if m.execution_clock != "next_close":
            raise RuntimeError(f"wrong execution clock at {t}: {m.execution_clock}")
        if t not in check_dates:
            continue
        long_sum = float(m.target[m.target > 0].sum())
        short_sum = float(m.target[m.target < 0].sum())
        worst = max(worst, abs(float(m.target.sum())), abs(long_sum + short_sum))
        if j == 0:
            worst = max(worst, abs(long_sum - 1.0), abs(short_sum + 1.0))
    if worst > 1e-8:
        raise RuntimeError(f"new leg not dollar-neutral / equal sides at rebalance: {worst}")
    return worst


def run_dry():
    from types import SimpleNamespace
    from unittest.mock import patch
    from factors import FactorData
    days = pd.bdate_range("2020-01-01", periods=150)
    rebal = pd.DatetimeIndex(days.to_series().groupby([days.year, days.month]).max().values)
    cols = [f"1{i:04d}" for i in range(60)]
    rng = np.random.default_rng(11)
    close = pd.DataFrame(100.0 * np.cumprod(1 + rng.normal(0, 0.01, (len(days), 60)), axis=0),
                         index=days, columns=cols)
    ret = close.pct_change().fillna(0.0)
    mc = pd.DataFrame(1e8, index=days, columns=cols)
    dv = pd.DataFrame(1e7, index=days, columns=cols)
    ff = pd.DataFrame({"mktrf": 0.0, "rf": 0.0}, index=days)
    univ = pd.DataFrame(True, index=rebal, columns=cols)
    d = FactorData(close, ret, mc, dv, ff, rebal, univ)
    to_long = pd.DataFrame({"permno": np.repeat(cols, len(days)),
                            "date": np.tile(days.values, len(cols)),
                            "turnover": rng.uniform(0.001, 0.05, len(days) * len(cols))})
    cfo = pd.DataFrame(rng.normal(0.05, 0.02, (len(rebal), 60)), index=rebal, columns=cols)
    cfo.iloc[:, :5] = np.nan
    ind = pd.DataFrame(np.repeat([0, 1, 2], 20)[None, :].repeat(len(rebal), axis=0),
                       index=rebal, columns=cols)
    with patch(__name__ + ".load_crsp", return_value=to_long), \
         patch("characteristics.fundamental_chars_ext", return_value={"cfo_at": cfo}), \
         patch.object(ito, "load_industry_map", return_value=ind):
        comp, ind2, nzero = build_signals(d)
        books = build_legs(d, comp, ind2)
    assert comp.iloc[:, :5].isna().all().all()
    qdates = rebal[rebal.month % 3 == 0]
    rebal_dates = {"replace_q": qdates, "replace_m": rebal, "random_q": qdates}
    for nm, book in books.items():
        assert_dollar_neutral(book, rebal_dates[nm])
    print(f"[dry] F-H08 signals/books PASS: zero={nzero}, "
          f"books={list(books)}, neutral={ {k: assert_dollar_neutral(v, rebal_dates[k]) for k, v in books.items()} }")
    return 0


def run_full(outdir: Path, force: bool):
    outdir.mkdir(parents=True, exist_ok=True)
    names = ["h08_variants.csv", "h08_fiveleg.csv", "h08_leg_monthly.csv", "h08_config.json"]
    if not force and any((outdir / n).exists() for n in names):
        raise FileExistsError("outputs exist; use --force")
    import exp_combo_methods as ecm
    from factors import FactorData, prepare

    print("[1/7] build_legs(books=True) 生产五腿 ...", flush=True)
    legs_all, cand, holdings = ecm.build_legs(books=True)
    base_books = {nm: holdings[nm] for nm in LEGS}
    del legs_all, cand, holdings
    gc.collect()

    print("[2/7] top3000 + CFO/turnover 复合 ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    active = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active], d.dollarvol[active],
                   d.ff, d.rebal, d.univ[active])
    comp, ind, n_zero = build_signals(d)
    new_books = build_legs(d, comp, ind)
    qdates = d.rebal[d.rebal.month % 3 == 0]
    rebal_dates = {"replace_q": qdates, "replace_m": d.rebal, "random_q": qdates}
    neutral = {nm: assert_dollar_neutral(b, rebal_dates[nm]) for nm, b in new_books.items()}
    mcap, univ = d.mcap, d.univ
    del d, comp, ind
    gc.collect()

    print("[3/7] 变体：base/no_neiss/replace_q/replace_m/random_q ...", flush=True)
    variants = {"base": base_books,
                "no_neiss": {nm: b for nm, b in base_books.items() if nm != "neissQ"}}
    for nm, nb in new_books.items():
        variants[nm] = {**{k: v for k, v in base_books.items() if k != "neissQ"},
                        "neissQ": nb}

    rf_m = rf_monthly(load_rf_daily())
    cap_cfgs = {}
    for tag, fname in (("regT", "p03_config_regt.json"), ("PB", "p03_config_pb.json")):
        cfg = p03.CapitalConfig()
        p = ROOT / "results" / "fiveleg_improvement_20261201" / fname
        for k, val in json.loads(p.read_text(encoding="utf-8")).items():
            if not hasattr(cfg, k):
                raise ValueError(f"unknown capital config key {k}")
            setattr(cfg, k, val)
        cfg.validate(); cap_cfgs[tag] = cfg

    print("[4/7] 共同窗 rolling iv + P03 uniform/measured ...", flush=True)
    leg_frames = {}
    for nm, hold in variants.items():
        leg_names = [x for x in LEGS if x in hold]
        leg_frames[nm] = b4.leg_natural_frame(hold, leg_names).loc[LEG_START:]
    common = leg_frames["base"].dropna().index
    for nm in variants:
        common = common.intersection(leg_frames[nm].dropna().index)
    for nm in variants:
        leg_frames[nm] = leg_frames[nm].reindex(common)
        if leg_frames[nm].isna().any().any():
            raise RuntimeError(f"common window NaN: {nm}")

    rows = []; monthly_rows = []; recon_all = {}; leg_rows = []
    for nm, hold in variants.items():
        leg_names = [x for x in LEGS if x in hold]
        W = ecm.rolling_alloc(leg_frames[nm], "iv", warmup=b4.WARMUP,
                              reest=b4.REEST, vol_win=b4.VOL_WIN)
        port = combined_net(hold, W, cost=COST).dropna()
        met_p, _ = b4.series_metrics(port, rf_m)
        rows.append({"variant": nm, "level": "fiveleg_iv_roll",
                     "caliber": "pure_pnl_DIAGNOSTIC", **met_p})
        exp0 = p03.exposure_from_books(hold, W, cost=COST)
        mix = c1.measured_short_mix(hold, W, mcap, univ, dates=exp0.index)
        expm = c1.attach_measured_mix(exp0, mix)
        for mm, exp in (("uniform", exp0), ("measured", expm)):
            for tag, cfg in cap_cfgs.items():
                led, recon = p03.build_ledger(exp, rf_m, cfg)
                met, sub = b4.capital_metrics(led)
                recon_all[f"{nm}_{mm}_{tag}"] = recon
                rows.append({"variant": nm, "level": f"fiveleg_cap_{tag}_{mm}",
                             "caliber": "total_capital", **met,
                             "n_margin_violations": int(led["margin_violation"].sum())})
                if tag == "PB" and mm == "measured":
                    for _, r in sub.iterrows():
                        monthly_rows.append({"variant": nm, "formation_date": r.name,
                                             "realized_month": r["realized_month"],
                                             "total_net": r["total_net"], "rf": r["rf"],
                                             "excess": r["excess_total"],
                                             "caliber": "total_capital"})
        print(f"      {nm}: done", flush=True)

    # 新腿 standalone 自然月 + 借券诊断
    for nm, nb in new_books.items():
        nat = b4.leg_natural(nb)["net"]
        for t, v in nat.items():
            leg_rows.append({"leg": nm, "formation_date": t, "net": v})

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

    print("[5/7] 原子落盘 ...", flush=True)
    def _atomic(name, obj):
        tmp = outdir / (name + ".tmp")
        obj.to_csv(tmp, index=False)
        os.replace(tmp, outdir / name)
    _atomic("h08_variants.csv", pd.DataFrame(rows))
    _atomic("h08_fiveleg.csv", pd.DataFrame(monthly_rows))
    _atomic("h08_leg_monthly.csv", pd.DataFrame(leg_rows))
    config = {"version": "f-h08-v1", "cost": COST, "turnover_window": TO_WINDOW,
              "turnover_min_count": TO_MIN, "composite": "zcfo + 0.25*zto; CFO required",
              "rebalance": "quarterly primary; monthly sensitivity; next_close",
              "dollar_neutral_maxdiff": neutral, "n_zero_turnover_days": n_zero,
              "common_window": [str(common[0]), str(common[-1]), int(len(common))],
              "capital_configs": {k: asdict(v) for k, v in cap_cfgs.items()},
              "reconciliation": recon_all,
              "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "caveats": ["RESTATED CFO", "2015-2025 development history",
                          "borrow rates ESTIMATE even with measured size mix",
                          "new leg replacement is a new strategy, not proven independent alpha"]}
    tmp = outdir / "h08_config.json.tmp"
    tmp.write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, outdir / "h08_config.json")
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
