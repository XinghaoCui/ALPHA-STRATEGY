# -*- coding: utf-8 -*-
"""I-H10 基础换手率水平因子（负责人指定：Σ成交量/流通股数，低换手率高打分）。

与既有 abnormal_to / to_zscore / ind_turn_shock / to_split_rev / amihud 不同，
本实验测试尚未干净测试的横截面换手率水平。20日累计为主，60日与均值为敏感性；
行业×市值组内z，长仓非负tilt，next-close精确账本，10/20/30bp。
输出净CAGR/IR/夏普/TE/β/换手/容量代理/配对CI/子期/与既有因子相关。
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
import sys
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results" / "market_outperformance_20261127"))
sys.path.insert(0, str(ROOT / "results" / "fiveleg_improvement_20261201"))

from factors import prepare
from data_loader import load_crsp
from factor_fundamentals_ext import load_industry_map
from characteristics import fundamental_chars_ext
from benchmark import long_only_ledger, ff_monthly, cagr, sharpe_excess, mdd, COST, WIN_A, WIN_B
from index_enhance import within_group_z, tilt_weights
import c1_capital_efficient as c1

WINDOWS = (20, 60)
LAMBDAS = (0.5, 1.0)
COSTS = (0.0010, 0.0020, 0.0030)
CAPITAL_GRID = (1_000_000.0, 10_000_000.0, 100_000_000.0)


def turnover_panels(d, px_turnover: pd.DataFrame):
    """逐形成日累计/均值换手（严格≤t）；不足有效日→NaN。"""
    to = px_turnover.reindex(index=d.close.index, columns=d.close.columns)
    recs20, recs60, mean20 = [], [], []
    for j, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        cidx = np.where(d.univ.iloc[j].values)[0]
        row20 = pd.Series(np.nan, index=d.close.columns)
        row60 = pd.Series(np.nan, index=d.close.columns)
        rowm = pd.Series(np.nan, index=d.close.columns)
        if i >= 19 and len(cidx):
            w = to.iloc[i - 19:i + 1, cidx]
            cnt = w.notna().sum(axis=0)
            sm = w.sum(axis=0, min_count=15)
            row20.iloc[cidx] = sm.values
            rowm.iloc[cidx] = (sm / cnt.replace(0, np.nan)).values
        if i >= 59 and len(cidx):
            w = to.iloc[i - 59:i + 1, cidx]
            row60.iloc[cidx] = w.sum(axis=0, min_count=40).values
        recs20.append(row20); recs60.append(row60); mean20.append(rowm)
    return (pd.DataFrame(recs20, index=d.rebal),
            pd.DataFrame(recs60, index=d.rebal),
            pd.DataFrame(mean20, index=d.rebal))


def clean_turnover(to):
    """拒绝inf/负值；零成交日置缺失并返回计数。"""
    if np.isinf(to.values).any() or (to.values < 0).any():
        raise ValueError("CRSP turnover contains inf or negative values")
    n_zero = int((to.values == 0).sum())
    return to.mask(to <= 0.0), n_zero


def capacity_proxy(w, adv21, capital_grid):
    """目标权重变化/21日ADV的本金参与率代理（非实际漂移订单）。"""
    delta_w = (w - w.shift(1).fillna(0.0)).abs()
    out = {}
    for K in capital_grid:
        pn = (K * delta_w / adv21.replace(0, np.nan)).stack()
        out[f"p90_particip_K{int(K/1e6)}m"] = float(pn.quantile(0.90))
        out[f"max_particip_K{int(K/1e6)}m"] = float(pn.max())
        out[f"frac_orders_gt1pct_K{int(K/1e6)}m"] = float((pn > 0.01).mean())
    return out


def residual_score(signal, ind, mcap, univ, dollarvol, ret,
                   window=21, min_obs=15):
    """行业×规模组内对 logME / log(1+Amihud) / total-vol 残差化。

    全程位置语义，避免 permno 标签对齐；组循环外统一赋值，防后组覆盖前组。
    控制变量与信号在组内 winsorize 1/99；要求最小观测、满秩、条件数有限。
    """
    out = pd.DataFrame(np.nan, index=signal.index, columns=signal.columns)
    for j, t in enumerate(signal.index):
        i = ret.index.get_loc(t)
        s = signal.loc[t]
        mask = s.notna() & ind.loc[t].notna() & mcap.loc[t].notna() & univ.loc[t]
        if mask.sum() < 30:
            continue
        cidx = np.where(mask.values)[0]
        rv = ret.iloc[max(0, i - window + 1):i + 1, cidx].to_numpy(dtype=float)
        dv = dollarvol.iloc[max(0, i - window + 1):i + 1, cidx].to_numpy(dtype=float)
        cnt = np.isfinite(rv).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            am = np.nansum(np.abs(rv) / dv, axis=0) / np.maximum(cnt, 1)
            vol = np.nanstd(rv, axis=0, ddof=1) * np.sqrt(252.0)
        mc = mcap.loc[t].iloc[cidx].to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(cidx)), np.log(np.where(mc > 0, mc, np.nan)),
                             np.log1p(np.where(np.isfinite(am), am, np.nan)), vol])
        y = s.iloc[cidx].to_numpy(dtype=float)
        size_grp = pd.qcut(pd.Series(mc).rank(method="first"), 3, labels=False).to_numpy()
        grp = ind.loc[t].iloc[cidx].astype(int).astype(str).to_numpy() + "_" + size_grp.astype(str)
        resid_full = np.full(len(cidx), np.nan)
        for g in np.unique(grp):
            gi = np.where(grp == g)[0]
            xx, yy = X[gi].copy(), y[gi].copy()
            ok = np.isfinite(xx).all(axis=1) & np.isfinite(yy) & (cnt[gi] >= min_obs)
            if ok.sum() < 10:
                continue
            xx, yy = xx[ok], yy[ok]
            for col in range(1, xx.shape[1]):
                lo, hi = np.percentile(xx[:, col], [1, 99])
                xx[:, col] = np.clip(xx[:, col], lo, hi)
            lo, hi = np.percentile(yy, [1, 99])
            yy = np.clip(yy, lo, hi)
            if np.linalg.matrix_rank(xx) < xx.shape[1] or not np.isfinite(np.linalg.cond(xx)):
                continue
            beta = np.linalg.lstsq(xx, yy, rcond=None)[0]
            resid_full[gi[ok]] = yy - xx @ beta
        out.iloc[j, cidx] = resid_full
    return out


def shuffle_within_groups(signal, ind, mcap, univ, seed=20261202):
    """同行业×规模组内随机置换，保留组内边际分布作为安慰剂。"""
    rng = np.random.default_rng(seed)
    out = signal.copy()
    for j, t in enumerate(signal.index):
        s = signal.loc[t]
        mask = s.notna() & ind.loc[t].notna() & mcap.loc[t].notna() & univ.loc[t]
        cidx = np.where(mask.values)[0]
        if len(cidx) < 30:
            continue
        mc = mcap.loc[t].iloc[cidx]
        sg = pd.qcut(mc.rank(method="first"), 3, labels=False)
        grp = ind.loc[t].iloc[cidx].astype(int).astype(str) + "_" + sg.astype(str)
        vals = s.iloc[cidx].to_numpy(copy=True)
        for g in grp.unique():
            gi = np.where(grp.values == g)[0]
            vals[gi] = rng.permutation(vals[gi])
        out.iloc[j, cidx] = vals
    return out


def metrics(net, mkt, rf, bench_net=None):
    cols = {"s": net, "mkt": mkt, "rf": rf}
    if bench_net is not None:
        cols["bench"] = bench_net
    w = pd.concat(cols, axis=1).loc[WIN_A:WIN_B].dropna(subset=["mkt", "rf", "s"])
    s = w["s"]
    market_active = s - w["mkt"]
    out = {"n": len(s), "cagr": cagr(s), "cagr_diff_vs_ff_mkt": cagr(s) - cagr(w["mkt"]),
           "sharpe": sharpe_excess(s, w["rf"]),
           "sharpe_diff_vs_ff_mkt": sharpe_excess(s, w["rf"]) - sharpe_excess(w["mkt"], w["rf"]),
           "market_ir": float(market_active.mean() / market_active.std(ddof=1) * np.sqrt(12)) if market_active.std(ddof=1) > 0 else np.nan,
           "market_te": float(market_active.std(ddof=1) * np.sqrt(12)),
           "beta_vs_mkt": float(np.cov(s, w["mkt"], ddof=0)[0, 1] / np.var(w["mkt"], ddof=0)) if np.var(w["mkt"], ddof=0) > 0 else np.nan,
           "mdd": mdd(s)}
    if bench_net is not None:
        b = w["bench"]
        active = s - b
        out.update({"active_ir_vs_bench": float(active.mean() / active.std(ddof=1) * np.sqrt(12)) if active.std(ddof=1) > 0 else np.nan,
                    "te_vs_bench": float(active.std(ddof=1) * np.sqrt(12)),
                    "sharpe_diff_vs_bench": sharpe_excess(s, w["rf"]) - sharpe_excess(b, w["rf"]),
                    "cagr_diff_vs_bench": cagr(s) - cagr(b)})
    return out


def paired_bootstrap_total(total_a, total_b, rf, reps=2000, block=12, seed=20261202):
    """同窗配对圆块自助：ΔSharpe用超额，ΔCAGR用总收益。"""
    df = pd.concat({"a": total_a, "b": total_b, "rf": rf}, axis=1).loc[WIN_A:WIN_B].dropna()
    a = df["a"].to_numpy(float); b = df["b"].to_numpy(float); r = df["rf"].to_numpy(float)
    n = len(a)
    if n < block + 2:
        return {"n": n, "d_sharpe": np.nan, "d_sharpe_lo": np.nan, "d_sharpe_hi": np.nan,
                "d_cagr": np.nan, "d_cagr_lo": np.nan, "d_cagr_hi": np.nan}
    ea, eb = a - r, b - r
    ds0 = sharpe_excess(pd.Series(a), pd.Series(r)) - sharpe_excess(pd.Series(b), pd.Series(r))
    dc0 = cagr(pd.Series(a)) - cagr(pd.Series(b))
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    ds = np.empty(reps); dc = np.empty(reps)
    for k in range(reps):
        starts = rng.integers(0, n, nb)
        idx = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        aa, bb, rr = a[idx], b[idx], r[idx]
        ds[k] = sharpe_excess(pd.Series(aa), pd.Series(rr)) - sharpe_excess(pd.Series(bb), pd.Series(rr))
        dc[k] = cagr(pd.Series(aa)) - cagr(pd.Series(bb))
    return {"n": n, "d_sharpe": float(ds0), "d_sharpe_lo": float(np.nanpercentile(ds, 2.5)),
            "d_sharpe_hi": float(np.nanpercentile(ds, 97.5)), "d_cagr": float(dc0),
            "d_cagr_lo": float(np.nanpercentile(dc, 2.5)), "d_cagr_hi": float(np.nanpercentile(dc, 97.5))}


def toy_turnover():
    days = pd.bdate_range("2020-01-01", periods=30)
    rebal = pd.DatetimeIndex(days.to_series().groupby([days.year, days.month]).max().values)
    to = pd.DataFrame(0.0, index=days, columns=["a", "b"])
    to["a"] = 0.01; to["b"] = 0.05
    d = SimpleNamespace(close=pd.DataFrame(1.0, index=days, columns=to.columns),
                        rebal=rebal, univ=pd.DataFrame(True, index=rebal, columns=to.columns))
    a, b, m = turnover_panels(d, to)
    assert a.iloc[-1]["a"] < a.iloc[-1]["b"]
    score = -np.log1p(a)
    assert score.iloc[-1]["a"] > score.iloc[-1]["b"]
    to2 = to.copy(); to2.iloc[-5:] = 100.0
    a2, _, _ = turnover_panels(d, to2)
    pd.testing.assert_frame_equal(a.iloc[:-1], a2.iloc[:-1])
    print("[dry] turnover sum/mean + low-turnover-high-score + future invariance PASS")


def run_dry():
    from types import SimpleNamespace
    toy_turnover()
    return 0


def run_full(outdir: Path, force: bool):
    outdir.mkdir(parents=True, exist_ok=True)
    names = ["turnover_stats.csv", "turnover_monthly.csv", "turnover_bootstrap.csv",
             "turnover_subperiod.csv", "turnover_correlations.csv",
             "turnover_coverage.csv", "turnover_rolling.csv", "turnover_config.json"]
    if not force and any((outdir / n).exists() for n in names):
        raise FileExistsError("outputs exist; use --force")
    print("[1/6] broad panel + turnover daily ...", flush=True)
    d = prepare(None, None, top_univ=100000, min_price=5.0)
    rebal, univ = d.rebal, d.univ
    ind = load_industry_map(d.close.columns, rebal)
    mc = d.mcap.loc[rebal].where(univ)
    b = mc.div(mc.sum(axis=1), axis=0)
    px = load_crsp(columns=["permno", "date", "turnover"], float32=True,
                   start=d.close.index.min(), end=d.close.index.max())
    to = px.pivot(index="date", columns="permno", values="turnover").sort_index()
    del px; gc.collect()
    to, n_zero_turnover = clean_turnover(to)
    to20, to60, mean20 = turnover_panels(d, to)
    del to; gc.collect()

    print("[2/6] signals: raw20/raw60/mean20/resid20 ...", flush=True)
    s20 = -np.log1p(to20.where(to20 >= 0))
    s60 = -np.log1p(to60.where(to60 >= 0))
    smean = -np.log1p(mean20.where(mean20 >= 0))
    z20 = within_group_z(s20, ind, d.mcap, univ)
    z60 = within_group_z(s60, ind, d.mcap, univ)
    zmean = within_group_z(smean, ind, d.mcap, univ)
    resid = residual_score(s20, ind, d.mcap, univ, d.dollarvol, d.ret)
    zresid = within_group_z(resid, ind, d.mcap, univ)
    srand = shuffle_within_groups(s20, ind, d.mcap, univ, seed=20261202)
    zrand = within_group_z(srand, ind, d.mcap, univ)

    print("[3/6] CFO anchor composite ...", flush=True)
    fext = fundamental_chars_ext(d)
    cfo = fext["cfo_at"].where(univ)
    del fext; gc.collect()
    zcfo = within_group_z(cfo, ind, d.mcap, univ)
    zcombo = (zcfo.fillna(0.0) + 0.25 * z20.fillna(0.0)).where(zcfo.notna())

    signals = {"to20": z20, "to60": z60, "to20_mean": zmean,
               "to20_resid": zresid, "cfo_to20": zcombo, "to20_random": zrand}
    eligible_n = univ.sum(axis=1).replace(0, np.nan)
    coverage = {nm: float((z.notna().sum(axis=1) / eligible_n).mean()) for nm, z in signals.items()}
    resid_month_cov = zresid.notna().sum(axis=1) / eligible_n
    if not np.isfinite(resid_month_cov).any() or float(resid_month_cov.mean()) < 0.50:
        raise RuntimeError(f"residual turnover coverage too low: {resid_month_cov.mean()}")
    mkt, rf = ff_monthly()
    rows = []; monthly = {}
    print("[4/6] exact next-close ledger, cost grid ...", flush=True)
    dv = d.dollarvol.loc[rebal].reindex(columns=b.columns)
    adv21 = d.dollarvol.rolling(21, min_periods=15).mean().loc[rebal].reindex(columns=b.columns)
    bench_net_by_cost = {}
    for cost in COSTS:
        bb = long_only_ledger(b, d.ret, rebal, cost=cost, execution_lag=1)
        bn = bb["net"].copy(); bn.index = bn.index.to_period("M") + 1
        bn.index = bn.index.to_timestamp(how="end")
        bench_net_by_cost[cost] = bn
    for nm, z in signals.items():
        for lam in LAMBDAS:
            w = tilt_weights(b, z, lam)
            port_dv = (w * dv).sum(axis=1, min_count=1)
            cap_stats = capacity_proxy(w, adv21, CAPITAL_GRID)
            for cost in COSTS:
                book = long_only_ledger(w, d.ret, rebal, cost=cost, execution_lag=1)
                net = book["net"].copy(); net.index = net.index.to_period("M") + 1
                net.index = net.index.to_timestamp(how="end")
                met = metrics(net, mkt, rf, bench_net_by_cost[cost])
                real_period = book.index.to_period("M") + 1
                mask = (real_period >= pd.Period("2015-02", "M")) & (real_period <= pd.Period("2025-12", "M"))
                bw = book.loc[mask]
                active_main = net.loc[WIN_A:WIN_B] - bench_net_by_cost[cost].reindex(net.loc[WIN_A:WIN_B].index)
                cvar95 = float(active_main[active_main <= active_main.quantile(0.05)].mean())
                rows.append({"factor": nm, "lambda": lam, "cost_bp": cost * 10000,
                             "window": "2015-02..2025-12", **met,
                             "mean_turnover": float(bw["turnover"].mean()),
                             "median_port_dv": float(port_dv.reindex(bw.index).median()),
                             **cap_stats, "cvar95_active_vs_bench": cvar95,
                             "n_stock_month_bridges": int(bw["n_bridge"].sum())})
                if cost == COST:
                    monthly[f"{nm}_lam{lam}"] = net
            print(f"      {nm} λ={lam}: done", flush=True)

    print("[5/6] paired CI + subperiod + correlations ...", flush=True)
    mon = pd.DataFrame(monthly)
    boot = []
    for c in mon.columns:
        r = paired_bootstrap_total(mon[c], bench_net_by_cost[COST], rf)
        boot.append({"series": c, **r})
    sub = []
    for lab, a, bb in [("early_2000_2014", "2000-01-01", "2014-12-31"),
                       ("dev_2015_2025", WIN_A, WIN_B), ("full_2000_2025", "2000-01-01", "2025-12-31")]:
        for c in mon.columns:
            w = pd.concat([mon[c].rename("s"), mkt, rf], axis=1).loc[a:bb].dropna(subset=["mkt", "rf", "s"])
            if len(w) < 24:
                continue
            sub.append({"series": c, "window": lab, "n": len(w),
                        "cagr_diff": cagr(w["s"]) - cagr(w["mkt"]),
                        "sharpe_diff": sharpe_excess(w["s"], w["rf"]) - sharpe_excess(w["mkt"], w["rf"])})
    rolling = []
    bench_ex = bench_net_by_cost[COST] - rf
    for c in mon.columns:
        for i in range(36, len(mon) + 1):
            win = mon.index[i - 36:i]
            rolling.append({"series": c, "end": win[-1],
                            "d_sharpe_vs_bench": sharpe_excess(mon.loc[win, c], rf.reindex(win))
                            - sharpe_excess(bench_net_by_cost[COST].reindex(win), rf.reindex(win))})
    # 与既有因子收益相关（诊断，非独立证据）
    fs = HERE.parent / "market_outperformance_20261127" / "factor_screen_monthly.csv"
    corr_rows = []
    if fs.exists():
        fsm = pd.read_csv(fs, index_col=0, parse_dates=True)
        for c in mon.columns:
            for ref in ("ext_cfo_at", "price_mom", "a3_low_vol"):
                if ref in fsm:
                    corr_rows.append({"series": c, "reference": ref,
                                      "corr": float(mon[c].corr(fsm[ref]))})
    def _atomic_csv(name, df):
        tmp = outdir / (name + ".tmp")
        df.to_csv(tmp, index=False)
        os.replace(tmp, outdir / name)
    _atomic_csv("turnover_stats.csv", pd.DataFrame(rows))
    _atomic_csv("turnover_monthly.csv", mon)
    _atomic_csv("turnover_bootstrap.csv", pd.DataFrame(boot))
    _atomic_csv("turnover_subperiod.csv", pd.DataFrame(sub))
    _atomic_csv("turnover_coverage.csv", pd.DataFrame([{"factor": k, "mean_coverage": v}
                                                        for k, v in coverage.items()]))
    _atomic_csv("turnover_rolling.csv", pd.DataFrame(rolling))
    if corr_rows:
        _atomic_csv("turnover_correlations.csv", pd.DataFrame(corr_rows))
    config = {"version": "i-h10-v1", "windows": WINDOWS, "lambdas": LAMBDAS,
              "costs_bp": [c * 10000 for c in COSTS], "direction": "low turnover high score",
              "turnover_definition": "stored CRSP turnover = vol/(kappa*shrout*1000); use stored field (kappa varies for 2000-2003 NASDAQ)",
              "window_note": "20d cumulative primary; 60d cumulative and 20d valid-day mean are sensitivities; sum/mean ranks can differ under missing days",
              "min_count": {"20d": 15, "60d": 40},
              "zero_turnover_policy": "zero-volume days set missing; not valid low turnover",
              "n_zero_turnover_days": n_zero_turnover,
              "residual_controls": "logME, log1p(Amihud21), total-vol21; industry x size-tercile groups; 1/99 winsorize; min_obs=15; rank/condition guards",
              "cfo_missing_policy": "CFO required; missing turnover gets CFO-only (no turnover tilt)",
              "coverage": coverage,
              "execution": "next-close exact continuous ledger", "cost_bp": COST * 10000,
              "benchmark": "same-cost next-close CRSP market-cap replica; FF market reported separately",
              "bootstrap": {"reps": 2000, "block": 12, "seed": 20261202,
                            "window": "2015-02..2025-12", "sharpe": "excess returns",
                            "cagr": "total returns"},
              "capacity_proxy": "target-weight change / 21d ADV at explicit capital K; not actual drifted orders or certified capacity",
              "capital_grid": CAPITAL_GRID,
              "n_trials": len(signals) * len(LAMBDAS) * len(COSTS),
              "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "caveats": ["broad CRSP market proxy not S&P500", "capacity proxy not real capacity",
                          "2015-2025 development history", "RESTATED CFO composite"]}
    tmp = outdir / "turnover_config.json.tmp"
    tmp.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, outdir / "turnover_config.json")
    print(pd.DataFrame(rows).round(5).to_string(index=False), flush=True)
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
