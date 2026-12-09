"""第 3 步：1973–1999（work_full 数据，无开盘价）上的同一检验，只用同学 10bp 口径。

core 用两信号版本（12-1 动量 + 52 周新高，逆波动合成），与 oos_1958 一致。
  (a) EM 单独  (b) EM 控制过去表现  (c2) 替换：EM + 52 周新高  (d2) 补充：动量 + 52 周新高 + EM
  (e2) 现状两信号 core  价格动量 12-1 单独；附：SUE 单独、SUE 控制过去表现、CAR3 单独
引擎与 oos_1958/build_series.py 相同（buyhold_core_monthly、hedge_series、ls_names2 日度 σ̂、lev=min(12%/σ̂,1.5)）。
用法：python 03_oos.py [--dry]   （--dry：盈利动量信号换成安慰剂 zm，输出只写 scratch）
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import os
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/path/to/quant_lab/class/work_full")
sys.path.insert(1, "/path/to/quant_lab/class/analysis")
import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
import statsmodels.api as sm  # noqa: E402
from factors import FactorData                       # noqa: E402
from momentum_targetvol import build_ls, realized_vol  # noqa: E402
from portfolio_multifactor import hedge_series       # noqa: E402
from sota_additions import iv3_weights               # noqa: E402
from execution_capacity import ls_names2             # noqa: E402
from rerun_fix2_shortside import buyhold_core_monthly  # noqa: E402
from ff6_alpha import forward_monthly_factors, regress, FACTORS  # noqa: E402

SCR = Path("/tmp/ljf/scratchpad")
EMC = SCR / "em_cache"
FF5 = Path("/path/to/quant_lab/class/data_views/full/Compustat/raw/ff_fivefactors.parquet")
OOS_SERIES = Path("/path/to/quant_lab/class/analysis/oos_1958/out/series_full.csv")
C10 = 0.0010
T_LO, T_HI = "1972-12-01", "1999-11-30"           # 建仓日 t 的范围 → 持有月 1973-01 .. 1999-12
SUBP = [("1973-85", "1972-12-01", "1985-11-30"), ("1986-99", "1985-12-01", "1999-11-30")]
LABEL = {"a": "(a) EM 单独", "b": "(b) EM 控制过去表现", "c": "(c) 替换：EM + 52周新高", "d": "(d) 补充：动量+52周新高+EM",
         "e": "(e) 现状两信号 core", "p": "价格动量 12-1 单独", "x_sue": "附：SUE 单独", "x_bsue": "附：SUE 控制过去表现",
         "x_car3": "附：CAR3 单独"}
ORDER = ["a", "b", "c", "d", "e", "p", "x_sue", "x_bsue", "x_car3"]
T0 = time.time()


def log(m):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:6.0f}s 峰值RSS {rss:5.1f}GB] {m}", flush=True)


def check_protocol():
    h = hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
    reg = (HERE / "PROTOCOL.sha256").read_text().split()[0]
    if h != reg:
        raise SystemExit(f"PROTOCOL.md 已被改动：{h} != {reg}")
    return h


def sharpe(y):
    y = y.dropna()
    return float(y.mean() / y.std() * np.sqrt(12)) if len(y) > 12 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    ph = check_protocol()
    out = (EMC / "dry_oos") if a.dry else HERE
    out.mkdir(parents=True, exist_ok=True)
    if not a.dry:
        flag = HERE / "FORMAL_OOS_STARTED"
        if flag.exists():
            raise SystemExit("1973–1999 正式运行已经开始过一次。")
        flag.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + " " + ph)
    fd = EMC / "full"
    P = {k: pd.read_pickle(fd / f"d_{k}.pkl") for k in ["close", "ret", "mcap", "dollarvol", "ff", "rebal", "univ", "zm", "zh52"]}
    d = FactorData(P["close"], P["ret"], P["mcap"], P["dollarvol"], P["ff"], P["rebal"], P["univ"])
    zm, zh52 = P["zm"], P["zh52"]
    sg = {k: pd.read_pickle(fd / f"sig_{k}.pkl") for k in ["zEM", "cEM", "zSUE", "zCAR3", "cSUE"]}
    if a.dry:
        sg = {k: zm.copy() for k in sg}
    zEM = sg["zEM"]
    log(f"面板 {d.close.shape}，dry={a.dry}")

    _, ls_m, _ = build_ls(d, zm); _, ls_h, _ = build_ls(d, zh52); _, ls_em, _ = build_ls(d, zEM)
    w2 = iv3_weights({"m": ls_m, "h": ls_h}, 36, 0.6)
    comp_e = zm.mul(w2["m"], axis=0) + zh52.fillna(0).mul(w2["h"], axis=0)
    w2c = iv3_weights({"em": ls_em, "h": ls_h}, 36, 0.6)
    comp_c = (zEM.fillna(0).mul(w2c["em"], axis=0) + zh52.fillna(0).mul(w2c["h"], axis=0)).where(zm.notna())
    w3d = iv3_weights({"m": ls_m, "h": ls_h, "em": ls_em}, 36, 0.6)
    comp_d = zm.mul(w3d["m"], axis=0) + zh52.fillna(0).mul(w3d["h"], axis=0) + zEM.fillna(0).mul(w3d["em"], axis=0)
    sigs = {"a": zEM, "b": sg["cEM"], "c": comp_c, "d": comp_d, "e": comp_e, "p": zm,
            "x_sue": sg["zSUE"], "x_bsue": sg["cSUE"], "x_car3": sg["zCAR3"]}

    M = {}
    for k in ORDER:
        comp = sigs[k]
        bh, to = buyhold_core_monthly(d, comp)
        mk, beta = hedge_series(bh, d, 36)
        _, _, daily = ls_names2(d, comp, with_daily=True)
        sigma = realized_vol(daily, bh.index, 126)
        lev = (0.12 / sigma).clip(upper=1.5).where(sigma.notna(), 1.0)
        net = (bh - beta * mk) * lev - 2 * C10 * to.reindex(bh.index).fillna(0) * lev
        M.update({f"{k}__gross_ls": bh, f"{k}__cto": to, f"{k}__lev": lev, f"{k}__beta": beta, f"{k}__net10": net})
        M["mkt_fwd"] = mk
        log(f"{k} 完成，净序列 {net.dropna().index.min().date() if net.notna().any() else None} 起")
        gc.collect()
    M = pd.DataFrame(M).loc[T_LO:T_HI]
    M["protocol_sha256"] = ph
    M.to_csv(out / "oos_monthly_series.csv")

    # 复现核对：(e) 与 oos_1958 的两信号版本、价格动量与 mom 版本
    ref = pd.read_csv(OOS_SERIES, index_col=0, parse_dates=True)
    chk = []
    for mine, theirs in [("e__net10", "two_net"), ("e__gross_ls", "two_gross_unhedged"), ("p__net10", "mom_net")]:
        x = M[mine]; y = ref[theirs].reindex(x.index); ok = x.notna() & y.notna()
        chk.append(dict(本文=mine, 参照=f"oos_1958 {theirs}", 共同月数=int(ok.sum()),
                        最大绝对误差=float((x - y)[ok].abs().max()), 起=str(x[ok].index.min().date())))
    if a.dry:
        x, y = M["c__net10"], M["e__net10"]; ok = x.notna() | y.notna()
        chk.append(dict(本文="安慰剂 (c) net10", 参照="(e) net10", 共同月数=int(ok.sum()), 最大绝对误差=float((x - y)[ok].abs().max())))

    ffd = pd.read_parquet(FF5, columns=["date"])["date"]
    rb = pd.DatetimeIndex(ffd.groupby(ffd.dt.to_period("M")).max().values)
    F = forward_monthly_factors(FF5, rb)
    common = M[[f"{k}__net10" for k in "abcde"]].dropna().index
    rows = []
    for k in ORDER:
        s = M[f"{k}__net10"]
        for w, y in [("各自全窗口", s), ("共同窗口", s.reindex(common))] + [(lab, s.reindex(common).loc[a0:b0]) for lab, a0, b0 in SUBP]:
            y = y.dropna()
            if len(y) < 24:
                rows.append(dict(版本=LABEL[k], 窗口=w, N月=len(y))); continue
            f = regress(y, F[FACTORS], 4)
            c_ = (1 + y).cumprod()
            rows.append(dict(版本=LABEL[k], 代号=k, 窗口=w, 起=f"{y.index.min():%Y-%m}", N月=len(y), 年化pct=y.mean() * 1200,
                             波动pct=y.std() * np.sqrt(12) * 100, 夏普=sharpe(y), 最大回撤pct=float((c_ / c_.cummax() - 1).min() * 100),
                             FF6_alpha年化pct=f["alpha年化%"], t=f["t(alpha)"], 名单换手月均=float(M[f"{k}__cto"].reindex(y.index).mean()),
                             与价格动量相关=float(y.corr(M["p__net10"].reindex(y.index))),
                             与core相关=float(y.corr(M["e__net10"].reindex(y.index)))))
    T1 = pd.DataFrame(rows); T1["protocol_sha256"] = ph
    T1.to_csv(out / "oos_results_table.csv", index=False)

    prim = []
    for k in ["c", "d"]:
        dd = (M[f"{k}__net10"] - M["e__net10"]).reindex(common)
        for w, y in [("共同窗口", dd)] + [(lab, dd.loc[a0:b0]) for lab, a0, b0 in SUBP]:
            y = y.dropna(); f = regress(y, F[FACTORS], 4)
            mt = sm.OLS(y, np.ones(len(y))).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
            prim.append(dict(比较=f"{LABEL[k]} − (e)", 窗口=w, N月=len(y), 差值年化均值pct=y.mean() * 1200,
                             均值t=float(mt.tvalues.iloc[0]), FF6_alpha年化pct=f["alpha年化%"], t_alpha=f["t(alpha)"]))
    T2 = pd.DataFrame(prim); T2["protocol_sha256"] = ph
    T2.to_csv(out / "oos_primary_metric.csv", index=False)

    # 崩溃月份：1973-01..1999-12 内 UMD 最差的 10 个持有月（由外部因子决定，不看本文序列）
    umd = F["umd"].loc[T_LO:T_HI]
    worst = umd.nsmallest(10).index.sort_values()
    cr = []
    for t in worst:
        r = {"持有月": str(t.to_period("M") + 1), "建仓日t": t.date(), "UMD%": umd[t] * 100, "市场超额%": F["mktrf"][t] * 100}
        for k in ORDER:
            r[f"{k}|毛多空"] = M[f"{k}__gross_ls"].get(t, np.nan) * 100
            r[f"{k}|净10bp"] = M[f"{k}__net10"].get(t, np.nan) * 100
        cr.append(r)
    T4 = pd.DataFrame(cr)
    have = T4[[f"{k}|净10bp" for k in "cde"]].notna().all(axis=1)
    mrow = {"持有月": f"均值（(c)(d)(e) 净值都有的 {int(have.sum())} 个月）"}
    for c in T4.columns[4:]:
        mrow[c] = T4.loc[have, c].mean()
    T4 = pd.concat([T4, pd.DataFrame([mrow])], ignore_index=True); T4["protocol_sha256"] = ph
    T4.to_csv(out / "oos_crash_months.csv", index=False)

    # Novy-Marx 复现（毛多空）
    gcols = ["p", "a", "b", "x_sue", "x_bsue", "x_car3", "e"]
    G = pd.DataFrame({k: M[f"{k}__gross_ls"] for k in gcols}).dropna()
    mrows = []
    for k in gcols:
        y = G[k]; vol = y.std() * np.sqrt(12)
        def mdd(z):
            c_ = (1 + z).cumprod(); return float((c_ / c_.cummax() - 1).min() * 100)
        mrows.append(dict(版本=LABEL[k], 窗口=f"{G.index.min():%Y-%m}..{G.index.max():%Y-%m}", N月=len(y), 年化均值pct=y.mean() * 1200,
                          波动pct=vol * 100, 偏度=float(y.skew()), 超额峰度=float(y.kurt()), 最大损失pct自然波动=mdd(y),
                          最大损失pct缩放到10pct波动=mdd(y * 0.1 / vol), 最差月pct=float(y.min() * 100), 夏普=y.mean() * 12 / vol))
    for x, y in [("b", "a"), ("x_bsue", "x_sue")]:
        dd = G[x] - G[y]; mt = sm.OLS(dd, np.ones(len(dd))).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        mrows.append(dict(版本=f"均值差 {LABEL[x]} − {LABEL[y]}", 年化均值pct=dd.mean() * 1200, 均值差t=float(mt.tvalues.iloc[0]), N月=len(dd)))
    T5 = pd.DataFrame(mrows); T5["protocol_sha256"] = ph
    T5.to_csv(out / "oos_novymarx_moments.csv", index=False)
    F3 = F[["mktrf", "smb", "hml"]]
    span = []
    for y, xs in [("p", ["x_sue", "x_car3"]), ("p", ["a"]), ("a", ["p"]), ("b", ["p"]), ("x_sue", ["p"]), ("x_bsue", ["p", "x_sue"])]:
        X = pd.concat([F3, G[xs]], axis=1).reindex(G.index)
        df = pd.concat([G[y].rename("y"), X], axis=1).dropna()
        res = sm.OLS(df["y"], sm.add_constant(df[X.columns])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        r = {"因变量": LABEL[y], "解释变量": "FF3 + " + " + ".join(LABEL[x] for x in xs), "N月": int(res.nobs),
             "alpha月%": res.params["const"] * 100, "t(alpha)": res.tvalues["const"], "R2": res.rsquared}
        for x in xs:
            r[f"系数[{LABEL[x]}]"] = res.params[x]; r[f"t[{LABEL[x]}]"] = res.tvalues[x]
        span.append(r)
    T6 = pd.DataFrame(span); T6["protocol_sha256"] = ph
    T6.to_csv(out / "oos_novymarx_spanning.csv", index=False)

    CK = pd.DataFrame(chk); CK["protocol_sha256"] = ph
    CK.to_csv(out / "oos_reproduction_checks.csv", index=False)
    pd.set_option("display.width", 250)
    print(CK.to_string(index=False), flush=True)
    (out / ("OOS_DONE" if not a.dry else "DRY_OOS_DONE")).write_text(time.strftime("%Y-%m-%d %H:%M:%S") + " " + ph)
    log("完成")


if __name__ == "__main__":
    main()
