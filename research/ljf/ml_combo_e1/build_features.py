"""E1 特征构造：28 个有文献依据的经典特征 + 缺失指示，月频长表。

数据与股票池完全复用同学 work_full 的 factors.prepare(top_univ=3000)
（每月 mvel1 前 3000、原始价 >= 5 美元、exchcd in {1,2,3}）。
不修改、不写入 work_full。输出写到本目录 data/：
  features.parquet     t, permno, me, 28 个原值特征, 28 个秩特征(r_*), 8 个缺失指示(m_*)
  labels_dev.parquet   t <= 1999-12 的下月收益 fwd 与其截面秩 y
  labels_test.parquet  t >= 2000-01 的下月收益（只有 run_test 在协议哈希校验后才读）
所有特征在月末 t 只用 <= t 的数据；不用开盘价、最高/最低价（1963–1991 缺或不全）。
"""
from __future__ import annotations

import gc
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

WF = "/path/to/quant_lab/class/work_full"
sys.path.insert(0, WF)
from data_loader import load_crsp, load_comp, crsp_monthend_me, merge_comp_crsp  # noqa: E402
from factors import FactorData, prepare, raw_momentum, short_term_reversal, _monthly  # noqa: E402
from characteristics import _to_rebal_frame  # noqa: E402
from factor_eval import forward_returns  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"
START = pd.Timestamp("1963-01-01")
TEST_START = pd.Timestamp("2000-01-01")

PRICE_FEATS = ["mom12_1", "mom6_1", "mom12_7", "rev1", "lt_rev", "high52", "seas", "indmom",
               "beta", "vol1m", "ivol", "maxret", "skew12m",
               "size", "turn", "std_turn", "amihud", "dolvol", "zerotrade"]
FUND_FEATS = ["bm", "ep", "gp", "ag", "accr_bs", "lev", "issue"]
VOLUME_FEATS = ["turn", "std_turn", "amihud", "dolvol", "zerotrade"]
FEATS = PRICE_FEATS + FUND_FEATS


def log(*a):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.strftime('%H:%M:%S')} maxrss={rss:.1f}GB]", *a, flush=True)


def gao_ritter_factor(dates: pd.Series, exchcd: pd.Series) -> np.ndarray:
    """Gao-Ritter(2010) NASDAQ 成交量重复计数调整：2001-02 前 /2，2001-02..2001-12 /1.8，
    2002–2003 /1.6，2004 起 /1。NYSE/AMEX 不调整。"""
    f = np.ones(len(dates), dtype=np.float32)
    nas = (exchcd.values == 3)
    dv = dates.values
    f[nas & (dv < np.datetime64("2001-02-01"))] = 2.0
    f[nas & (dv >= np.datetime64("2001-02-01")) & (dv < np.datetime64("2002-01-01"))] = 1.8
    f[nas & (dv >= np.datetime64("2002-01-01")) & (dv < np.datetime64("2004-01-01"))] = 1.6
    return f


def _nanstd(a, min_obs, ddof=1):
    cnt = (~np.isnan(a)).sum(0)
    with np.errstate(all="ignore"):
        s = np.nanstd(a, axis=0, ddof=ddof)
    s[cnt < min_obs] = np.nan
    return s


def _nanmean(a, min_obs):
    cnt = (~np.isnan(a)).sum(0)
    with np.errstate(all="ignore"):
        s = np.nanmean(a, axis=0)
    s[cnt < min_obs] = np.nan
    return s


def daily_window_features(d: FactorData, turn: np.ndarray, dvol: np.ndarray, vol0: np.ndarray):
    """逐月末用 numpy 切窗口计算日频特征（只在股票池列上算）。"""
    names = ["high52", "lt_rev", "mom6_1", "mom12_7", "beta", "vol1m", "ivol", "maxret", "skew12m",
             "turn", "std_turn", "amihud", "dolvol", "zerotrade"]
    out = {n: np.full((len(d.rebal), d.close.shape[1]), np.nan, dtype=np.float32) for n in names}
    cv = d.close.values
    rv = d.ret.values
    ff = d.ff
    mkt = ff["mktrf"].values
    fac = ff[["mktrf", "smb", "hml"]].values
    rf = ff["rf"].values
    pos = d.close.index.get_indexer(d.rebal)
    for j, i in enumerate(pos):
        if d.rebal[j] < START - pd.DateOffset(months=1) or i < 760:
            continue
        cidx = np.where(d.univ.values[j])[0]
        if len(cidx) == 0:
            continue
        C = cv[i - 251:i + 1, cidx]
        with np.errstate(all="ignore"):
            hi = np.nanmax(C, axis=0)
            okc = (~np.isnan(C)).sum(0) >= 120
            out["high52"][j, cidx] = np.where(okc, cv[i, cidx] / hi, np.nan)
            out["lt_rev"][j, cidx] = cv[i - 252, cidx] / cv[i - 756, cidx] - 1.0
            out["mom6_1"][j, cidx] = cv[i - 21, cidx] / cv[i - 126, cidx] - 1.0
            out["mom12_7"][j, cidx] = cv[i - 147, cidx] / cv[i - 252, cidx] - 1.0
        # 1 年日度 CAPM beta（超额收益）
        R = rv[i - 251:i + 1, cidx] - rf[i - 251:i + 1, None]
        x = mkt[i - 251:i + 1]
        M = ~np.isnan(R)
        n = M.sum(0)
        X = np.where(M, x[:, None], 0.0)
        Y = np.where(M, R, 0.0)
        with np.errstate(all="ignore"):
            mx, my = X.sum(0) / n, Y.sum(0) / n
            cov = (X * Y).sum(0) / n - mx * my
            var = (X * X).sum(0) / n - mx * mx
            b = cov / var
        b[n < 120] = np.nan
        out["beta"][j, cidx] = b
        # 偏度（252 日）
        Rr = rv[i - 251:i + 1, cidx]
        with np.errstate(all="ignore"):
            mu = np.nanmean(Rr, 0)
            dev = Rr - mu
            m2 = np.nanmean(dev ** 2, 0)
            m3 = np.nanmean(dev ** 3, 0)
            sk = m3 / m2 ** 1.5
        sk[(~np.isnan(Rr)).sum(0) < 120] = np.nan
        out["skew12m"][j, cidx] = sk
        # 最近 21 日：波动、最大日收益、FF3 特质波动
        R1 = rv[i - 20:i + 1, cidx]
        out["vol1m"][j, cidx] = _nanstd(R1, 15)
        with np.errstate(all="ignore"):
            mx1 = np.nanmax(R1, 0)
        mx1[(~np.isnan(R1)).sum(0) < 15] = np.nan
        out["maxret"][j, cidx] = mx1
        Ye = R1 - rf[i - 20:i + 1, None]
        Xf = np.column_stack([np.ones(21), fac[i - 20:i + 1]])
        Mf = (~np.isnan(Ye)).astype(np.float64)
        Y0 = np.where(Mf > 0, Ye, 0.0)
        XtX = np.einsum("tk,tn,tl->nkl", Xf, Mf, Xf, optimize=True) + 1e-10 * np.eye(4)
        XtY = np.einsum("tk,tn,tn->nk", Xf, Mf, Y0, optimize=True)
        cnt = Mf.sum(0)
        ok = cnt >= 15
        iv = np.full(len(cidx), np.nan)
        if ok.any():
            bb = np.linalg.solve(XtX[ok], XtY[ok][..., None])[..., 0]
            E = (Ye[:, ok] - Xf @ bb.T)
            E = np.where(Mf[:, ok] > 0, E, np.nan)
            with np.errstate(all="ignore"):
                iv[ok] = np.sqrt(np.nansum(E ** 2, 0) / (cnt[ok] - 4))
        out["ivol"][j, cidx] = iv
        # 成交量类（NASDAQ 1973–1982 无成交量 → NaN，由缺失指示处理）
        T63 = turn[i - 62:i + 1, cidx]
        out["turn"][j, cidx] = _nanmean(T63, 40)
        out["std_turn"][j, cidx] = _nanstd(T63, 40)
        D63 = dvol[i - 62:i + 1, cidx]
        with np.errstate(all="ignore"):
            out["dolvol"][j, cidx] = np.log(_nanmean(np.where(D63 > 0, D63, np.nan), 40))
        D252 = dvol[i - 251:i + 1, cidx]
        with np.errstate(all="ignore"):
            ill = np.abs(rv[i - 251:i + 1, cidx]) / (D252 / 1e6)
        ill = np.where(D252 > 0, ill, np.nan)
        out["amihud"][j, cidx] = _nanmean(ill, 120)
        Z = vol0[i - 251:i + 1, cidx]          # 1=零成交, 0=有成交, NaN=无成交量数据
        out["zerotrade"][j, cidx] = _nanmean(Z, 120)
        if j % 60 == 0:
            log("daily feats", d.rebal[j].date())
    return {n: pd.DataFrame(v, index=d.rebal, columns=d.close.columns) for n, v in out.items()}


def monthly_features(d: FactorData, sic2: pd.DataFrame):
    """Heston-Sadka 季节性、Moskowitz-Grinblatt 行业动量（月频收益来自同学 _monthly）。"""
    mret, _, _ = _monthly(d)
    mv = mret.values.astype(np.float64)
    J, N = mv.shape
    seas = np.full((J, N), np.nan)
    ind = np.full((J, N), np.nan)
    univ = d.univ.values
    mc = d.mcap.loc[d.rebal].values
    sic = sic2.values
    for j in range(J):
        if j >= 59:
            lags = mv[[j - 11, j - 23, j - 35, j - 47, j - 59]]
            cnt = (~np.isnan(lags)).sum(0)
            with np.errstate(all="ignore"):
                s = np.nanmean(lags, 0)
            s[cnt < 3] = np.nan
            seas[j] = np.where(univ[j], s, np.nan)
        if j >= 5:
            blk = mv[j - 5:j + 1]
            cnt = (~np.isnan(blk)).sum(0)
            cum = np.nanprod(1 + blk, 0) - 1
            cum[cnt < 4] = np.nan
            u = univ[j] & ~np.isnan(cum) & ~np.isnan(sic[j]) & (mc[j] > 0)
            if u.sum() < 50:
                continue
            df = pd.DataFrame({"s": sic[j, u], "r": cum[u], "w": mc[j, u]})
            df["rw"] = df["r"] * df["w"]
            g = df.groupby("s").agg(rw=("rw", "sum"), w=("w", "sum"), n=("r", "size"))
            g = g[g["n"] >= 5]
            irt = (g["rw"] / g["w"])
            val = pd.Series(sic[j]).map(irt).values
            ind[j] = np.where(univ[j], val, np.nan)
    return {"seas": pd.DataFrame(seas, index=d.rebal, columns=d.close.columns),
            "indmom": pd.DataFrame(ind, index=d.rebal, columns=d.close.columns)}


def fundamental_features(d: FactorData):
    """年报基本面，PIT 口径同同学 characteristics.py：datadate+6 月可用、月末 as-of、
    超过 549 天视为过期。accr_bs 中 dlc/txp 变动缺失按 0 处理（Hou-Xue-Zhang 2015 惯例）。"""
    cols = ["gvkey", "datadate", "ceq", "seq", "at", "sale", "cogs", "lt", "pstk", "txditc",
            "ib", "act", "che", "lct", "txp", "dlc", "dp", "csho", "ajex"]
    fa = load_comp("a", columns=cols)
    fa["gvkey"] = fa["gvkey"].astype(str)
    fa = fa.sort_values(["gvkey", "datadate"])
    g = fa.groupby("gvkey")
    fa["at_lag"] = g["at"].shift(1)
    for c in ["act", "che", "lct", "dlc", "txp"]:
        fa[c + "_lag"] = g[c].shift(1)
    fa["shares"] = fa["csho"] * fa["ajex"]
    fa["shares_lag"] = g["shares"].shift(1)
    me = crsp_monthend_me()
    m = merge_comp_crsp(fa, me, freq="a")
    del fa, me
    gc.collect()
    be = m["ceq"].fillna(m["seq"]) + m["txditc"].fillna(0) - m["pstk"].fillna(0)
    be = be.where(be > 0)
    at = m["at"].where(m["at"] > 0)
    at_lag = m["at_lag"].where(m["at_lag"] > 0)
    ME = m["ME"].where(m["ME"] > 0)
    with np.errstate(all="ignore"):
        m["bm"] = be / ME
        m["ep"] = m["ib"] / ME
        m["gp"] = (m["sale"] - m["cogs"]) / at
        m["ag"] = at / at_lag - 1.0
        m["lev"] = m["lt"] / at
        m["issue"] = m["shares"] / m["shares_lag"].where(m["shares_lag"] > 0) - 1.0
        d_ca = m["act"] - m["act_lag"]
        d_cash = m["che"] - m["che_lag"]
        d_cl = m["lct"] - m["lct_lag"]
        d_std = (m["dlc"] - m["dlc_lag"]).fillna(0.0)
        d_tp = (m["txp"] - m["txp_lag"]).fillna(0.0)
        m["accr_bs"] = ((d_ca - d_cash) - (d_cl - d_std - d_tp) - m["dp"]) / at_lag
    out = {}
    for nm in FUND_FEATS:
        piv = m.pivot_table(index="date", columns="permno", values=nm, aggfunc="last")
        out[nm] = _to_rebal_frame(piv, d).where(d.univ)
    return out


def xs_rank(panel: pd.DataFrame, col: str) -> np.ndarray:
    """每月截面秩变换到 [-1,1]；缺失 -> 0（截面中位数）。"""
    g = panel.groupby("t")[col]
    r = g.rank(method="average")
    n = g.transform("count")
    s = 2.0 * (r - 1.0) / (n - 1.0) - 1.0
    s = s.where(n > 1)
    return s.fillna(0.0).astype(np.float32).values


def main():
    t0 = time.time()
    log("prepare(top_univ=3000) ...")
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    gc.collect()
    log("universe cols", len(act), "rebal", len(d.rebal))

    log("load turnover/vol/exchcd ...")
    px = load_crsp(columns=["permno", "date", "vol", "prc", "shrout", "exchcd"], permnos=list(act),
                   float32=True)
    px = px[px["exchcd"].isin([1, 2, 3])]
    adj = gao_ritter_factor(px["date"], px["exchcd"].astype(float))
    vol = px["vol"].values / adj
    sh = px["shrout"].values
    with np.errstate(all="ignore"):
        px["turn"] = np.where(sh > 0, vol / (sh * 1000.0), np.nan).astype(np.float32)   # shrout 单位千股
    px["dv"] = (np.abs(px["prc"].values) * vol).astype(np.float32)
    px["z"] = np.where(np.isnan(px["vol"].values), np.nan, (px["vol"].values == 0).astype(np.float32))
    px["z"] = px["z"].astype(np.float32)
    piv = {}
    for c in ["turn", "dv", "z"]:
        piv[c] = px.pivot(index="date", columns="permno", values=c).reindex(
            index=d.close.index, columns=d.close.columns).values.astype(np.float32)
    del px, adj, vol, sh
    gc.collect()
    log("pivots done")

    sicdf = load_crsp(columns=["permno", "date", "siccd"], permnos=list(act))
    sicdf = sicdf[sicdf["date"].isin(d.rebal)].copy()
    sicdf["siccd"] = pd.to_numeric(sicdf["siccd"].astype(str), errors="coerce")
    sic2 = (sicdf.pivot(index="date", columns="permno", values="siccd") // 100).reindex(
        index=d.rebal, columns=d.close.columns).astype(np.float64)
    del sicdf

    feats = {}
    feats["mom12_1"] = raw_momentum(d)          # 同学原函数
    feats["rev1"] = short_term_reversal(d)      # 同学原函数
    feats.update(daily_window_features(d, piv["turn"], piv["dv"], piv["z"]))
    del piv
    gc.collect()
    log("daily window feats done")
    feats.update(monthly_features(d, sic2))
    mc = d.mcap.loc[d.rebal]
    feats["size"] = np.log(mc.where(mc > 0)).where(d.univ)
    log("monthly feats done")
    feats.update(fundamental_features(d))
    log("fundamental feats done")
    fwd = forward_returns(d)                    # 同学原函数：t->t+1 tot_ret 复利含退市
    log("fwd done")

    # ---- 长表 ----
    keep = d.rebal[d.rebal >= START]
    frames = []
    for t in keep:
        u = d.univ.loc[t].values
        idx = d.close.columns[u]
        sub = {"t": np.full(len(idx), t), "permno": idx.values.astype(np.int64),
               "me": mc.loc[t, idx].values.astype(np.float32),
               "fwd": fwd.loc[t, idx].values.astype(np.float32)}
        for nm in FEATS:
            sub[nm] = feats[nm].loc[t, idx].values.astype(np.float32)
        frames.append(pd.DataFrame(sub))
    panel = pd.concat(frames, ignore_index=True)
    del frames, feats
    gc.collect()
    log("panel rows", len(panel))
    for nm in FEATS:
        x = panel[nm].astype(np.float64)
        panel[nm] = x.where(np.isfinite(x)).astype(np.float32)
    for nm in FEATS:
        panel["r_" + nm] = xs_rank(panel, nm)
    for nm in FUND_FEATS:
        panel["m_" + nm] = panel[nm].isna().astype(np.float32)
    panel["m_volume"] = panel["turn"].isna().astype(np.float32)
    # 标签：下月收益截面秩（训练用），fwd 原值（组合评估用，缺失记 0 现金）
    lab = panel[["t", "permno", "fwd"]].copy()
    lab["y"] = xs_rank(lab.assign(fwd=lab["fwd"]), "fwd")
    lab.loc[lab["fwd"].isna(), "y"] = np.nan
    panel = panel.drop(columns=["fwd"])
    OUT.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT / "features.parquet", index=False)
    lab[lab["t"] < TEST_START].to_parquet(OUT / "labels_dev.parquet", index=False)
    lab[lab["t"] >= TEST_START].to_parquet(OUT / "labels_test.parquet", index=False)
    # 覆盖率（全样本，按年代；只看非缺失比例，不涉及收益）
    cov = panel.groupby(panel["t"].dt.year // 10 * 10)[FEATS].apply(lambda g: g.notna().mean())
    cov.to_csv(OUT.parent / "out" / "feature_coverage_by_decade.csv")
    log("done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
