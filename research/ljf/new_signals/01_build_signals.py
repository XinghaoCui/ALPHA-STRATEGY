"""按 PROTOCOL.md 第 2 节构造 5 个信号（只用 t 及以前的数据，不计算任何未来收益）。

输出：
  缓存  newsig_cache/sig_<名称>.parquet   (建仓月末 t × permno，已限制在股票池内，未乘方向)
        newsig_cache/univ.parquet          股票池掩码
  本目录 signal_coverage.csv               每个信号每月的有效股票数
用法：PYTHONDONTWRITEBYTECODE=1 python -B 01_build_signals.py
"""
from __future__ import annotations
import gc
import sys
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/path/to/quant_lab/class/work_legacy")
from data_loader import load_crsp, load_comp, attach_permno, merge_comp_crsp  # noqa: E402
from factors import FactorData, prepare  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = Path("/tmp/ljf/scratchpad/newsig_cache")
CACHE.mkdir(parents=True, exist_ok=True)


def check_protocol():
    h = hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
    reg = (HERE / "PROTOCOL.sha256").read_text().split()[0]
    if h != reg:
        raise SystemExit(f"PROTOCOL.md 已被改动：{h} != 登记的 {reg}")
    return h


def month_panel(df, value, rebal, cols, how="sum"):
    """日度 → 月度面板（行 = 当月最后交易日 t）。当月无记录 → NaN。"""
    g = df.groupby(["ym", "permno"], observed=True)[value]
    s = g.sum(min_count=1) if how == "sum" else g.apply(lambda x: np.prod(1 + x.dropna()) - 1 if x.notna().any() else np.nan)
    p = s.unstack("permno")
    ym = pd.PeriodIndex(rebal, freq="M")
    p = p.reindex(index=ym, columns=cols)
    p.index = rebal
    return p


def vol_trend(V: pd.DataFrame, win=60, min_obs=30) -> pd.DataFrame:
    v = V.to_numpy(float)
    out = np.full_like(v, np.nan)
    for j in range(v.shape[0]):
        a = max(0, j - win + 1)
        Y = v[a:j + 1]
        M = np.isfinite(Y)
        cnt = M.sum(0)
        ok = cnt >= min_obs
        if not ok.any():
            continue
        x = np.arange(Y.shape[0], dtype=float)[:, None] * np.ones((1, Y.shape[1]))
        Y0 = np.where(M, Y, 0.0); X0 = np.where(M, x, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            xb = X0.sum(0) / cnt; yb = Y0.sum(0) / cnt
            sxy = (np.where(M, (x - xb) * (Y - yb), 0.0)).sum(0)
            sxx = (np.where(M, (x - xb) ** 2, 0.0)).sum(0)
            slope = sxy / sxx
            r = slope / yb
        r[~ok | ~(yb > 0) | ~(sxx > 0)] = np.nan
        out[j] = r
    return pd.DataFrame(out, index=V.index, columns=V.columns)


def winsor(x):
    lo, hi = np.nanpercentile(x, [1, 99])
    return np.clip(x, lo, hi)


def main():
    ph = check_protocol()
    print("protocol sha256", ph, flush=True)
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    cols, rebal, univ = act, d.rebal, d.univ
    univ.astype(np.int8).to_parquet(CACHE / "univ.parquet")
    print("universe", univ.shape, flush=True)

    raw = load_crsp(columns=["permno", "date", "vol", "cfacshr", "prc", "exchcd", "tot_ret"])
    raw = raw[raw["permno"].isin(cols)]
    raw["ym"] = raw["date"].dt.to_period("M")
    raw["adjvol"] = raw["vol"] * raw["cfacshr"]
    raw["dv"] = raw["prc"].abs() * raw["vol"]
    sigs = {}

    # ---- 2.1 VolumeTrend
    V = month_panel(raw, "adjvol", rebal, cols)
    sigs["VolumeTrend"] = vol_trend(V).where(univ)
    print("VolumeTrend done", flush=True)

    # ---- 2.2 VolMkt
    DV = month_panel(raw, "dv", rebal, cols)
    avg = DV.rolling(12, min_periods=9).mean()
    me = d.mcap.loc[rebal] * 1e6           # mvel1 百万美元 → 美元（只影响量纲，不影响排序）
    sigs["VolMkt"] = (avg / me.where(me > 0)).where(univ)
    del V, DV, avg; gc.collect()
    print("VolMkt done", flush=True)

    # ---- 2.3 ExchSwitch
    ex = raw[["permno", "date", "exchcd"]].sort_values(["permno", "date"])
    ex["prev"] = ex.groupby("permno")["exchcd"].shift()
    ex["prevdate"] = ex.groupby("permno")["date"].shift()
    upg = (((ex.prev == 2) | (ex.prev == 3)) & (ex.exchcd == 1)) | ((ex.prev == 3) & (ex.exchcd == 2))
    near = (ex["date"] - ex["prevdate"]).dt.days <= 31
    ev = ex[ex.prev.notna() & upg & near][["permno", "date"]]
    ev.to_csv(HERE / "exchswitch_events.csv", index=False)
    flag = pd.DataFrame(0.0, index=rebal, columns=cols)
    for t in rebal:
        p = ev.loc[(ev.date <= t) & (ev.date > t - pd.DateOffset(months=12)), "permno"].unique()
        flag.loc[t, flag.columns.intersection(p)] = 1.0
    flag.loc[:"2000-12-31"] = np.nan                  # 2000 年标记不完整，不用
    sigs["ExchSwitch"] = flag.where(univ)
    print("ExchSwitch done, events", len(ev), flush=True)
    del ex; gc.collect()

    # ---- 2.4 AnnouncementReturn
    cal = d.ret.index
    q = load_comp("q", columns=["gvkey", "datadate", "rdq"])
    q = attach_permno(q)
    q = q[q["rdq"].notna() & q["permno"].isin(cols)][["permno", "rdq"]].copy()
    q["rdq"] = pd.to_datetime(q["rdq"])
    q = q.drop_duplicates(["permno", "rdq"])
    day0 = cal.searchsorted(q["rdq"].values, side="left")
    ok = (day0 >= 1) & (day0 + 2 < len(cal))
    q, day0 = q[ok], day0[ok]
    ci = cols.get_indexer(q["permno"].values)
    mkt = d.ff["mkt"].to_numpy(float)                 # d.ff 已对齐 CRSP 交易日
    E = d.ret.to_numpy(float) - mkt[:, None]
    rows = day0[:, None] + np.array([-1, 0, 1, 2])[None, :]
    W = E[rows, ci[:, None]]
    n_ok = np.isfinite(W).sum(1)
    ar = np.where(n_ok >= 3, np.nansum(W, axis=1), np.nan)
    evq = pd.DataFrame({"permno": q["permno"].values, "day0": cal[day0], "end": cal[day0 + 2], "ar": ar}).dropna()
    evq = evq.sort_values("end").drop_duplicates(["permno", "end"], keep="last")
    grid = pd.DataFrame({"t": np.repeat(rebal.values, len(cols)), "permno": np.tile(cols.values, len(rebal))})
    grid = grid.sort_values("t")
    m = pd.merge_asof(grid, evq.rename(columns={"end": "t_end"}).sort_values("t_end"),
                      left_on="t", right_on="t_end", by="permno", direction="backward")
    m.loc[(m["t"] - m["day0"]).dt.days > 183, "ar"] = np.nan
    AR = m.pivot(index="t", columns="permno", values="ar").reindex(index=rebal, columns=cols)
    sigs["AnnouncementReturn"] = AR.where(univ)
    del E, W, m, grid; gc.collect()
    print("AnnouncementReturn done, events", len(evq), flush=True)

    # ---- 2.5 IntanBM
    R = month_panel(raw.assign(lr=np.log1p(raw["tot_ret"].astype(float))), "lr", rebal, cols)  # 月对数收益 = 日对数收益之和
    del raw; gc.collect()
    cnt60 = R.notna().rolling(60, min_periods=60).sum()
    r5 = R.rolling(60, min_periods=54).sum().where(cnt60 >= 54)
    key = pd.DatetimeIndex(rebal.to_period("M").to_timestamp(how="end").normalize())
    me_long = (d.mcap.loc[rebal].set_axis(key).stack().rename("ME").reset_index())
    me_long.columns = ["date", "permno", "ME"]
    fa = load_comp("a", columns=["gvkey", "datadate", "ceq"])
    mg = merge_comp_crsp(fa, me_long, freq="a")
    mg["BM"] = np.where((mg["ceq"] > 0) & (mg["ME"] > 0), mg["ceq"] / mg["ME"], np.nan)
    BM = mg.pivot_table(index="date", columns="permno", values="BM").reindex(index=key, columns=cols)
    BM.index = rebal
    lbm = np.log(BM)
    lbm_lag = lbm.shift(60)
    rB = lbm - lbm_lag + r5
    intan = pd.DataFrame(np.nan, index=rebal, columns=cols)
    for j, t in enumerate(rebal):
        y, x1, x2 = r5.iloc[j].values, lbm_lag.iloc[j].values, rB.iloc[j].values
        okk = univ.iloc[j].values & np.isfinite(y) & np.isfinite(x1) & np.isfinite(x2)
        if okk.sum() < 100:
            continue
        yy, a1, a2 = winsor(y[okk]), winsor(x1[okk]), winsor(x2[okk])
        X = np.column_stack([np.ones(okk.sum()), a1, a2])
        b, *_ = np.linalg.lstsq(X, yy, rcond=None)
        res = np.full(len(cols), np.nan); res[okk] = yy - X @ b
        intan.iloc[j] = res
    sigs["IntanBM"] = intan
    print("IntanBM done", flush=True)

    cov = {}
    for k, s in sigs.items():
        s.astype(np.float32).to_parquet(CACHE / f"sig_{k}.parquet")
        cov[k] = s.notna().sum(axis=1)
        nz = s.notna().sum(axis=1); first = nz[nz >= 50].index.min()
        print(f"{k}: first month with >=50 names {first.date() if pd.notna(first) else None}, median names {nz[nz > 0].median()}", flush=True)
    cov["ExchSwitch_flagged"] = (sigs["ExchSwitch"] == 1).sum(axis=1)
    cov["universe"] = univ.sum(axis=1)
    c = pd.DataFrame(cov); c["protocol_sha256"] = ph
    c.to_csv(HERE / "signal_coverage.csv")
    print("saved", flush=True)


if __name__ == "__main__":
    main()
