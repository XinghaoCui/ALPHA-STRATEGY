"""盈利动量信号构造的纯函数（只用 t 及以前的信息，不计算任何未来收益）。

SUE：照抄同学 characteristics_pead.build_sue_panel 的构造（季节性随机游走，总 ibq，
     分母 = 过去 8 季惊喜的标准差、排除当季、至少 6 季），只是改为作用在传入的季报表上，
     以便在 2000 年前补历史、并在 1958–2025 数据上复用。与原函数的唯一差别在事件筛选：
     本文只用 rdq 非空且 rdq ≥ datadate 的季报，不用同学"rdq 缺失时 datadate+250 日"的回退。
CAR3：Novy-Marx (2015) 的定义：最近一次公告（rdq）前一日到后一日 3 个交易日的个股收益减市场收益之和。
     day0 = 第一个 ≥ rdq 的交易日；窗口 day0−1、day0、day0+1；至少 2 天有收益。
可用性：月末 t 只用窗口最后一天 day0+1 ≤ t 的公告；公告日距 t 超过 STALE_DAYS 天视为缺失。
     SUE 与 CAR3 取自同一次公告。
"""
from __future__ import annotations
import numpy as np
import pandas as pd

PEAD_COLS = ["gvkey", "datadate", "fyearq", "fqtr", "rdq", "ibq"]
SUE_MIN_HIST = 6
SUE_STD_WIN = 8
STALE_DAYS = 183
GROUP = 10                      # 控制过去表现版本：按 12-1 动量排成每组 10 只


def sue_quarters(fq: pd.DataFrame) -> pd.DataFrame:
    """同学 build_sue_panel 的逐季 SUE（不含 avail 一步）。返回 [gvkey, datadate, rdq, sue]。"""
    fq = fq[PEAD_COLS].copy()
    fq["gvkey"] = fq["gvkey"].astype(str)
    fq = fq.sort_values(["gvkey", "datadate"]).reset_index(drop=True)
    key_ok = fq["fyearq"].notna() & fq["fqtr"].notna()
    fq = pd.concat([fq[key_ok].drop_duplicates(subset=["gvkey", "fyearq", "fqtr"], keep="last"),
                    fq[~key_ok]]).sort_values(["gvkey", "datadate"]).reset_index(drop=True)
    cur = fq[["gvkey", "datadate", "fyearq", "fqtr", "rdq", "ibq"]].copy()
    lag = fq[["gvkey", "fyearq", "fqtr", "ibq"]].copy()
    lag["fyearq"] = lag["fyearq"] + 1
    lag = lag.rename(columns={"ibq": "ibq_yago"})
    cur = cur.merge(lag, on=["gvkey", "fyearq", "fqtr"], how="left")
    cur["surprise"] = cur["ibq"] - cur["ibq_yago"]
    cur = cur.sort_values(["gvkey", "datadate"]).reset_index(drop=True)
    cur["surp_lag"] = cur.groupby("gvkey")["surprise"].shift(1)
    cur["surp_std"] = cur.groupby("gvkey")["surp_lag"].transform(
        lambda x: x.rolling(SUE_STD_WIN, min_periods=SUE_MIN_HIST).std())
    with np.errstate(divide="ignore", invalid="ignore"):
        cur["sue"] = cur["surprise"] / cur["surp_std"].where(cur["surp_std"] > 0)
    cur["rdq"] = pd.to_datetime(cur["rdq"], errors="coerce")
    return cur[["gvkey", "datadate", "rdq", "sue"]]


def announcement_events(sueq: pd.DataFrame, link: pd.DataFrame, attach_permno, cal: pd.DatetimeIndex,
                        ret: np.ndarray, mkt: np.ndarray, cols: pd.Index) -> pd.DataFrame:
    """逐公告：permno、rdq、窗口末日 end、SUE、CAR3。只用 rdq 非空且 rdq ≥ datadate 的季报。"""
    ev = sueq[sueq["rdq"].notna() & (sueq["rdq"] >= sueq["datadate"])].copy()
    ev = attach_permno(ev, link)
    ev = ev[ev["permno"].isin(cols)].copy()
    ev["rdq"] = ev["rdq"].dt.normalize()
    day0 = cal.searchsorted(ev["rdq"].values, side="left")
    ok = (day0 >= 1) & (day0 + 1 < len(cal))
    ev, day0 = ev[ok].copy(), day0[ok]
    ci = cols.get_indexer(ev["permno"].values)
    rows = day0[:, None] + np.array([-1, 0, 1])[None, :]
    W = ret[rows, ci[:, None]] - mkt[rows]
    n_ok = np.isfinite(W).sum(1)
    ev["car3"] = np.where(n_ok >= 2, np.nansum(W, axis=1), np.nan)
    ev["day0"] = cal[day0]
    ev["end"] = cal[day0 + 1]
    ev = ev.sort_values(["permno", "rdq", "datadate"]).drop_duplicates(["permno", "rdq"], keep="last")
    ev = ev.sort_values(["permno", "end", "rdq"]).drop_duplicates(["permno", "end"], keep="last")
    return ev[["permno", "gvkey", "datadate", "rdq", "day0", "end", "sue", "car3"]].reset_index(drop=True)


def event_panels(ev: pd.DataFrame, rebal: pd.DatetimeIndex, cols: pd.Index, univ: pd.DataFrame):
    """月末 t 的最近一次公告（end ≤ t，t − rdq ≤ STALE_DAYS）→ SUE、CAR3 面板（限股票池）。"""
    grid = pd.DataFrame({"t": np.repeat(rebal.values, len(cols)), "permno": np.tile(cols.values, len(rebal))})
    grid = grid.sort_values("t")
    e = ev.rename(columns={"end": "t_end"}).sort_values("t_end")
    e["permno"] = e["permno"].astype(grid["permno"].dtype)
    m = pd.merge_asof(grid, e[["permno", "t_end", "rdq", "sue", "car3"]], left_on="t", right_on="t_end",
                      by="permno", direction="backward")
    stale = (m["t"] - m["rdq"]).dt.days > STALE_DAYS
    m.loc[stale, ["sue", "car3"]] = np.nan
    out = {}
    for v in ["sue", "car3"]:
        p = m.pivot(index="t", columns="permno", values=v).reindex(index=rebal, columns=cols)
        out[v] = p.where(univ)
    age = m.pivot(index="t", columns="permno", values="rdq").reindex(index=rebal, columns=cols)
    return out["sue"], out["car3"], age


def cond_signal(em: pd.DataFrame, mom: pd.DataFrame, pool: pd.DataFrame, G: int = GROUP) -> pd.DataFrame:
    """控制过去表现的版本（Novy-Marx 第 3 节的匹配做法，改为十分位口径）。

    每月在 pool（有 EM 且有 12-1 动量）内按 12-1 动量排序，相邻每 G 只为一组（不足 G 只的余数并入最后一组），
    组内按 EM 排名，信号值 = 组内百分位 (rank−1)/(组大小−1)，再加 1e−6×EM 作同值时的次序。
    交给同学的十分位引擎后，做多端 ≈ 每组 EM 最高的一只，做空端 ≈ 每组 EM 最低的一只。
    """
    E, M, P = em.to_numpy(float), mom.to_numpy(float), pool.to_numpy(bool)
    out = np.full(E.shape, np.nan)
    for k in range(E.shape[0]):
        idx = np.where(P[k] & np.isfinite(E[k]) & np.isfinite(M[k]))[0]
        n = len(idx)
        if n < 50:
            continue
        o = idx[np.argsort(M[k, idx], kind="stable")]
        ng = n // G
        gid = np.minimum(np.arange(n) // G, ng - 1)
        df = pd.DataFrame({"g": gid, "e": E[k, o]})
        r = df.groupby("g")["e"].rank(method="first").to_numpy()
        sz = df.groupby("g")["e"].transform("size").to_numpy()
        out[k, o] = (r - 1.0) / (sz - 1.0) + 1e-6 * np.clip(E[k, o], -10, 10)
    return pd.DataFrame(out, index=em.index, columns=em.columns)


def resid_signal(em: pd.DataFrame, zm: pd.DataFrame) -> pd.DataFrame:
    """EM 对 12-1 动量 z 的逐月截面 OLS 残差（含常数）。"""
    E, Z = em.to_numpy(float), zm.to_numpy(float)
    out = np.full(E.shape, np.nan)
    for k in range(E.shape[0]):
        ok = np.isfinite(E[k]) & np.isfinite(Z[k])
        if ok.sum() < 50:
            continue
        X = np.column_stack([np.ones(ok.sum()), Z[k, ok]])
        b, *_ = np.linalg.lstsq(X, E[k, ok], rcond=None)
        out[k, ok] = E[k, ok] - X @ b
    return pd.DataFrame(out, index=em.index, columns=em.columns)


def leg_rank_spread(sig: pd.DataFrame, char: pd.DataFrame, univ: pd.DataFrame, nq: int = 10) -> pd.Series:
    """按 sig 做十分位（同学引擎口径：univ ∩ 有限 sig，rank(first)+qcut），
    返回逐月"多头端 − 空头端"在 char 上的平均截面百分位差（char 在同一池内排百分位）。只用 t 时点数据。"""
    S, C, U = sig.to_numpy(float), char.to_numpy(float), univ.to_numpy(bool)
    out = {}
    for k in range(S.shape[0]):
        idx = np.where(U[k] & np.isfinite(S[k]))[0]
        if len(idx) < nq * 5:
            continue
        q = pd.qcut(pd.Series(S[k, idx]).rank(method="first"), nq, labels=False).values
        c = pd.Series(C[k, idx]).rank(pct=True).values
        L, Sh = c[q == nq - 1], c[q == 0]
        out[sig.index[k]] = np.nanmean(L) - np.nanmean(Sh)
    return pd.Series(out)
