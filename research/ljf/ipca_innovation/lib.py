"""本目录公用：特征设定、IPCA 估计、因子收益、动量组合持仓与日收益、FF 因子。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, "/path/to/quant_lab/class/analysis")
sys.path.insert(0, "/path/to/quant_lab/class/analysis/mechanism")
from ff6_alpha import regress, forward_monthly_factors, FACTORS   # noqa: E402,F401

OUT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("INNOV_CACHE",
             "/tmp/ljf/scratchpad/ipca_innov_cache"))
CAPC = Path("/tmp/ljf/scratchpad/cap_cache")
FF5 = Path("/path/to/quant_lab/class/data_views/full/Compustat/raw/ff_fivefactors.parquet")
COMPONENTS = Path("/path/to/quant_lab/class/work_legacy/results/new_baseline_components.csv")

CHARS18 = ["size", "mom", "rev", "bm", "gp", "ag", "accr", "lev", "ep", "roe", "roa",
           "cfo_at", "ato", "pm", "capx_at", "issuance", "accr_bs", "rd_at"]
SPECS = {
    "a":  CHARS18 + ["const"],
    "b0": CHARS18 + ["int_mom", "lt_rev", "const"],
    "b":  CHARS18 + ["int_mom", "lt_rev", "high52w", "const"],
    "c":  CHARS18 + ["int_mom", "lt_rev", "high52w", "intra_mom", "on_mom", "const"],
    "cb": CHARS18 + ["int_mom", "lt_rev", "high52w", "intra_mom", "on_mom", "mkt_beta", "const"],
}
SPEC_LABEL = {
    "a": "(a) 原 18 特征",
    "b0": "(b0) 18 + 中期动量 + 长期反转",
    "b": "(b) 18 + KMP 过去收益类（中期动量、长期反转、52 周新高）",
    "c": "(c) (b) + 日内动量 + 12 个月隔夜收益",
    "cb": "(c+β) (c) + 过去一年市场 beta",
}
B_CUTOFF = pd.Timestamp("2009-11-30")     # 版本 B：只用 t <= 此日的行（收益最晚到 2009-12-31）
MAX_ITER, ITER_TOL = 20000, 1e-9


def load_z():
    z = pd.read_parquet(CACHE / "zpanel.parquet")
    z["const"] = 1.0
    return z


def fit(zest, cols, K):
    from ipca import InstrumentedPCA
    pc, _ = pd.factorize(zest["permno"], sort=True)
    tc, tu = pd.factorize(zest["t"], sort=True)
    m = InstrumentedPCA(n_factors=K, intercept=False, max_iter=MAX_ITER, iter_tol=ITER_TOL)
    m.fit(X=zest[cols].to_numpy(float), y=zest["exret"].to_numpy(float),
          indices=np.column_stack([pc, tc]), data_type="portfolio", quiet=True)
    G, F = m.get_factors()
    assert np.isfinite(G).all() and np.isfinite(F).all()
    return G, pd.DataFrame(F.T, index=pd.DatetimeIndex(tu), columns=[f"F{k+1}" for k in range(K)])


def month_blocks(zest, cols):
    return {t: (g[cols].to_numpy(float), g["exret"].to_numpy(float)) for t, g in zest.groupby("t", sort=True)}


def factor_returns(G, blocks):
    rows, conds = {}, []
    for t, (Z, r) in blocks.items():
        ZG = Z @ G
        A = ZG.T @ ZG
        conds.append(np.linalg.cond(A))
        rows[t] = np.linalg.solve(A, ZG.T @ r)
    F = pd.DataFrame(rows).T
    F.columns = [f"F{k+1}" for k in range(G.shape[1])]
    return F, float(np.max(conds))


_FF = None


def ff_monthly():
    """(t, t+1] 复利的 FF5+UMD+rf+mkt，index = 建仓月末 t（与 ff6_alpha.py 同口径）。"""
    global _FF
    if _FF is None:
        ff_dates = pd.read_parquet(FF5, columns=["date"])["date"]
        me = ff_dates.groupby(ff_dates.dt.to_period("M")).max()
        rebal = pd.DatetimeIndex(me.values)
        rebal = rebal[rebal >= "1999-12-01"]
        _FF = forward_monthly_factors(FF5, rebal)
    return _FF


def ff_daily():
    return pd.read_parquet(FF5).set_index("date").sort_index()


# ---------------- 动量组合持仓（capacity/build_holdings 存下的原版等权持仓，列号对应 mech_cache 的 d.close.columns）
def core_holdings():
    C = pd.read_pickle(CAPC / "comp_core_ew.pkl")
    L = {t: (ix, w) for t, ix, w in C["longs"]}
    S = {t: (ix, w) for t, ix, w in C["shorts_full"]}
    return L, S, C


def nw(y, X=None, lags=4):
    import statsmodels.api as sm
    if X is None:
        df = y.dropna().to_frame("y")
        return sm.OLS(df["y"], np.ones((len(df), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    df = pd.concat([y.rename("y"), X], axis=1, sort=True).dropna()
    return sm.OLS(df["y"], sm.add_constant(df[X.columns])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def mech(name):
    return pd.read_pickle(Path("/tmp/ljf/"
                               "scratchpad/mech_cache") / f"{name}.pkl")


def portfolio_exposure(G, z, cols, L, S, months, columns):
    """动量组合（建仓时等权多空）在 t 时的 IPCA 因子暴露 b_t = w_t' Z_t Γ（K 维）。

    w：多头每只 +1/nL，空头每只 −1/nS（与同学买入持有组合的建仓权重相同）。
    Z_t：本目录面板在 t 的 z 值（面板 = 股票池内动量不缺失的全部股票，不看 t+1 收益）。
    持仓股不在面板里时：该股剔除、该侧其余股票权重重新归一（预先登记的规则），并记录覆盖率。
    返回 (DataFrame 暴露, DataFrame 覆盖率)。
    """
    zt = {t: g for t, g in z.groupby("t", sort=True)}
    rows, cov = {}, {}
    for t in months:
        if t not in L or t not in zt:
            continue
        g = zt[t]
        pos = pd.Series(np.arange(len(g)), index=g["permno"].to_numpy())
        Z = g[cols].to_numpy(float)
        b = np.zeros(G.shape[1]); cv = []
        for side, (ix, _w), sgn in (("L", L[t], 1.0), ("S", S[t], -1.0)):
            perm = columns[ix]
            hit = pos.reindex(perm).dropna().astype(int).to_numpy()
            cv.append(len(hit) / max(len(perm), 1))
            if len(hit):
                b += sgn * Z[hit].mean(0) @ G
        rows[t] = b
        cov[t] = dict(覆盖率_多头=cv[0], 覆盖率_空头=cv[1])
    E = pd.DataFrame(rows).T
    E.columns = [f"F{k+1}" for k in range(G.shape[1])]
    return E, pd.DataFrame(cov).T


def daily_ls_buyhold(L, S, months, ret, rebal):
    """月内买入持有等权多空的逐日收益（与 buyhold_core_monthly 同口径：缺失收益按 0 处理）。
    返回 {t: Series(日期 -> 多头日收益 − 空头日收益)}；逐日两腿收益之差按 t 时等权、随后漂移计算。"""
    rv = ret.to_numpy(np.float64)
    idx = ret.index
    rpos = {t: idx.get_loc(t) for t in rebal}
    out = {}
    rl = list(rebal)
    for t in months:
        if t not in L:
            continue
        k = rl.index(t)
        if k + 1 >= len(rl):
            continue
        a, b = rpos[t] + 1, rpos[rl[k + 1]] + 1
        legs = []
        for ix, _w in (L[t], S[t]):
            r = np.nan_to_num(rv[a:b][:, ix], nan=0.0)
            V = np.cumprod(1.0 + r, axis=0).mean(1)
            V0 = np.concatenate([[1.0], V[:-1]])
            legs.append(V / V0 - 1.0)
        out[t] = pd.Series(legs[0] - legs[1], index=idx[a:b])
    return out


def realized_beta(daily_ls, ffd, min_obs=15):
    """每个 t：持有月 (t, t+1] 内逐日多空收益对 FF 日度 mktrf 的 OLS 斜率。"""
    res = {}
    for t, s in daily_ls.items():
        x = ffd["mktrf"].reindex(s.index)
        ok = x.notna() & s.notna()
        if ok.sum() < min_obs:
            continue
        xv, yv = x[ok].to_numpy(), s[ok].to_numpy()
        res[t] = np.cov(xv, yv, ddof=1)[0, 1] / np.var(xv, ddof=1)
    return pd.Series(res)


def realized_beta_dimson(daily_ls, ffd, min_obs=15):
    """Dimson（1 阶）实现 beta：持有月内逐日多空收益对当日和前一交易日 mktrf 回归，两个斜率相加。"""
    import numpy.linalg as la
    m = ffd["mktrf"]
    m1 = m.shift(1)
    res = {}
    for t, s in daily_ls.items():
        X = np.column_stack([np.ones(len(s)), m.reindex(s.index).to_numpy(), m1.reindex(s.index).to_numpy()])
        y = s.to_numpy()
        ok = np.isfinite(X).all(1) & np.isfinite(y)
        if ok.sum() < min_obs:
            continue
        b = la.lstsq(X[ok], y[ok], rcond=None)[0]
        res[t] = b[1] + b[2]
    return pd.Series(res)


def hedge_futures_cost(beta, lev, mk, gross, fut_bp=1.0):
    """复刻 capacity：H = −β·lev；ΔH = H − 上月头寸按市场与组合收益漂移后的值；季度展期 2bp×|H|。"""
    H, dH = {}, {}
    prevH = 0.0
    for t in gross.dropna().index:
        h = -float(beta[t]) * float(lev[t])
        H[t] = h; dH[t] = h - prevH
        prevH = h * (1.0 + float(mk[t])) / (1.0 + float(gross[t])) if np.isfinite(mk.get(t, np.nan)) else h
    H = pd.Series(H); dH = pd.Series(dH)
    roll = pd.Series([(t.month % 3 == 2) for t in H.index], index=H.index).astype(float)
    return fut_bp * 1e-4 * (dH.abs() + 2 * roll * H.abs()), H, dH
