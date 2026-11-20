"""T0 量价因子构造（只用本地 CRSP + FF + 免费 PS 序列，零 WRDS 下载）。

因子：
  raw_momentum        12-1 价格动量（基准）
  residual_momentum   Blitz-Huij-Martens(2011) 残差动量日频改编：
                      用较长窗(756天≈36月)估 FF3 beta，再在形成期(252天跳21天≈11月)
                      算残差，残差均值/标准差。beta 窗与残差窗必须分离——否则含截距
                      OLS 残差在估计窗内均值恒为 0，信号会被机械清零。
  comomentum          Lou-Polk(RFS 2022) 动量拥挤度（时间序列，每月一个市场级数）：
                      winner(动量前10%) FF3 残差的两两平均相关，组合方差恒等式 O(N)。
  ps_liquidity_beta   个股对 Pástor-Stambaugh(2003) 流动性创新序列的 beta（月频滚动回归，
                      含市场因子）。高 beta=高流动性风险→高预期收益。PS 序列用预计算
                      （Pástor 官网免费 1962–2025），避免自行复刻聚合/正交化出错。

严防前视：t 日信号只用 ≤ t-21 的数据；universe 用滞后市值 mvel1；PS beta 用 ≤ t 的月收益。
截面因子返回 (rebal × permno) DataFrame，非 universe 处 NaN。
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import load_crsp, load_ff

warnings.filterwarnings("ignore", category=RuntimeWarning)

TOP_UNIV = 1000
MIN_PRICE = 5.0
PS_PATH = Path(__file__).resolve().parent / "Data" / "ps_liquidity_1962_2025.txt"


def _month_ends(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby([s.index.year, s.index.month]).max().values)


@dataclass
class FactorData:
    close: pd.DataFrame
    ret: pd.DataFrame
    mcap: pd.DataFrame
    dollarvol: pd.DataFrame
    ff: pd.DataFrame
    rebal: pd.DatetimeIndex
    univ: pd.DataFrame


def prepare(start=None, end=None, top_univ: int = TOP_UNIV,
            min_price: float = MIN_PRICE) -> FactorData:
    cols = ["permno", "date", "adjclose", "tot_ret", "mvel1", "exchcd", "vol", "prc"]
    df = load_crsp(columns=cols, start=start, end=end, float32=True)
    df = df[df["exchcd"].isin([1, 2, 3])]
    close = df.pivot(index="date", columns="permno", values="adjclose").sort_index()
    # 原始收盘价（负值=买卖中点，取绝对值）。资格过滤必须用原始价：adjclose 含
    # 未来拆股/分红调整因子，用其做价格门槛会引入前视（审计 P1-M 修复）。
    prc = df.pivot(index="date", columns="permno", values="prc").sort_index()
    ret = df.pivot(index="date", columns="permno", values="tot_ret").sort_index()
    mcap = df.pivot(index="date", columns="permno", values="mvel1").sort_index()
    df = df.assign(dollarvol=df["prc"].abs() * df["vol"])
    dollarvol = df.pivot(index="date", columns="permno", values="dollarvol").sort_index()
    del df

    ff = load_ff(start, end).set_index("date").reindex(close.index)
    rebal = _month_ends(close.index)

    univ = pd.DataFrame(False, index=rebal, columns=close.columns)
    for t in rebal:
        c = close.loc[t]
        p = prc.loc[t].abs()                 # 原始价门槛（无前视）
        m = mcap.loc[t]
        elig = (p >= min_price) & c.notna() & m.notna()
        ranks = m.where(elig).rank(ascending=False, method="first")
        univ.loc[t] = elig & (ranks <= top_univ)
    del prc

    return FactorData(close, ret, mcap, dollarvol, ff, rebal, univ)


def _ols_beta(Y: np.ndarray, X: np.ndarray, min_obs: int):
    """逐股 OLS（向量化，NaN 掩码）。Y: T×N, X: T×K(含截距, 须无 NaN)。
    返回 beta(N×K, 不足观测处 NaN) 与 ok 掩码。"""
    M = ~np.isnan(Y)
    Mf = M.astype(np.float64)
    Y0 = np.where(M, Y, 0.0)
    cnt = Mf.sum(0)
    K = X.shape[1]
    XtX = np.einsum("tk,tn,tl->nkl", X, Mf, X, optimize=True) + 1e-8 * np.eye(K)
    XtY = np.einsum("tk,tn,tn->nk", X, Mf, Y0, optimize=True)
    ok = cnt >= min_obs
    beta = np.full((Y.shape[1], K), np.nan)
    if ok.any():
        beta[ok] = np.linalg.solve(XtX[ok], XtY[ok][..., None])[..., 0]
    return beta, ok


def _formation_resid(Yf, Xf, beta, min_obs):
    """用预先估好的 beta 在形成期算残差均值/标准差（形成期⊊beta窗，均值非零）。
    形成期有效观测 < min_obs 的股票信号置 NaN（审计 P1-O：旧版 min_obs 为死参数，
    长停复牌/月频稀疏股以极高噪声 mean/std 进入十分位与 IC）。"""
    E = Yf - Xf @ beta.T
    E = np.where(np.isnan(Yf), np.nan, E)   # 保留形成期缺失；beta 不足者已为 NaN
    cnt_form = (~np.isnan(E)).sum(0)
    mean = np.nanmean(E, axis=0)
    std = np.nanstd(E, axis=0, ddof=Xf.shape[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = mean / std
    r[std <= 0] = np.nan
    r[cnt_form < min_obs] = np.nan
    return r


def raw_momentum(d: FactorData, form: int = 252, skip: int = 21) -> pd.DataFrame:
    sig = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    cv = d.close.values
    for ri, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        if i < form:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            m = cv[i - skip] / cv[i - form] - 1.0
        sig.iloc[ri] = np.where(d.univ.iloc[ri].values, m, np.nan)
    return sig


def short_term_reversal(d: FactorData, lookback: int = 21) -> pd.DataFrame:
    """过去 lookback 天收益（含最近月）。预期负 IC：高近期收益→低未来收益。
    用作流水线 sanity check——反转是最稳健的异象之一。"""
    sig = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    cv = d.close.values
    for ri, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        if i < lookback:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            r = cv[i] / cv[i - lookback] - 1.0
        sig.iloc[ri] = np.where(d.univ.iloc[ri].values, r, np.nan)
    return sig


def residual_momentum(d: FactorData, form: int = 252, skip: int = 21,
                      beta_win: int = 756, min_obs: int = 150,
                      min_obs_beta: int = 400) -> pd.DataFrame:
    sig = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    rf = d.ff["rf"].values
    fac = d.ff[["mktrf", "smb", "hml"]].values
    rv = d.ret.values
    for ri, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        if i < beta_win:
            continue
        cidx = np.where(d.univ.iloc[ri].values)[0]
        if len(cidx) < 10:
            continue
        bsl = slice(i - beta_win, i - skip)        # beta 估计窗（长）
        fsl = slice(i - form, i - skip)            # 残差形成窗（短，⊊ beta 窗）
        Yb = rv[bsl][:, cidx] - rf[bsl, None]
        Xb = np.column_stack([np.ones(bsl.stop - bsl.start), fac[bsl]])
        beta, ok = _ols_beta(Yb, Xb, min_obs_beta)
        Yf = rv[fsl][:, cidx] - rf[fsl, None]
        Xf = np.column_stack([np.ones(fsl.stop - fsl.start), fac[fsl]])
        rm = _formation_resid(Yf, Xf, beta, min_obs)
        rm[~ok] = np.nan
        sig.iloc[ri, cidx] = rm
    return sig


def _monthly_factors(d: FactorData) -> dict:
    """月频复利 FF 因子（对齐 rebal）：mktrf/smb/hml/rf。"""
    rpos = [d.ret.index.get_loc(t) for t in d.rebal]
    out = {}
    for col in ["mktrf", "smb", "hml", "rf"]:
        v = d.ff[col].values
        out[col] = np.array([
            np.nanprod(1.0 + v[(rpos[k - 1] + 1 if k > 0 else 0):rpos[k] + 1]) - 1.0
            for k in range(len(d.rebal))
        ])
    return out


def residual_momentum_monthly(d: FactorData, beta_win: int = 36, form: int = 11,
                              min_obs_beta: int = 24, min_obs: int = 8) -> pd.DataFrame:
    """Blitz-Huij-Martens(2011) 月频原版：36 月估 FF3 beta，t-12…t-2 共 11 月残差，
    残差均值/标准差。月频残差比日频噪声低，是文献标准做法。"""
    mret, mmkt, mrf = _monthly(d)
    mf = _monthly_factors(d)
    excess = mret.sub(mrf, axis=0).values
    X_full = np.column_stack([np.ones(len(d.rebal)), mf["mktrf"], mf["smb"], mf["hml"]])
    sig = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j, t in enumerate(d.rebal):
        fe = j - 2                       # 形成期止于 t-2（跳过最近月）
        fs = fe - form + 1               # 形成期起 t-12
        bs = fe - beta_win + 1           # beta 窗起 t-37
        if bs < 0:
            continue
        cidx = np.where(d.univ.iloc[j].values)[0]
        if len(cidx) < 10:
            continue
        Yb = excess[bs:fe + 1][:, cidx]
        beta, ok = _ols_beta(Yb, X_full[bs:fe + 1], min_obs_beta)
        Yf = excess[fs:fe + 1][:, cidx]
        rm = _formation_resid(Yf, X_full[fs:fe + 1], beta, min_obs)
        rm[~ok] = np.nan
        sig.iloc[j, cidx] = rm
    return sig


def comomentum(d: FactorData, form: int = 252, skip: int = 21, beta_win: int = 756,
               win_pct: float = 0.10, min_obs: int = 150) -> pd.Series:
    mom = raw_momentum(d, form, skip)
    rf = d.ff["rf"].values
    fac = d.ff[["mktrf", "smb", "hml"]].values
    rv = d.ret.values
    out = {}
    for ri, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        if i < beta_win:
            continue
        m = mom.iloc[ri].dropna()
        if len(m) < 50:
            continue
        winners = m[m >= m.quantile(1 - win_pct)].index
        cidx = d.close.columns.get_indexer(winners)
        bsl = slice(i - beta_win, i - skip)
        fsl = slice(i - form, i - skip)
        Yb = rv[bsl][:, cidx] - rf[bsl, None]
        Xb = np.column_stack([np.ones(bsl.stop - bsl.start), fac[bsl]])
        beta, ok = _ols_beta(Yb, Xb, min_obs)
        Yf = rv[fsl][:, cidx] - rf[fsl, None]
        Xf = np.column_stack([np.ones(fsl.stop - fsl.start), fac[fsl]])
        E = Yf - Xf @ beta.T
        E = np.where(np.isnan(Yf), np.nan, E)
        E[:, ~ok] = np.nan
        good = (~np.isnan(E)).sum(0) >= min_obs
        E = E[:, good]
        N = E.shape[1]
        if N < 20:
            continue
        port = np.nanmean(E, axis=1)
        var_p = np.nanvar(port, ddof=1)
        mv = np.nanmean(np.nanvar(E, axis=0, ddof=1))
        if not np.isfinite(mv) or mv <= 0:
            continue
        out[t] = (N * var_p - mv) / ((N - 1) * mv)
    return pd.Series(out, name="comomentum")


def load_ps(path: Path = PS_PATH) -> pd.DataFrame:
    """Pástor-Stambaugh 月频流动性：agg(水平)/innov(创新,eq8)/traded(LIQ_V)。-99=缺失。"""
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        p = line.split()
        if len(p) < 4 or not p[0].isdigit() or len(p[0]) != 6:
            continue
        dt = pd.Timestamp(year=int(p[0][:4]), month=int(p[0][4:6]), day=1) + pd.offsets.MonthEnd(0)
        rows.append((dt, float(p[1]), float(p[2]), float(p[3])))
    df = pd.DataFrame(rows, columns=["date", "agg", "innov", "traded"]).set_index("date")
    return df.replace(-99.0, np.nan)


def ps_aligned(d: FactorData) -> pd.Series:
    """把 PS 月频创新序列按年月对齐到 CRSP 调仓日。"""
    ps = load_ps()["innov"]
    ps.index = ps.index.to_period("M")
    return pd.Series(ps.reindex(d.rebal.to_period("M")).values, index=d.rebal, name="ps_innov")


def _monthly(d: FactorData):
    """月频复利收益（对齐 rebal）：个股 tot_ret、市场 mktrf、无风险 rf。"""
    rv = d.ret.values
    mk = d.ff["mktrf"].values
    rf = d.ff["rf"].values
    rpos = [d.ret.index.get_loc(t) for t in d.rebal]
    mret = pd.DataFrame(np.nan, index=d.rebal, columns=d.ret.columns)
    mmkt = pd.Series(np.nan, index=d.rebal)
    mrf = pd.Series(np.nan, index=d.rebal)
    for k in range(len(d.rebal)):
        a = rpos[k - 1] + 1 if k > 0 else 0
        b = rpos[k] + 1
        seg = rv[a:b]
        mr = np.nanprod(1.0 + seg, axis=0) - 1.0
        # R2-A-P2-5 修复：全 NaN 月 nanprod=1 → mret=0，会掩蔽月频 min_obs 闸门
        # （退市股 13 个空月被当作 0 收益进入残差动量，实测 −10.34 有限值）。
        # 与 factor_eval.forward_returns 的 cnt==0 守卫同口径。
        mr[np.isnan(seg).all(axis=0)] = np.nan
        mret.iloc[k] = mr
        mmkt.iloc[k] = np.nanprod(1.0 + mk[a:b]) - 1.0
        mrf.iloc[k] = np.nanprod(1.0 + rf[a:b]) - 1.0
    return mret, mmkt, mrf


def ps_liquidity_beta(d: FactorData, lookback: int = 60, min_obs: int = 36) -> pd.DataFrame:
    """个股对 PS 流动性创新的 beta（滚动 lookback 月，含市场因子+截距）。"""
    mret, mmkt, mrf = _monthly(d)
    ps = ps_aligned(d)
    excess = mret.sub(mrf, axis=0).values
    mktv = mmkt.values
    psv = ps.values
    sig = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j, t in enumerate(d.rebal):
        if j < lookback - 1:
            continue
        sl = slice(j - lookback + 1, j + 1)
        cidx = np.where(d.univ.iloc[j].values)[0]
        if len(cidx) < 10:
            continue
        Y = excess[sl][:, cidx]
        X = np.column_stack([np.ones(lookback), mktv[sl], psv[sl]])
        if np.isnan(X).any():
            continue
        beta, ok = _ols_beta(Y, X, min_obs)
        b = beta[:, 2]                       # PS 创新项系数
        b[~ok] = np.nan
        sig.iloc[j, cidx] = b
    return sig