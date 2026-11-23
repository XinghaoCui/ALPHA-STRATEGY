"""异频组合实验（负责人「不同因子不同调仓频率」）。

各腿按信号衰减定频率：核心动量月频(稳健)、小盘隔夜反转(快信号)测月/周、WQ40季频(已实证优)。
各腿净收益对齐共同月历按资本权重混合，对比全月频基线。净效果=慢腿省成本vs快腿增成本。
用法：py exp_hetero_freq.py
"""
from __future__ import annotations
import gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import forward_returns, _leg_to
from characteristics_alpha import _monthly_from_daily
from characteristics_alpha4 import all_chars_alpha4
from momentum_targetvol import build_ls, realized_vol
from portfolio_multifactor import zscore_frame, hedge_series
from portfolio_multifactor_strategy import build_intra_mom
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from overnight_smallcap_leg import rank_band
from sota_additions import iv3_weights
from execution_capacity import ls_names2
from rerun_fix2_shortside import buyhold_core_monthly
from exp_rebalance_freq import freq_dates, sh

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010
NQ = 10


def leg_freq(d, sig_func, rebal, fwd_open=None):
    """通用腿：sig_func(i,close,univ,t)→信号向量；持有期日等权→月折算净收益。"""
    close = d.close; cv = close.values; cols = close.columns.values
    rl = [t for t in rebal if t in close.index]
    rets, tos, dates = [], [], []
    prevL = prevS = None
    for k in range(len(rl) - 1):
        t = rl[k]; i = close.index.get_loc(t)
        sig = sig_func(i, cv, d.univ, t)
        if sig is None:
            prevL = prevS = None; continue
        u = d.univ.loc[t].values if t in d.univ.index else np.ones(len(cols), bool)
        mask = u & np.isfinite(sig)
        idx = np.where(mask)[0]
        if len(idx) < NQ * 5:
            prevL = prevS = None; continue
        sv = pd.Series(sig[idx], index=idx)
        q = pd.qcut(sv.rank(method="first"), NQ, labels=False).values
        L = cols[idx[q == NQ - 1]]; S = cols[idx[q == 0]]
        li = close.columns.get_indexer(L); si = close.columns.get_indexer(S)
        nxt = rl[k + 1]; j = close.index.get_loc(nxt)
        # 持有期收益一律按实际持有期日收益复利（任意频率正确；旧fwd分支用1月收益÷月数致季频低估，已修）
        win = d.ret.values[i + 1:j + 1]
        if len(win) == 0:
            prevL = prevS = None; continue
        with np.errstate(invalid="ignore"):
            dl = np.nanmean(win[:, li], axis=1) - np.nanmean(win[:, si], axis=1)
        mret = float(np.nanprod(1.0 + dl) - 1.0)
        months_held = max((nxt - t).days / 30.44, 0.25)
        mret_m = (1.0 + mret) ** (1.0 / months_held) - 1.0
        nl, ns = set(L), set(S)
        to = (_leg_to(nl, prevL) + _leg_to(ns, prevS)) if prevL is not None else 0.0
        rets.append(mret_m); tos.append(to / months_held); dates.append(t)
        prevL, prevS = nl, ns
    g = pd.Series(rets, index=pd.DatetimeIndex(dates))
    to = pd.Series(tos, index=pd.DatetimeIndex(dates))
    return g - 2 * C10 * to


def to_monthly(net, rebal_me):
    """频率净收益(月折算)对齐到月末日历（取每月最后值近似）。"""
    s = net.copy()
    s.index = pd.DatetimeIndex(s.index)
    return s.groupby([s.index.year, s.index.month]).last().reindex(
        pd.MultiIndex.from_arrays([rebal_me.year, rebal_me.month])).values


def main():
    print("[1/2] 数据 + 信号 ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    args = SimpleNamespace(window=126, cap=1.5, target=0.12, beta_win=36)
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    fos = pd.read_csv(R / "flagship_opt_series_u3000.csv", index_col=0, parse_dates=True)
    wm_iv = fos["wm_iv"]; del fos; gc.collect()
    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    del g3; gc.collect()
    _, ls_m, _ = build_ls(d, zm); _, ls_i, _ = build_ls(d, zi); _, ls_h, _ = build_ls(d, zh52)
    w3 = iv3_weights({"m": ls_m, "i": ls_i, "h": ls_h}, 36, 0.6)
    compB2 = zm.mul(w3["m"], axis=0) + zi.fillna(0).mul(w3["i"], axis=0) + zh52.fillna(0).mul(w3["h"], axis=0)
    # 小盘信号 + fwd_open
    with np.errstate(divide="ignore", invalid="ignore"):
        on = op / d.close.shift(1) - 1.0
    on_m = _monthly_from_daily(d, on); onv = on_m.values
    on_mom = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j in range(len(d.rebal)):
        if j < 13:
            continue
        block = onv[j - 12:j]; cnt = (~np.isnan(block)).sum(0)
        cum = np.nanprod(1.0 + block, axis=0) - 1.0; cum[cnt < 8] = np.nan
        on_mom.iloc[j] = np.where(d.univ.iloc[j].values, cum, np.nan)
    band = rank_band(d, d.rebal, 1000, 3000, top=3000)
    sigS = (-on_mom).where(band)
    rpos = [d.close.index.get_loc(t) for t in d.rebal]; opv = op.values
    fo_arr = np.full((len(d.rebal), opv.shape[1]), np.nan, dtype=np.float32)
    for k in range(len(d.rebal) - 1):
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        if b >= opv.shape[0]:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            fo_arr[k] = opv[b] / opv[a] - 1.0
    fwd_open = pd.DataFrame(fo_arr, index=d.rebal, columns=d.close.columns)
    g4 = all_chars_alpha4(d); w40 = g4["wq_alpha40"].where(d.univ)
    fwd40 = forward_returns(d)
    del g4, on, on_m, on_mom, onv, opv, fo_arr, ls_m, ls_i, ls_h; gc.collect()
    # 核心月频（买入持有+对冲）
    bh_monthly, bh_to = buyhold_core_monthly(d, compB2)
    mk, beta = hedge_series(bh_monthly, d, args.beta_win)
    _, _, dailyB = ls_names2(d, compB2, with_daily=True)
    sigma = realized_vol(dailyB, bh_monthly.index, args.window)
    lev = (args.target / sigma).clip(upper=args.cap).where(sigma.notna(), 1.0)
    coreM = (bh_monthly - beta * mk) * lev - 2 * C10 * bh_to.reindex(bh_monthly.index).fillna(0) * lev
    # 小盘月频/周频
    me = d.rebal
    wk = freq_dates(d.close.index, "W")
    def sig_small(i, cv, univ, t):
        return sigS.loc[t].values if t in sigS.index else None
    # 小盘周频需周频信号——用月频信号在周频日取最近（信号月更，周频只调仓）
    smallM = leg_freq(d, sig_small, me, fwd_open)
    # WQ40 月频/季频
    def sig_w40(i, cv, univ, t):
        return w40.loc[t].values if t in w40.index else None
    w40M = leg_freq(d, sig_w40, me, fwd40)
    qrebal = me[me.month % 3 == 0]
    w40Q = leg_freq(d, sig_w40, qrebal, fwd40)
    idx = coreM.dropna().index
    def al(x):
        return pd.Series(x).reindex(idx)
    cb = al(coreM); sM = al(smallM); wM = al(w40M); wQ = al(w40Q)
    base = 0.56 * cb + 0.24 * sM + 0.20 * wM
    wq_q = 0.56 * cb + 0.24 * sM + 0.20 * wQ
    rows = []
    for nm, s in [("全月频基线", base), ("WQ40季频", wq_q)]:
        for win, a, b in [("全样本", "2000-01-01", "2025-12-31"), ("近年2021+", "2021-01-01", "2025-12-31"),
                          ("弱段2016-20", "2016-01-01", "2020-12-31")]:
            rows.append(dict(组合=nm, 窗=win, 净夏普=sh(s.loc[a:b])))
    tbl = pd.DataFrame(rows)
    tbl.to_csv(R / "exp_hetero_freq.csv", index=False)
    print("[2/2] 结果：", flush=True)
    print(tbl.round(4).to_string(index=False), flush=True)
    print("已存 results/exp_hetero_freq.csv", flush=True)


if __name__ == "__main__":
    main()