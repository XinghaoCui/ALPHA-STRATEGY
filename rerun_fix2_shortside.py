"""Fix2 持仓消融 + 四组旗舰 + 空头借券费敏感性（提示词 Phase 2/3/5·3，并行路2）。

Fix2：核心收益日频等权(旧) vs 月内买入持有(修正a)，overlay 杠杆保持不变以隔离收益口径效应。
四组旗舰：选股(旧/pit) × 持仓(日等权/买入持有)，56/24/20，flat10bp。
空头：多空核心 vs 多头+指数对冲（波动匹配），借券费 {0,50,100,200bp/年} 敏感性 + 盈亏平衡。
用法：py rerun_fix2_shortside.py  （重活，后台）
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
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4
from momentum_targetvol import build_ls, realized_vol
from portfolio_multifactor import zscore_frame, hedge_series
from portfolio_multifactor_strategy import build_intra_mom
from overnight_smallcap_leg import rank_band
from sota_additions import iv3_weights
from execution_capacity import ls_names2, core_overlay

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010
NQ = 10


def sharpe(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(12)) if len(x) > 2 and x.std() > 0 else float("nan")


def buyhold_core_monthly(d, sig):
    """月内买入持有 EW 核心毛收益（股数固定权重漂移）+ 名替换换手。选股同 ls_names2（≤t）。"""
    rv = d.ret.values
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    cols = d.close.columns.values
    vals, tos, dates = [], [], []
    prevL = prevS = None
    for k in range(len(d.rebal) - 1):
        s = sig.iloc[k].values
        mask_k = d.univ.iloc[k].values & np.isfinite(s)
        idx = np.where(mask_k)[0]
        if len(idx) < NQ * 5:
            prevL = prevS = None
            continue
        sv = pd.Series(s[idx], index=idx)
        q = pd.qcut(sv.rank(method="first"), NQ, labels=False).values
        L = cols[idx[q == NQ - 1]]; S = cols[idx[q == 0]]
        li = d.close.columns.get_indexer(L); si = d.close.columns.get_indexer(S)
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        win = rv[a:b]
        lh = np.nanprod(1.0 + win[:, li], axis=0) - 1.0   # 逐名月复合
        sh = np.nanprod(1.0 + win[:, si], axis=0) - 1.0
        vals.append(float(np.nanmean(lh) - np.nanmean(sh)))
        nl, ns = set(L), set(S)
        tos.append(_leg_to(nl, prevL) + _leg_to(ns, prevS) if prevL is not None else 0.0)
        dates.append(d.rebal[k])
        prevL, prevS = nl, ns
    return pd.Series(vals, index=pd.DatetimeIndex(dates)), pd.Series(tos, index=pd.DatetimeIndex(dates))


def main():
    print("[1/3] 数据 + B2 核心 + 两腿 ...", flush=True)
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
    del g4, on, on_m, on_mom, onv, opv, fo_arr, ls_m, ls_i, ls_h, w3; gc.collect()

    print("[2/3] Fix2 核心消融 + 四组旗舰 ...", flush=True)
    monthlyB, changedB, dailyB = ls_names2(d, compB2, with_daily=True)
    coreB2_ew, levB = core_overlay(dailyB, monthlyB, d, args)   # 旧：日等权
    bh_monthly, bh_to = buyhold_core_monthly(d, compB2)          # 修正：买入持有
    # 买入持有 overlay：用买入持有月收益的日频近似波动（保持 lev 口径可比，用 dailyB 的 lev）
    coreB2_bh = (bh_monthly - 0.0) * levB.reindex(bh_monthly.index).fillna(1.0)
    # 对冲：买入持有核心 beta 对冲（用 hedge_series on bh_monthly）
    mk, beta_bh = hedge_series(bh_monthly, d, args.beta_win)
    coreB2_bh = (bh_monthly - beta_bh * mk) * levB.reindex(bh_monthly.index).fillna(1.0)
    toB_ew = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in changedB], index=monthlyB.index)
    idx = coreB2_ew.dropna().index
    def al(x):
        return pd.Series(x).reindex(idx)
    coreB2_ew_net = coreB2_ew - 2 * C10 * al(toB_ew).fillna(0) * al(levB).fillna(1)
    coreB2_bh_net = coreB2_bh.reindex(idx) - 2 * C10 * al(bh_to).fillna(0) * al(levB).fillna(1)
    # 两腿旧/pit
    resS_o = ls_names2(d, sigS, stock_monthly=fwd_open)
    resW_o = ls_names2(d, w40, stock_monthly=fwd40)
    resS_p = ls_names2(d, sigS, stock_monthly=fwd_open, pit_selection=True, fallback_monthly=fwd40)
    resW_p = ls_names2(d, w40, stock_monthly=fwd40, pit_selection=True, fallback_monthly=fwd40)
    def leg_net(res):
        g = res[0]
        t = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in res[1]], index=g.index)
        return (g - 2 * C10 * t).reindex(idx)
    gS_o, gW_o = leg_net(resS_o), leg_net(resW_o)
    gS_p, gW_p = leg_net(resS_p), leg_net(resW_p)
    rows = []
    for sel, gS, gW in [("旧选股", gS_o, gW_o), ("pit选股", gS_p, gW_p)]:
        for hold, core in [("日等权", coreB2_ew_net), ("买入持有", coreB2_bh_net)]:
            flag = 0.56 * core + 0.24 * gS + 0.20 * gW
            rows.append(dict(选股=sel, 持仓=hold, 旗舰净夏普=sharpe(flag), 核心净夏普=sharpe(core)))
    four = pd.DataFrame(rows)
    four.to_csv(R / "exp_four_group.csv", index=False)
    print(four.round(4).to_string(index=False), flush=True)
    print(f"  Fix2 核心单独：日等权净 {sharpe(coreB2_ew_net):.4f} → 买入持有净 {sharpe(coreB2_bh_net):.4f}", flush=True)

    print("[3/3] 空头借券费敏感性 ...", flush=True)
    # 多空核心 gross（含overlay）；空头借券费按空头腿名义年化扣
    # 借券费敏感性：核心净 − 借券费×空头权重（空头腿≈核心一半名义，lev缩放）
    base_net = coreB2_ew_net
    rowsC = []
    for fee_bp in [0, 50, 100, 200]:
        # 空头腿年化借券费 = fee_bp×1e-4 × 空头名义占比(≈0.5×lev)；按月扣
        drag = fee_bp * 1e-4 * 0.5 * al(levB).fillna(1) / 12
        s = base_net - drag
        rowsC.append(dict(借券费bp年=fee_bp, 核心净夏普=sharpe(s), 净年化=float(s.mean() * 12)))
    # 盈亏平衡借券费：使核心净夏普=多头+指数对冲净夏普 的 fee
    # 多头+指数对冲（波动匹配）：用核心多头腿
    long_only = []
    cols = d.close.columns.values
    for k in range(len(d.rebal) - 1):
        s = compB2.iloc[k].values
        mask_k = d.univ.iloc[k].values & np.isfinite(s)
        idxk = np.where(mask_k)[0]
        if len(idxk) < NQ * 5:
            long_only.append(np.nan); continue
        sv = pd.Series(s[idxk], index=idxk)
        q = pd.qcut(sv.rank(method="first"), NQ, labels=False).values
        L = cols[idxk[q == NQ - 1]]
        li = d.close.columns.get_indexer(L)
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        win = d.ret.values[a:b]
        long_only.append(float(np.nanprod(1.0 + np.nanmean(win[:, li], axis=1)) - 1.0))
    long_only = pd.Series(long_only, index=d.rebal[:len(long_only)]).reindex(monthlyB.index)
    mk2, beta2 = hedge_series(monthlyB, d, args.beta_win)
    lev_lo = (args.target / long_only.rolling(126, min_periods=60).std()).clip(upper=args.cap).reindex(monthlyB.index).fillna(1.0)
    long_hedged = ((long_only - beta2 * mk2.reindex(monthlyB.index)) * lev_lo).reindex(idx)
    long_net = long_hedged - 2 * C10 * al(toB_ew).fillna(0) * al(lev_lo).fillna(1)
    rowsC.append(dict(借券费bp年="多头+指数对冲", 核心净夏普=sharpe(long_net), 净年化=float(long_net.mean() * 12)))
    # 盈亏平衡：base_net 夏普随 fee 线性下降，求 = long_net 夏普的 fee
    sh0 = sharpe(base_net); shL = sharpe(long_net)
    # 数值求解
    be = np.nan
    for fee in np.arange(0, 600, 5):
        drag = fee * 1e-4 * 0.5 * al(levB).fillna(1) / 12
        if sharpe(base_net - drag) <= shL:
            be = fee; break
    pd.DataFrame(rowsC).to_csv(R / "exp_short_borrow.csv", index=False)
    print(pd.DataFrame(rowsC).round(4).to_string(index=False), flush=True)
    print(f"  盈亏平衡借券费（核心净夏普降到多头+对冲水平）≈ {be} bp/年", flush=True)
    print("已存 results/exp_four_group.csv / exp_short_borrow.csv", flush=True)


if __name__ == "__main__":
    main()