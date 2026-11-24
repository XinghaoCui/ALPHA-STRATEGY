"""各因子最佳频次实验（负责人「多路并行找各因子+IPCA最佳频次」）。

机制：价量信号(动量/隔夜反转)可按任意频率刷新→测M/SM/W；
      基本面信号(WQ40/净股权融资)月/季更→提频纯增成本→测M/Q(更慢省成本)。
各因子独立 LS 净夏普（含换手成本），全样本/近年/弱段。找各因子最优频次。
IPCA 为慢风险模型（月频组合），频次实验以信号因子为主。
用法：py exp_factor_freq.py
"""
from __future__ import annotations
import gc
from pathlib import Path
import numpy as np
import pandas as pd

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import _leg_to
from characteristics_alpha import _monthly_from_daily
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4
from overnight_smallcap_leg import rank_band
from exp_rebalance_freq import freq_dates, sh

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010
NQ = 10
FORM, SKIP = 252, 21


def leg_from_signal(d, sig_at, rebal):
    """sig_at(t)→信号向量；持有期日等权→月折算净收益。"""
    close = d.close; cols = close.columns.values
    rl = [t for t in rebal if t in close.index]
    rets, tos, dates = [], [], []
    prevL = prevS = None
    for k in range(len(rl) - 1):
        t = rl[k]; i = close.index.get_loc(t)
        sig = sig_at(t, i)
        if sig is None:
            prevL = prevS = None; continue
        u = d.univ.loc[t].values if t in d.univ.index else np.ones(len(cols), bool)
        idx = np.where(u & np.isfinite(sig))[0]
        if len(idx) < NQ * 5:
            prevL = prevS = None; continue
        sv = pd.Series(sig[idx], index=idx)
        q = pd.qcut(sv.rank(method="first"), NQ, labels=False).values
        L = cols[idx[q == NQ - 1]]; S = cols[idx[q == 0]]
        li = close.columns.get_indexer(L); si = close.columns.get_indexer(S)
        nxt = rl[k + 1]; j = close.index.get_loc(nxt)
        win = d.ret.values[i + 1:j + 1]
        if len(win) == 0:
            prevL = prevS = None; continue
        with np.errstate(invalid="ignore"):
            dl = np.nanmean(win[:, li], axis=1) - np.nanmean(win[:, si], axis=1)
        mret = float(np.nanprod(1.0 + dl) - 1.0)
        mh = max((nxt - t).days / 30.44, 0.1)   # P2-3：floor 0.25→0.1，周频真实≈0.23 不被截断
        nl, ns = set(L), set(S)
        to = (_leg_to(nl, prevL) + _leg_to(ns, prevS)) if prevL is not None else 0.0
        rets.append((1.0 + mret) ** (1.0 / mh) - 1.0); tos.append(to / mh); dates.append(t)
        prevL, prevS = nl, ns
    g = pd.Series(rets, index=pd.DatetimeIndex(dates))
    to = pd.Series(tos, index=pd.DatetimeIndex(dates))
    return g - 2 * C10 * to


def main():
    print("[1/2] 数据 + 信号 ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    cv = d.close.values
    # 动量信号（任意日刷新）
    def sig_mom(t, i):
        a, b = i - FORM, i - SKIP
        if a < 0:
            return None
        with np.errstate(invalid="ignore", divide="ignore"):
            return cv[b] / cv[a] - 1.0
    # 小盘隔夜反转（月信号，周频用最近月值）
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
    sigS_ff = sigS.reindex(d.close.index).ffill()
    def sig_small(t, i):
        return sigS_ff.loc[t].values if t in sigS_ff.index else None
    # WQ40 / 净股权融资（月/季信号）
    g4 = all_chars_alpha4(d); w40 = g4["wq_alpha40"].where(d.univ)
    g3 = all_chars_alpha3(d)
    neiss = (ES3["net_equity_iss"] * g3["net_equity_iss"]).where(d.univ)
    del g4, g3, on, on_m, onv; gc.collect()
    w40_ff = w40.reindex(d.close.index).ffill()
    neiss_ff = neiss.reindex(d.close.index).ffill()
    def sig_w40(t, i):
        return w40_ff.loc[t].values if t in w40_ff.index else None
    def sig_neiss(t, i):
        return neiss_ff.loc[t].values if t in neiss_ff.index else None

    me = d.rebal
    sm = freq_dates(d.close.index, "SM")
    wk = freq_dates(d.close.index, "W")
    qr = me[me.month % 3 == 0]
    factors = {
        "动量": (sig_mom, [("M", me), ("SM", sm), ("W", wk)]),
        "小盘隔夜": (sig_small, [("M", me), ("SM", sm), ("W", wk)]),
        "WQ40": (sig_w40, [("M", me), ("Q", qr)]),
        "净股权融资": (sig_neiss, [("M", me), ("Q", qr)]),
    }
    rows = []
    for fname, (sf, freqs) in factors.items():
        for flab, rebal in freqs:
            net = leg_from_signal(d, sf, rebal)
            for win, a, b in [("全样本", "2000-01-01", "2025-12-31"), ("近年2021+", "2021-01-01", "2025-12-31"),
                              ("弱段2016-20", "2016-01-01", "2020-12-31")]:
                rows.append(dict(因子=fname, 频率=flab, 窗=win, 净夏普=sh(net.loc[a:b])))
            print(f"  {fname} {flab} 完成", flush=True)
    tbl = pd.DataFrame(rows)
    tbl.to_csv(R / "exp_factor_freq.csv", index=False)
    print("[2/2] 各因子×频率 净夏普：", flush=True)
    piv = tbl.pivot_table(index=["因子", "频率"], columns="窗", values="净夏普")
    print(piv.round(4).to_string(), flush=True)
    print("已存 results/exp_factor_freq.csv", flush=True)


if __name__ == "__main__":
    main()