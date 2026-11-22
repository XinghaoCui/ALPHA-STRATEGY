"""路B：空头精确归因（负责人授权研究方向）。

① 波动匹配对照：多空核心 vs 多头+指数对冲，两者都 target-vol 缩放到同一事前波动（12%），可比。
② 空头逐名集中度：空头腿 P&L 按名聚合，top10% 名贡献占比 + 小盘/低价/高波（hard-to-borrow 代理）分组。
③ 对冲代理误差：mktrf 作指数代理，beta×{0.8,1.0,1.2} 敏感性 + 无对冲对照（代理误差量级）。
flat10bp。用法：py rerun_shortside_precise.py
"""
from __future__ import annotations
import gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import _leg_to
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from momentum_targetvol import build_ls, realized_vol
from portfolio_multifactor import zscore_frame, hedge_series
from portfolio_multifactor_strategy import build_intra_mom
from sota_additions import iv3_weights
from execution_capacity import ls_names2

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010
NQ = 10


def sh(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(12)) if len(x) > 2 and x.std() > 0 else float("nan")


def main():
    print("[1/3] 数据 + B2 核心 ...", flush=True)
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
    del ls_m, ls_i, ls_h, w3; gc.collect()
    monthlyB, changedB, dailyB = ls_names2(d, compB2, with_daily=True)
    mk, beta = hedge_series(monthlyB, d, args.beta_win)
    sigma = realized_vol(dailyB, monthlyB.index, args.window)
    lev = (args.target / sigma).clip(upper=args.cap).where(sigma.notna(), 1.0)
    toB = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in changedB], index=monthlyB.index)
    idx = monthlyB.index

    print("[2/3] ① 波动匹配对照 + ③ 代理误差 ...", flush=True)
    # 多头腿月收益（买入持有）+ 自身波动缩放
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    cols = d.close.columns.values
    long_m, short_names_list = [], []
    for k in range(len(d.rebal) - 1):
        s = compB2.iloc[k].values
        mask_k = d.univ.iloc[k].values & np.isfinite(s)
        idxk = np.where(mask_k)[0]
        if len(idxk) < NQ * 5:
            long_m.append(np.nan); short_names_list.append(None); continue
        sv = pd.Series(s[idxk], index=idxk)
        q = pd.qcut(sv.rank(method="first"), NQ, labels=False).values
        L = cols[idxk[q == NQ - 1]]; S = cols[idxk[q == 0]]
        li = d.close.columns.get_indexer(L)
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        win = d.ret.values[a:b]
        long_m.append(float(np.nanprod(1.0 + np.nanmean(win[:, li], axis=1)) - 1.0))
        short_names_list.append((d.rebal[k], list(S)))
    long_m = pd.Series(long_m, index=d.rebal[:len(long_m)]).reindex(idx)
    # 多头腿日频（用于波动缩放）：近似用 long_m 月收益构造日频代理→直接用月波动年化缩放
    sig_lo = long_m.rolling(12, min_periods=6).std() * np.sqrt(12)
    lev_lo = (args.target / sig_lo).clip(upper=args.cap).fillna(1.0)
    rows = []
    # 多空核心（基准）
    ls_gross = (monthlyB - beta * mk) * lev
    ls_net = ls_gross - 2 * C10 * toB * lev
    rows.append(dict(变体="多空核心(target-vol)", 净夏普=sh(ls_net), 净年化=float(ls_net.mean() * 12), 事前波动=float((sigma * lev).mean())))
    # 多头+指数对冲（波动匹配）
    lo_hedged = (long_m - beta * mk.reindex(idx)) * lev_lo
    lo_net = lo_hedged - 2 * C10 * toB * lev_lo
    rows.append(dict(变体="多头+指数对冲(波动匹配)", 净夏普=sh(lo_net), 净年化=float(lo_net.mean() * 12), 事前波动=float((sig_lo * lev_lo).mean())))
    # 代理误差：beta 敏感性
    for bm in [0.8, 1.0, 1.2]:
        g = (monthlyB - bm * beta * mk) * lev
        n = g - 2 * C10 * toB * lev
        rows.append(dict(变体=f"多空核心 beta×{bm}", 净夏普=sh(n), 净年化=float(n.mean() * 12), 事前波动=np.nan))
    # 无对冲
    g_nh = monthlyB * lev
    n_nh = g_nh - 2 * C10 * toB * lev
    rows.append(dict(变体="多空核心 无对冲", 净夏普=sh(n_nh), 净年化=float(n_nh.mean() * 12), 事前波动=np.nan))
    comp = pd.DataFrame(rows)
    comp.to_csv(R / "shortside_precise.csv", index=False)
    print(comp.round(4).to_string(index=False), flush=True)

    print("[3/3] ② 空头逐名集中度 ...", flush=True)
    # 空头腿逐名 P&L：每个空头名在持有月的收益（做空→−ret）
    short_pnl = {}
    mcap_at = {}
    for item in short_names_list:
        if item is None:
            continue
        t, S = item
        k = d.rebal.get_loc(t)
        if k + 1 >= len(d.rebal):
            continue
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        win = d.ret.values[a:b]
        for nm in S:
            ci = d.close.columns.get_loc(nm)
            r = np.nanprod(1.0 + win[:, ci]) - 1.0
            if np.isfinite(r):
                short_pnl[nm] = short_pnl.get(nm, 0.0) + (-r) / len(S)   # 空头贡献（等权）
                mcap_at[nm] = float(d.mcap.loc[t].get(nm, np.nan))
    sp = pd.Series(short_pnl).sort_values(ascending=False)
    total = sp.sum()
    top10pct = sp.head(max(1, int(len(sp) * 0.1))).sum() / total if total != 0 else np.nan
    top1pct = sp.head(max(1, int(len(sp) * 0.01))).sum() / total if total != 0 else np.nan
    # hard-to-borrow 代理：小盘（mcap 最低 quartile）空头贡献占比
    mc = pd.Series(mcap_at)
    small_mask = mc <= mc.quantile(0.25)
    small_contrib = sp[small_mask.reindex(sp.index).fillna(False)].sum() / total if total != 0 else np.nan
    conc = dict(空头名数=len(sp), 空头总贡献=float(total), top10pct名占比=float(top10pct),
                top1pct名占比=float(top1pct), 小盘25pct名贡献占比=float(small_contrib))
    pd.Series(conc).to_csv(R / "shortside_concentration.csv")
    print("空头逐名集中度:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in conc.items()}, flush=True)
    print("已存 results/shortside_precise.csv / shortside_concentration.csv", flush=True)


if __name__ == "__main__":
    main()