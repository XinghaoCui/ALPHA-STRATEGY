# -*- coding: utf-8 -*-
"""路径C：IndRetBig 行业领先效应逐股复现（Hou 2007 RFS，lead-lag）。

原文定义：IndRetBig = 同一 Fama-French 48 行业内市值前30%大公司的平均月收益（等权）。
异象组合是被排除的小公司（后70%）：大公司先反应信息，小公司跟随 → 大公司上月行业收益
预测小公司下月收益。Sign +1，等权，月频。

本复现用 as-of SIC2 行业（数据无 FF48 映射，SIC2≈60 组近似 FF48，单列此近似）。
大公司=行业内市值前30%（事前 mcap）；信号=大公司上月等权收益（滞后1月，PIT）；
目标=小公司（后70%）下月收益。检验 IC / 十分位多空 / 对照（普通行业动量、市场残差）/
滞后1 vs 2月敏感性。先复现信号本身，单列发布方代理证据。
用法：py -3.14 -B results/market_outperformance_20261127/path_c.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from benchmark import cagr, sharpe_excess, mdd, COST, WIN_A, WIN_B
from research_panel import build


def industry_big_small(panel):
    """逐月按 as-of 行业划分大/小公司（市值前30%为大）。返回 big_mask, small_mask（rebal×permno bool）。"""
    mc = panel.mcap; ind = panel.ind; univ = panel.univ
    big = pd.DataFrame(False, index=ind.index, columns=ind.columns)
    small = pd.DataFrame(False, index=ind.index, columns=ind.columns)
    for t in ind.index:
        g = ind.loc[t]; m = mc.loc[t]; u = univ.loc[t]
        mask = g.notna() & m.notna() & u
        if mask.sum() < 30:
            continue
        gv = g[mask]; mv = m[mask]
        for industry in gv.unique():
            mem = gv.index[gv == industry]
            if len(mem) < 5:
                continue
            ranks = mv.reindex(mem).rank(pct=True, method="first")
            big.loc[t, mem[ranks > 0.70]] = True
            small.loc[t, mem[ranks <= 0.70]] = True
    return big, small


def ind_ew_ret(mret, mask, ind):
    """逐月行业内 mask 股票的等权平均收益（rebal×industry）。"""
    out = {}
    for t in mret.index:
        r = mret.loc[t]; m = mask.loc[t]; g = ind.loc[t]
        sel = m & r.notna() & g.notna()
        if sel.sum() == 0:
            continue
        df = pd.DataFrame({"r": r[sel], "g": g[sel]})
        out[t] = df.groupby("g")["r"].mean()
    return pd.DataFrame(out).T   # rebal × industry


def ic_series(signal, target, small, ind):
    """逐月小公司截面：信号(行业级映射到股) vs 目标收益 的 spearman IC。"""
    ics = []
    for t in signal.index:
        if t not in target.index:
            continue
        sig_g = signal.loc[t]; tgt = target.loc[t]; sm = small.loc[t]; g = ind.loc[t]
        sel = sm & tgt.notna() & g.notna()
        if sel.sum() < 30:
            continue
        ss = pd.Series({i: sig_g.get(g.loc[i], np.nan) for i in tgt.index[sel]})
        tt = tgt[sel]
        ok = ss.notna()
        if ok.sum() < 30:
            continue
        ics.append(ss[ok].corr(tt[ok], method="spearman"))
    return pd.Series(ics, dtype=float)


def ls_spread(signal, target, small, ind, nq=10):
    """小公司按行业信号分十分位，多空价差（月）。"""
    spreads = []
    for t in signal.index:
        if t not in target.index:
            continue
        sig_g = signal.loc[t]; tgt = target.loc[t]; sm = small.loc[t]; g = ind.loc[t]
        sel = sm & tgt.notna() & g.notna()
        if sel.sum() < 50:
            continue
        ss = pd.Series({i: sig_g.get(g.loc[i], np.nan) for i in tgt.index[sel]}).dropna()
        if len(ss) < 50:
            continue
        tt = tgt.reindex(ss.index)
        q = pd.qcut(ss.rank(method="first"), nq, labels=False)
        spreads.append(float(tt[q == nq - 1].mean() - tt[q == 0].mean()))
    return pd.Series(spreads, dtype=float)


def run(panel):
    print("    [C] 划分大/小公司 ...", flush=True)
    big, small = industry_big_small(panel)
    mret = panel.fwd   # next-close 新仓持有窗：t+2 → 下月末（全NaN按bridge）
    ind = panel.ind
    print("    [C] 行业大/小公司月收益 ...", flush=True)
    big_ret = ind_ew_ret(mret, big, ind)       # 大公司行业月收益（next-close持有窗）
    small_ret = ind_ew_ret(mret, small, ind)
    all_ret = ind_ew_ret(mret, panel.univ & ind.notna(), ind)   # 全行业（普通行业动量对照）

    rows = []
    for lag in [1, 2]:
        sig = big_ret.shift(lag)               # 滞后 lag 月（PIT：用已实现的大公司行业收益）
        ic = ic_series(sig, mret, small, ind)
        spread = ls_spread(sig, mret, small, ind)
        def stat(s, name):
            s = s.dropna()
            return dict(信号=name, 月数=len(s), IC均值=float(s.mean()) if name.startswith("IC") else np.nan,
                        IC_t=float(s.mean() / s.std() * np.sqrt(len(s))) if s.std() > 0 else np.nan,
                        多空年化=float(s.mean() * 12), 多空夏普=float(s.mean() / s.std() * np.sqrt(12)) if s.std() > 0 else np.nan)
        rows.append(dict(规格=f"IndRetBig滞后{lag}月", IC均值=float(ic.mean()), IC_t=float(ic.mean()/ic.std()*np.sqrt(len(ic))),
                         IC月数=len(ic), 多空年化=float(spread.mean()*12), 多空夏普=float(spread.mean()/spread.std()*np.sqrt(12)),
                         多空月数=len(spread)))
    # 对照：普通行业动量（全行业上月收益）滞后1
    sig_all = all_ret.shift(1)
    ic_all = ic_series(sig_all, mret, small, ind)
    sp_all = ls_spread(sig_all, mret, small, ind)
    rows.append(dict(规格="普通行业动量滞后1(对照)", IC均值=float(ic_all.mean()), IC_t=float(ic_all.mean()/ic_all.std()*np.sqrt(len(ic_all))),
                     IC月数=len(ic_all), 多空年化=float(sp_all.mean()*12), 多空夏普=float(sp_all.mean()/sp_all.std()*np.sqrt(12)), 多空月数=len(sp_all)))
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "path_c_stats.csv", index=False)
    print(stats.round(4).to_string(index=False), flush=True)
    # 保存信号面板供后续指数增强用
    big_ret.shift(1).to_csv(HERE / "path_c_indretbig_signal.csv")
    print("    [C] 已存 path_c_stats.csv / path_c_indretbig_signal.csv", flush=True)
    return stats


if __name__ == "__main__":
    run(build())