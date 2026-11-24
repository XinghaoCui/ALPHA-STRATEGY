"""调仓频率实验：月频 vs 半月频 vs 周频（负责人「近年好能否提频」）。

先验：batch-9日频被成本杀、WQ40季调优于月调→慢信号提频可能更差。本实验测中间频率。
动量核心（12-1信号）在 月频/半月频(月中+月末)/周频(周五) 调仓：
  各频率形成信号→十分位多空→持有期日等权收益→换手(名替换)→净=gross−2c·to。
  近年2021+ 与 全样本 分别比。含target-vol+hedge版（方向A）另列。
用法：py exp_rebalance_freq.py
"""
from __future__ import annotations
import gc
from pathlib import Path
import numpy as np
import pandas as pd

from factors import FactorData, prepare
from factor_eval import _leg_to

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010
NQ = 10
FORM, SKIP = 252, 21


def sh(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(12)) if len(x) > 2 and x.std() > 0 else float("nan")


def freq_dates(index, freq):
    if freq == "M":
        s = index.to_series()
        return pd.DatetimeIndex(s.groupby([s.index.year, s.index.month]).max().values)
    if freq == "SM":  # 半月：月中(15附近首个交易日)+月末
        s = index.to_series()
        me = s.groupby([s.index.year, s.index.month]).max().values
        mid = s[s.index.day >= 15].groupby([s[s.index.day >= 15].index.year, s[s.index.day >= 15].index.month]).min().values
        return pd.DatetimeIndex(sorted(set(me) | set(mid)))
    if freq == "W":
        s = index.to_series()
        return pd.DatetimeIndex(s.groupby([s.index.year, s.index.isocalendar().week]).max().values)


def run_freq(d, rebal, label):
    close = d.close; univ = d.univ
    cv = close.values
    rpos = {t: close.index.get_loc(t) for t in rebal if t in close.index}
    rebal = pd.DatetimeIndex([t for t in rebal if t in close.index])
    cols = close.columns.values
    rets, tos, dates = [], [], []
    prevL = prevS = None
    rl = list(rebal)
    for k in range(len(rl) - 1):
        t = rl[k]; i = close.index.get_loc(t)
        a, b = i - FORM, i - SKIP
        if a < 0:
            prevL = prevS = None; continue
        with np.errstate(invalid="ignore", divide="ignore"):
            sig = cv[b] / cv[a] - 1.0
        u = univ.loc[t].values if t in univ.index else np.ones(len(cols), bool)
        mask = u & np.isfinite(sig)
        idx = np.where(mask)[0]
        if len(idx) < NQ * 5:
            prevL = prevS = None; continue
        sv = pd.Series(sig[idx], index=idx)
        q = pd.qcut(sv.rank(method="first"), NQ, labels=False).values
        L = cols[idx[q == NQ - 1]]; S = cols[idx[q == 0]]
        li = close.columns.get_indexer(L); si = close.columns.get_indexer(S)
        # 持有期日收益（日等权）
        nxt = rl[k + 1]; j = close.index.get_loc(nxt)
        win = d.ret.values[i + 1:j + 1]
        if len(win) == 0:
            prevL = prevS = None; continue
        with np.errstate(invalid="ignore"):
            dl = np.nanmean(win[:, li], axis=1) - np.nanmean(win[:, si], axis=1)
        mret = float(np.nanprod(1.0 + dl) - 1.0)
        # 年化到月（持有期可能≠1月）：按持有月数折算月收益用于夏普
        months_held = max((nxt - t).days / 30.44, 0.1)   # P2-3：floor 0.25→0.1，周频真实≈0.23 不被截断
        mret_monthly = (1.0 + mret) ** (1.0 / months_held) - 1.0
        nl, ns = set(L), set(S)
        to = (_leg_to(nl, prevL) + _leg_to(ns, prevS)) if prevL is not None else 0.0
        to_monthly = to / months_held
        rets.append(mret_monthly); tos.append(to_monthly); dates.append(t)
        prevL, prevS = nl, ns
    g = pd.Series(rets, index=pd.DatetimeIndex(dates))
    to = pd.Series(tos, index=pd.DatetimeIndex(dates))
    net = g - 2 * C10 * to
    return g, net, to


def main():
    print("[1/2] 数据 ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    rows = []
    for freq, lab in [("M", "月频"), ("SM", "半月频"), ("W", "周频")]:
        rebal = freq_dates(d.close.index, freq)
        g, net, to = run_freq(d, rebal, lab)
        for win, a, b in [("全样本", "2000-01-01", "2025-12-31"), ("近年2021+", "2021-01-01", "2025-12-31"),
                          ("弱段2016-20", "2016-01-01", "2020-12-31")]:
            gg = g.loc[a:b]; nn = net.loc[a:b]; tt = to.loc[a:b]
            rows.append(dict(频率=lab, 窗=win, 毛夏普=sh(gg), 净夏普=sh(nn), 月均换手=float(tt.mean())))
        print(f"  {lab} 完成（{len(rebal)}调仓日）", flush=True)
    tbl = pd.DataFrame(rows)
    tbl.to_csv(R / "exp_rebalance_freq.csv", index=False)
    print("[2/2] 结果：", flush=True)
    print(tbl.round(4).to_string(index=False), flush=True)
    print("已存 results/exp_rebalance_freq.csv", flush=True)


if __name__ == "__main__":
    main()