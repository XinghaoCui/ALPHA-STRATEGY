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


from holdings_ledger import freq_dates, monthly_book, book_series


def run_freq(d, rebal, label):
    def signal(t, i):
        if i < FORM:
            return None
        with np.errstate(invalid="ignore", divide="ignore"):
            return d.close.iloc[i - SKIP].values / d.close.iloc[i - FORM].values - 1
    monthly = book_series(monthly_book(d, signal, rebal, C10), C10)
    return monthly["gross"], monthly["net"], monthly["turnover"]


def main():
    print("[1/2] 数据 ...", flush=True)
    from overnight_smallcap_leg import decision_pools
    d = prepare(None, None, top_univ=3000)
    dated_univ, dated_band = decision_pools(d, d.rebal.union(freq_dates(d.close.index, "SM")).union(freq_dates(d.close.index, "W")))
    act = dated_univ.columns
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    d.univ = dated_univ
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
