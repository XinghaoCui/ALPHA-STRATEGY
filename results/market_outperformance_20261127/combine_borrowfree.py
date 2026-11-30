# -*- coding: utf-8 -*-
"""免借券组合：A毛利增强 + B负面低配/双向（两个长仓主动alpha源叠加）。
完全可投（无做空/借券），β≈1。主动收益线性叠加近似（忽略成本交互，单列）。
对照纯A/纯B/市场。融资无关。轻量（月收益CSV）。
用法：py -3.14 -B results/market_outperformance_20261127/combine_borrowfree.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import cagr, sharpe_excess, mdd, WIN_A, WIN_B


def main():
    bm = pd.read_csv(HERE / "benchmark_monthly.csv", index_col=0, parse_dates=True)
    ae = pd.read_csv(HERE / "index_enhance_monthly.csv", index_col=0, parse_dates=True)
    pb = pd.read_csv(HERE / "path_b_monthly.csv", index_col=0, parse_dates=True)
    df = pd.concat([bm[["mkt", "rf", "复制净"]], ae["毛利"].rename("A毛利"),
                    pb["负面低配20%"].rename("B负面"), pb["双向选股"].rename("B双向")], axis=1)
    df = df.loc[WIN_A:WIN_B].dropna(subset=["mkt", "rf", "复制净", "A毛利", "B负面", "B双向"])
    bench = df["复制净"]; mkt = df["mkt"]; rf = df["rf"]
    mkt_cagr = cagr(mkt); mkt_sr = sharpe_excess(mkt, rf)

    def rep(name, s):
        return dict(组合=name, CAGR=cagr(s), CAGR差vs市场=cagr(s) - mkt_cagr,
                    超额夏普=sharpe_excess(s, rf), 夏普差vs市场=sharpe_excess(s, rf) - mkt_sr,
                    跟踪误差=float((s - bench).std() * np.sqrt(12)), MDD=mdd(s),
                    市场β=float(np.cov(s, mkt)[0, 1] / np.var(mkt)))

    a_act = df["A毛利"] - bench
    rows = [rep("市场", mkt), rep("A毛利", df["A毛利"]), rep("B负面", df["B负面"]), rep("B双向", df["B双向"]),
            rep("A毛利+B负面(叠加)", bench + a_act + (df["B负面"] - bench)),
            rep("A毛利+B双向(叠加)", bench + a_act + (df["B双向"] - bench)),
            rep("A毛利+B负面+旗舰50%(200bp)", bench + a_act + (df["B负面"] - bench) + 0.5 * (bm["旗舰"].reindex(df.index) - 0.02 / 12))]
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "combine_borrowfree_stats.csv", index=False)
    print(stats.round(4).to_string(index=False), flush=True)
    print("注：主动收益线性叠加为近似（成本交互未计）；含旗舰项为条件性(融资/借券)。", flush=True)
    print("已存 combine_borrowfree_stats.csv", flush=True)


if __name__ == "__main__":
    main()