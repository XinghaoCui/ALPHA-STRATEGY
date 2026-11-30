# -*- coding: utf-8 -*-
"""IPCA/AP-tree 重新纳入：各组合作市场覆盖层候选（路径D），测夏普+市场相关+覆盖增量。
负责人指示重新纳入考量。用现有 aptree_series/ipca_full_returns（修正后账本口径）。
覆盖层=基准+λ·sleeve（sleeve市场中性，保证金融资，条件性）。轻量CSV。
用法：py -3.14 -B results/market_outperformance_20261127/ipca_aptree_sleeves.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from benchmark import ff_monthly, cagr, sharpe_excess, mdd, WIN_A, WIN_B


def main():
    bm = pd.read_csv(HERE / "benchmark_monthly.csv", index_col=0, parse_dates=True)
    mkt = bm["mkt"]; rf = bm["rf"]; bench = bm["复制净"]
    sleeves = {}
    for tag in ["20100101", "20150101", "20220101_s2011", "20230101_s2016"]:
        p = ROOT / f"results/aptree_series_{tag}.csv"
        if p.exists():
            t = pd.read_csv(p, index_col=0, parse_dates=True)
            if "AP-tree_SDF" in t:
                sleeves[f"APtree_{tag}"] = t["AP-tree_SDF"]
    for tag in ["20100101", "20150101"]:
        p = ROOT / f"results/ipca_full_returns_{tag}.csv"
        tp = ROOT / f"results/ipca_full_turnover_{tag}.csv"
        if p.exists():
            t = pd.read_csv(p, index_col=0, parse_dates=True)
            to = pd.read_csv(tp, index_col=0, parse_dates=True) if tp.exists() else None
            for col in t.columns:
                net = t[col]
                if to is not None and col in to.columns:
                    net = t[col] - 2 * 0.0010 * to[col].reindex(t.index)   # 逐月换手扣费（审查P2修复）
                sleeves[f"IPCA_{tag}_{col}"] = net
    rows = []
    for nm, s in sleeves.items():
        s = s.dropna()
        # 对齐实现月（这些序列已是测试月收益，按形成月→+1实现月）
        sr = s.copy(); sr.index = sr.index.to_period("M") + 1; sr.index = sr.index.to_timestamp(how="end")
        w = pd.concat([sr.rename("s"), mkt, rf, bench], axis=1).loc[WIN_A:WIN_B].dropna(subset=["mkt", "rf", "s"])
        if len(w) < 36:
            continue
        ss = w["s"]
        corr = float(ss.corr(w["mkt"]))
        # 覆盖层 λ=1 融资200bp
        blend = w["复制净"] + ss - 0.02 / 12
        rows.append(dict(sleeve=nm, 月数=len(ss), 年化=float(ss.mean() * 12),
                         超额夏普=sharpe_excess(ss, w["rf"]), 市场相关=corr, MDD=mdd(ss),
                         覆盖CAGR=cagr(blend), 覆盖CAGR差vs市场=cagr(blend) - cagr(w["mkt"]),
                         覆盖超额夏普=sharpe_excess(blend, w["rf"])))
    out = pd.DataFrame(rows).sort_values("覆盖超额夏普", ascending=False)
    out.to_csv(HERE / "ipca_aptree_sleeves.csv", index=False)
    print("=== IPCA/AP-tree 覆盖层候选（按覆盖超额夏普，λ1融资200bp）===", flush=True)
    print(out.round(4).to_string(index=False), flush=True)
    print("已存 ipca_aptree_sleeves.csv（条件性：保证金/借券）", flush=True)


if __name__ == "__main__":
    main()