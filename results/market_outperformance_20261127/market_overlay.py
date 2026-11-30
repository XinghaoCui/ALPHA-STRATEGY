# -*- coding: utf-8 -*-
"""路径D：让低β旗舰收益与市场敞口共存（资金闭合原型，结构②）。

结构②：持有可交易市场基准（100%本金，β≈1）+ 旗舰市场中性LS覆盖层（多头λ/空头λ，
净资本0，靠保证金融资）。组合净 = 基准净 + λ·旗舰净 − 融资拖累。
旗舰β≈0 → 组合β≈1，保留市场溢价；旗舰alpha提升夏普。
禁止两条独占本金净收益直接相加：此处基准独占本金，旗舰为保证金覆盖层（非独占），
融资成本显式入账，并给"超额归零所需费用"。

对照：市场 / 同β市场(=基准) / 单独旗舰 / 两档事前固定覆盖层 λ∈{0.5,1.0}。
用法：py -3.14 -B results/market_outperformance_20261127/market_overlay.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import cagr, sharpe_excess, mdd, WIN_A, WIN_B


def metrics(s, mkt, rf, base):
    s = pd.Series(s).dropna()
    w = pd.concat([s.rename("s"), mkt, rf], axis=1).loc[s.index].dropna()
    ss = w["s"]
    active = ss - base.reindex(ss.index)
    beta = float(np.cov(ss, w["mkt"])[0, 1] / np.var(w["mkt"]))
    return dict(月数=len(ss), CAGR=cagr(ss), CAGR差vs市场=cagr(ss) - cagr(w["mkt"]),
                超额夏普=sharpe_excess(ss, w["rf"]),
                夏普差vs市场=sharpe_excess(ss, w["rf"]) - sharpe_excess(w["mkt"], w["rf"]),
                市场β=beta, MDD=mdd(ss),
                主动年化=float(active.mean() * 12),
                主动IR=float(active.mean() / active.std() * np.sqrt(12)) if active.std() > 0 else np.nan,
                跟踪误差=float(active.std() * np.sqrt(12)))


def main():
    df = pd.read_csv(HERE / "benchmark_monthly.csv", index_col=0, parse_dates=True)
    w = df.loc[WIN_A:WIN_B].dropna(subset=["mkt", "rf", "复制净", "旗舰"])
    bench = w["复制净"]; flag = w["旗舰"]; mkt = w["mkt"]; rf = w["rf"]

    rows = []
    rows.append(dict(变体="FF市场", **metrics(mkt, mkt, rf, bench)))
    rows.append(dict(变体="同β市场(基准)", **metrics(bench, mkt, rf, bench)))
    rows.append(dict(变体="单独旗舰", **metrics(flag, mkt, rf, bench)))
    # 结构②覆盖层：融资拖累 drag（年化，作用于覆盖层多头名义λ）
    for lam in [0.5, 1.0]:
        for drag in [0.0, 0.01, 0.02, 0.04]:
            blend = bench + lam * flag - lam * drag / 12
            rows.append(dict(变体=f"基准+{lam:.0%}旗舰(融资{drag*1e4:.0f}bp)", **metrics(blend, mkt, rf, bench)))
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "market_overlay_stats.csv", index=False)
    print(stats.round(4).to_string(index=False), flush=True)

    # 超额归零所需融资费用：对 λ=1.0，求使 CAGR差vs市场=0 的 drag
    print("\n[盈亏平衡] λ=1.0 覆盖层，使 CAGR差vs市场=0 的年化融资拖累：", flush=True)
    lo, hi = 0.0, 0.20
    for _ in range(40):
        mid = (lo + hi) / 2
        blend = bench + flag - mid / 12
        gap = cagr(blend) - cagr(mkt)
        if gap > 0:
            lo = mid
        else:
            hi = mid
    print(f"    CAGR追平市场所需融资拖累 ≈ {lo*1e4:.0f}bp/年（低于此融资成本则跑赢市场）", flush=True)
    # 夏普追平
    lo2, hi2 = 0.0, 0.20
    mkt_sr = sharpe_excess(mkt, rf)
    for _ in range(40):
        mid = (lo2 + hi2) / 2
        blend = bench + flag - mid / 12
        if sharpe_excess(blend, rf) > mkt_sr:
            lo2 = mid
        else:
            hi2 = mid
    print(f"    超额夏普追平市场所需融资拖累 ≈ {lo2*1e4:.0f}bp/年", flush=True)

    pd.DataFrame({"基准+100%旗舰(0融资)": bench + flag, "基准": bench, "市场": mkt, "rf": rf}).to_csv(HERE / "market_overlay_monthly.csv")
    print("已存 market_overlay_stats/monthly.csv", flush=True)


if __name__ == "__main__":
    main()