# -*- coding: utf-8 -*-
"""全因子跨期稳健性：对大筛所有因子算早段(2000-2014)vs开发窗(2015-2025)表现。
找出跨期一致为正的因子（非仅开发窗产物）。轻量（读 factor_screen_monthly.csv）。
用法：py -3.14 -B results/market_outperformance_20261127/factor_crossperiod.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import cagr, sharpe_excess


def main():
    fs = pd.read_csv(HERE / "factor_screen_monthly.csv", index_col=0, parse_dates=True)
    bm = pd.read_csv(HERE / "benchmark_monthly.csv", index_col=0, parse_dates=True)
    mkt = bm["mkt"]; rf = bm["rf"]
    rows = []
    for nm in fs.columns:
        s = fs[nm]
        rec = {"因子": nm}
        for lab, a, b in [("早段00-14", "2000-01-01", "2014-12-31"),
                          ("开发15-25", "2015-02-01", "2025-12-31"),
                          ("全样本", "2000-01-01", "2025-12-31")]:
            w = pd.concat([s.rename("s"), mkt, rf], axis=1).loc[a:b].dropna(subset=["mkt", "rf", "s"])
            if len(w) < 24:
                rec[f"{lab}_CAGR差"] = np.nan; rec[f"{lab}_夏普差"] = np.nan
                continue
            rec[f"{lab}_CAGR差"] = cagr(w["s"]) - cagr(w["mkt"])
            rec[f"{lab}_夏普差"] = sharpe_excess(w["s"], w["rf"]) - sharpe_excess(w["mkt"], w["rf"])
        rec["跨期一致正"] = (rec.get("早段00-14_CAGR差", np.nan) > 0) and (rec.get("开发15-25_CAGR差", np.nan) > 0)
        rows.append(rec)
    out = pd.DataFrame(rows)
    out = out.sort_values("全样本_夏普差", ascending=False)
    out.to_csv(HERE / "factor_crossperiod.csv", index=False)
    print("=== 跨期一致为正（早段+开发窗 CAGR差均>0）的因子 ===", flush=True)
    consistent = out[out["跨期一致正"] == True]
    print(consistent.round(4).to_string(index=False), flush=True)
    print(f"\n共 {len(out)} 因子，跨期一致正 {len(consistent)} 个", flush=True)
    print("\n=== 全样本夏普差 Top15 ===", flush=True)
    print(out.head(15).round(4).to_string(index=False), flush=True)
    print("已存 factor_crossperiod.csv", flush=True)


if __name__ == "__main__":
    main()