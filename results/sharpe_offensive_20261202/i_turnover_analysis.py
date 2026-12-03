# -*- coding: utf-8 -*-
"""I-H10 换手率结果分析：净IR/夏普/成本/容量/CI/子期/安慰剂。"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    st = pd.read_csv(HERE / "turnover_stats.csv")
    boot = pd.read_csv(HERE / "turnover_bootstrap.csv")
    sub = pd.read_csv(HERE / "turnover_subperiod.csv")
    roll = pd.read_csv(HERE / "turnover_rolling.csv")
    base = st[st["cost_bp"] == 10].copy()
    cols = ["factor", "lambda", "sharpe", "sharpe_diff_vs_bench", "active_ir_vs_bench",
            "te_vs_bench", "cagr_diff_vs_bench", "mean_turnover", "cvar95_active_vs_bench",
            "p90_particip_K10m", "frac_orders_gt1pct_K10m"]
    print("=== 10bp 主表（按基准主动IR排序）===")
    print(base.sort_values("active_ir_vs_bench", ascending=False)[cols].round(5).to_string(index=False))
    print("\n=== 配对CI（vs 同成本CRSP基准）===")
    print(boot.round(5).to_string(index=False))
    print("\n=== 子期（10bp）===")
    print(sub[sub["series"].str.endswith("lam1.0")].round(5).to_string(index=False))
    print("\n=== 随机安慰剂对照（10bp λ1.0）===")
    placebo = base[(base["lambda"] == 1.0) & base["factor"].isin(["to20", "to20_resid", "cfo_to20", "to20_random"])]
    print(placebo[cols].round(5).to_string(index=False))
    print("\n=== 滚动36月 ΔSharpe>0 占比 ===")
    for s, g in roll.groupby("series"):
        print(f"{s}: {(g['d_sharpe_vs_bench'] > 0).mean():.3f} (n={len(g)}, median={g['d_sharpe_vs_bench'].median():.4f})")
    print("\n=== 成本敏感性（λ1.0）===")
    print(st[st["lambda"] == 1.0][["factor", "cost_bp", "sharpe_diff_vs_bench", "active_ir_vs_bench", "cagr_diff_vs_bench"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
