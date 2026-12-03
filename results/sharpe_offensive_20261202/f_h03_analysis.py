# -*- coding: utf-8 -*-
"""F-H03 结果分析：配对块自助CI + 子期 + 滚动符号（读h03_fiveleg.csv）。

结果条件于冻结全窗C1借券情景（非PIT、非实时成本）；CI含0或子期反号只记候选。
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE.parent / "fiveleg_improvement_20261201"))
import c1_capital_efficient as c1

PERIODS = {"full_2015_2025": ("2015-02", "2025-12"),
           "early_2015_2019": ("2015-02", "2019-12"),
           "late_2020_2025": ("2020-01", "2025-12"),
           "third1_2015_2018": ("2015-02", "2018-06"),
           "third2_2018_2021": ("2018-07", "2021-09"),
           "third3_2021_2025": ("2021-10", "2025-12")}


def sharpe(x):
    x = pd.Series(x).dropna()
    return float(np.sqrt(12) * x.mean() / x.std(ddof=1)) if len(x) > 2 and x.std(ddof=1) > 0 else np.nan


def cagr(x):
    x = pd.Series(x).dropna()
    return float((1 + x).prod() ** (12 / len(x)) - 1) if len(x) else np.nan


def main():
    df = pd.read_csv(HERE / "h03_fiveleg.csv", parse_dates=["realized_month"])
    ex = df.pivot_table(index="realized_month", columns="variant", values="excess", aggfunc="first")
    tn = df.pivot_table(index="realized_month", columns="variant", values="total_net", aggfunc="first")
    boot = []
    for v in ("fixed05", "dynamic"):
        r = c1.paired_block_bootstrap(ex[v], ex["base"])
        boot.append({"variant": v, **r})
    sub = []
    for nm, (s, e) in PERIODS.items():
        mask = (ex.index >= pd.Timestamp(s)) & (ex.index <= pd.Timestamp(e + "-01") + pd.offsets.MonthEnd(0))
        row = {"subperiod": nm, "n": int(mask.sum())}
        for v in ("base", "fixed05", "dynamic"):
            row[f"{v}_sharpe"] = sharpe(ex.loc[mask, v])
            row[f"{v}_total_cagr"] = cagr(tn.loc[mask, v])
            row[f"{v}_excess_cagr"] = cagr(ex.loc[mask, v])
        row["fixed05_d_sharpe"] = row["fixed05_sharpe"] - row["base_sharpe"]
        row["dynamic_d_sharpe"] = row["dynamic_sharpe"] - row["base_sharpe"]
        sub.append(row)
    roll = []
    for i in range(36, len(ex) + 1):
        w = ex.iloc[i - 36:i]
        roll.append(sharpe(w["dynamic"]) - sharpe(w["base"]))
    roll = pd.Series(roll, dtype=float).dropna()
    pd.DataFrame(boot).to_csv(HERE / "h03_bootstrap.csv", index=False)
    pd.DataFrame(sub).to_csv(HERE / "h03_subperiod.csv", index=False)
    print("=== bootstrap (measured PB excess) ===")
    print(pd.DataFrame(boot).to_string(index=False))
    print("\n=== subperiod ===")
    print(pd.DataFrame(sub).to_string(index=False))
    print(f"\nrolling36 dynamic ΔSharpe>0 = {(roll > 0).mean():.3f} (n={len(roll)}, median={roll.median():.4f})")


if __name__ == "__main__":
    main()
