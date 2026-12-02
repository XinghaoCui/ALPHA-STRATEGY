# -*- coding: utf-8 -*-
"""C1 子期稳健性 + 借券机制量化（轻量，读 c1_monthly.csv，不加载 CRSP）。

研究员思维：点估改善须查子期一致性（非单期驱动）+ 机制量化。
- no_small vs base5（实测 PB）逐子期 ΔSharpe/ΔCAGR 符号一致性。
- 借券费节省：no_small 相对 base5 年化借券费差（证 borrow 机制）。
- 滚动 36 月 ΔSharpe 分布（看改善是否时间稳定）。
输出 c1_subperiod.csv / c1_borrow_saving.csv（本目录）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SUBPERIODS = {"full_2015_2025": ("2015-02", "2025-12"),
              "early_2015_2019": ("2015-02", "2019-12"),
              "late_2020_2025": ("2020-01", "2025-12"),
              "third1_2015_2018": ("2015-02", "2018-06"),
              "third2_2018_2021": ("2018-07", "2021-09"),
              "third3_2021_2025": ("2021-10", "2025-12")}


def sharpe(x: pd.Series) -> float:
    x = pd.Series(x).dropna()
    sd = x.std(ddof=1)
    if len(x) < 3 or sd <= 0:
        return np.nan
    return float(np.sqrt(12.0) * x.mean() / sd)


def cagr(x: pd.Series) -> float:
    x = pd.Series(x).dropna()
    n = len(x)
    if n == 0:
        return np.nan
    g = float((1.0 + x).prod())
    return g ** (12.0 / n) - 1.0 if g > 0 else np.nan


def main() -> int:
    df = pd.read_csv(HERE / "c1_monthly.csv")
    df = df[(df["mix_mode"] == "measured") & (df["cap_tag"] == "PB")].copy()
    df["realized_month"] = pd.to_datetime(df["realized_month"])
    df["per"] = df["realized_month"].dt.to_period("M")
    piv = df.pivot_table(index="per", columns="subset", values="excess", aggfunc="first")
    bf = df.pivot_table(index="per", columns="subset", values="borrow_fee", aggfunc="first")
    if "base5" not in piv or "no_small" not in piv:
        raise RuntimeError("c1_monthly.csv 缺 base5/no_small 实测 PB（先跑 c1 全量）")
    rows = []
    for nm, (s, e) in SUBPERIODS.items():
        mask = (piv.index >= pd.Period(s, "M")) & (piv.index <= pd.Period(e, "M"))
        a = piv.loc[mask, "no_small"]
        b = piv.loc[mask, "base5"]
        common = a.dropna().index.intersection(b.dropna().index)
        a, b = a.reindex(common), b.reindex(common)
        rows.append({"subperiod": nm, "n": len(common),
                     "base5_sharpe": sharpe(b), "no_small_sharpe": sharpe(a),
                     "delta_sharpe": sharpe(a) - sharpe(b),
                     "base5_cagr": cagr(b), "no_small_cagr": cagr(a),
                     "delta_cagr": cagr(a) - cagr(b)})
    sub = pd.DataFrame(rows)
    # 借券费节省（年化，主窗）
    mask_full = (bf.index >= pd.Period("2015-02", "M")) & (bf.index <= pd.Period("2025-12", "M"))
    bf_b = bf.loc[mask_full, "base5"].mean() * 12.0
    bf_a = bf.loc[mask_full, "no_small"].mean() * 12.0
    saving = pd.DataFrame([{"metric": "base5_borrow_fee_annual", "value": bf_b},
                           {"metric": "no_small_borrow_fee_annual", "value": bf_a},
                           {"metric": "annual_borrow_saving", "value": bf_b - bf_a}])
    # 滚动 36 月 ΔSharpe 符号稳定性
    roll = []
    idx = piv.index
    for i in range(36, len(idx) + 1):
        win = idx[i - 36:i]
        a = piv.loc[win, "no_small"]
        b = piv.loc[win, "base5"]
        roll.append(sharpe(a) - sharpe(b))
    roll = pd.Series(roll, dtype=float).dropna()
    pos_frac = float((roll > 0).mean()) if len(roll) else np.nan
    sub.to_csv(HERE / "c1_subperiod.csv", index=False)
    saving.to_csv(HERE / "c1_borrow_saving.csv", index=False)
    print("=== no_small vs base5 子期（实测PB）===")
    print(sub.to_string(index=False))
    print("\n=== 借券费节省（年化）===")
    print(saving.to_string(index=False))
    print(f"\n滚动36月 ΔSharpe>0 占比 = {pos_frac:.3f}（n={len(roll)}，中位{roll.median():.4f}）")
    n_pos = int((sub["delta_sharpe"].iloc[1:] > 0).sum())
    print(f"子期（除full）ΔSharpe>0 数 = {n_pos}/{len(sub)-1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())