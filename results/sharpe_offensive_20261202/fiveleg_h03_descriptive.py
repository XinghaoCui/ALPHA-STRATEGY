# -*- coding: utf-8 -*-
"""F-H03 描述性分解：small 多/空侧早/晚段贡献 + 借券诊断（只读CSV，不加载CRSP）。

long_short_attr 为纯多空P&L分解（未含完整资本账本），不能当净alpha；仅用于决定
“保留长侧、压缩贵空侧”是否值得进入正式变体。C1子期与借券费并列对照。
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "fiveleg_improvement_20261201"
PERIODS = {"full_2015_2025": ("2015-02", "2025-12"),
           "early_2015_2019": ("2015-02", "2019-12"),
           "late_2020_2025": ("2020-01", "2025-12")}


def main():
    attr = pd.read_csv(SRC / "long_short_attr.csv", parse_dates=["date"])
    attr = attr[attr["level"] == "leg"].copy()
    attr["realized_month"] = attr["date"].dt.to_period("M") + 1
    small = attr[attr["leg"] == "small"].copy()
    rows = []
    for nm, (s, e) in PERIODS.items():
        m = (small["realized_month"] >= pd.Period(s, "M")) & (small["realized_month"] <= pd.Period(e, "M"))
        x = small.loc[m]
        rows.append({"period": nm, "n": len(x),
                     "long_annual": float(x["long_contrib"].mean() * 12),
                     "short_annual": float(x["short_contrib"].mean() * 12),
                     "total_annual": float(x["total_contrib"].mean() * 12),
                     "weighted_gross_annual": float(x["weighted_gross"].mean() * 12),
                     "mean_weight": float(x["weight"].mean())})
    out = pd.DataFrame(rows)
    borrow = pd.read_csv(SRC / "c1_leg_borrow.csv")
    sub = pd.read_csv(SRC / "c1_subperiod.csv")
    out = out.merge(sub[["subperiod", "delta_sharpe"]], left_on="period", right_on="subperiod", how="left")
    out = out.drop(columns="subperiod")
    b_small = borrow.loc[borrow["leg"] == "small"].iloc[0]
    out["small_mix_small"] = float(b_small["mean_mix_small"])
    out["small_borrow_fee_annual"] = float(b_small["borrow_fee_annual"])
    out.to_csv(HERE / "h03_small_decomp.csv", index=False)
    print(out.round(6).to_string(index=False))
    print("\n注：long/short/total 为纯多空P&L描述性年化，未扣完整资本账本；borrow_fee 为C1实测市值档估计。")


if __name__ == "__main__":
    main()
