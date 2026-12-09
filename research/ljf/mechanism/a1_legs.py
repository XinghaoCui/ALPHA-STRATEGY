"""拆解 1：做多端与做空端分开。

每端的"超额收益"两种口径：
  (a) 相对等权池子：做多端 − 池子等权；池子等权 − 做空端（=做空该端相对市场赚到的钱）。
      池子 = 该组合自己的选股池、同一价格口径（core：3000 池买入持有收盘价；小盘：1000–3000 池开盘到开盘）。
  (b) FF6：单端收益 − rf 对 FF6 回归。alpha(多) − alpha(空) 精确等于 alpha(多空)，作为检查。
全部为毛收益、未对冲、未缩放。
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from common import OUT, load_d, load_panel, ff6, basic, periods
from portfolios import core_legs, smallcap_legs


def main():
    d = load_d()
    rb = pd.read_csv(OUT / "rebuild_monthly.csv", index_col=0, parse_dates=True)
    core = core_legs(d, load_panel("compB2"))
    sc = smallcap_legs(d, load_panel("sigS"), load_panel("fwd_open"), load_panel("fwd40"))
    chk = {"core 多−空 vs 重建毛收益 最大误差": float((core["long"] - core["short"] - rb["core_gross_unhedged"].reindex(core.index)).abs().max()),
           "小盘 多−空 vs 重建毛收益 最大误差": float((sc["long"] - sc["short"] - rb["smallcap_gross"].reindex(sc.index)).abs().max())}
    print(chk)
    ser = {}
    for nm, df in [("core", core), ("smallcap", sc)]:
        ser[f"{nm}_long"] = df["long"]; ser[f"{nm}_short"] = df["short"]; ser[f"{nm}_pool_ew"] = df["pool_ew"]
        ser[f"{nm}_long_minus_pool"] = df["long"] - df["pool_ew"]
        ser[f"{nm}_pool_minus_short"] = df["pool_ew"] - df["short"]
        ser[f"{nm}_ls"] = df["long"] - df["short"]
    S = pd.DataFrame(ser)
    S.to_csv(OUT / "a1_legs_monthly.csv")

    rows = []
    label = {"long_minus_pool": "做多端−池子等权", "pool_minus_short": "池子等权−做空端", "ls": "多空（毛）",
             "long": "做多端−rf (FF6)", "short": "做空端−rf (FF6)", "pool_ew": "池子等权−rf (FF6)"}
    for nm in ["core", "smallcap"]:
        for per, _ in [("全样本", None), ("2010+", None)]:
            for part in ["long_minus_pool", "pool_minus_short", "ls", "long", "short", "pool_ew"]:
                y = S[f"{nm}_{part}"]
                y = y if per == "全样本" else y.loc["2010-01-01":]
                y = y.dropna()
                excess = part in ("long", "short", "pool_ew")
                r = {"组合": nm, "窗口": per, "序列": label[part]}
                if excess:
                    F = __import__("common").ff_monthly()
                    b = basic(y - F["rf"].reindex(y.index))
                else:
                    b = basic(y)
                r.update(b)
                r.update(ff6(y, 4, excess_rf=excess))
                rows.append(r)
    T = pd.DataFrame(rows)
    # 检查：alpha(多−rf) − alpha(空−rf) = alpha(多空)
    for nm in ["core", "smallcap"]:
        for per in ["全样本", "2010+"]:
            g = T[(T["组合"] == nm) & (T["窗口"] == per)].set_index("序列")["alpha年化%"]
            print(nm, per, "alpha多−alpha空 =", round(g["做多端−rf (FF6)"] - g["做空端−rf (FF6)"], 6),
                  " alpha多空 =", round(g["多空（毛）"], 6))
    T.to_csv(OUT / "a1_legs_table.csv", index=False)
    cols = ["组合", "窗口", "序列", "起", "N月", "年化均值%", "年化波动%", "夏普", "最大回撤%", "alpha年化%", "t(alpha)",
            "b_mktrf", "b_smb", "b_hml", "b_rmw", "b_cma", "b_umd"]
    pd.set_option("display.width", 250)
    print(T[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
