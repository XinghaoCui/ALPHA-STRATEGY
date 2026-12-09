"""补充检查（事后加做，不属于事先预期的一部分）：

(1) 日夜拆分按信号成分做：只用 12-1 动量 / 只用日内动量 / 只用 52 周新高 各自的十分位多空（同一买入持有规则），
    看"持有期收益在日内"是否只是日内动量成分带来的。
(2) 控制规模后的分组：先按规模分三组，在每个规模组内再按换手率/波动率/上市年限/价格分三组并做十分位多空，
    把三个规模组里的"高−低"差值取平均（每月等权平均），看单变量分组的结论是否只是规模的影子。
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from common import OUT, load_d, load_panel, ff6, basic, qtile_masks, nw_reg
from portfolios import daynight_core
from rerun_fix2_shortside import buyhold_core_monthly
from a2_subgroups import rolling_at_rebal, age_months


def main():
    d = load_d()
    op = load_panel("op")
    opv = op.values.astype(float); opv[~(opv > 0)] = np.nan
    clv = d.close.values.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        on = np.full_like(opv, np.nan); on[1:] = opv[1:] / clv[:-1] - 1.0
        intr = clv / opv - 1.0
    del op
    rows = []
    for nm in ["zm", "zi", "zh52"]:
        sig = load_panel(nm)
        df = daynight_core(d, sig, on, intr)
        for b in ["overnight", "intraday", "resid_div", "unsplit", "total"]:
            p = df.pivot(index="t", columns="leg", values=b)
            ls = (p["long"] - p["short"])
            for per, lo in [("全样本", None), ("2010+", "2010-01-01")]:
                y = ls.dropna() if lo is None else ls.dropna().loc[lo:]
                rows.append({"信号": {"zm": "12-1动量", "zi": "日内动量", "zh52": "52周新高"}[nm], "窗口": per, "部分": b,
                             "N月": len(y), "年化均值%": y.mean() * 1200, "NW t": nw_reg(y, None, 4).tvalues.iloc[0]})
        print(nm, "完成", flush=True)
    T = pd.DataFrame(rows); T.to_csv(OUT / "a6_daynight_by_signal.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.pivot_table(index=["信号", "窗口"], columns="部分", values=["年化均值%", "NW t"]).round(2).to_string())
    del on, intr, opv, clv

    comp = load_panel("compB2")
    base = d.univ & comp.notna()
    size = d.mcap.reindex(d.rebal)
    chars = {"换手率": rolling_at_rebal(d, load_panel("turnover"), "mean"),
             "总波动率": rolling_at_rebal(d, d.ret, "std"),
             "价格": load_panel("prc").reindex(index=d.rebal).abs(),
             "上市年限": age_months(d)[0]}
    smasks = qtile_masks(size, base, 3)
    out = []
    for cn, ch in chars.items():
        diffs = []
        for sg, sm in enumerate(smasks):
            cm = qtile_masks(ch, base & sm, 3)
            lo, _ = buyhold_core_monthly(d, comp.where(cm[0]))
            hi, _ = buyhold_core_monthly(d, comp.where(cm[2]))
            diffs.append((hi - lo).rename(f"S{sg + 1}"))
        D = pd.concat(diffs, axis=1)
        avg = D.mean(axis=1, skipna=False).dropna()
        for per, lo in [("全样本", None), ("2010+", "2010-01-01")]:
            y = avg if lo is None else avg.loc[lo:]
            f = ff6(y, 4)
            r = {"特征": cn, "窗口": per, "N月": len(y), "高−低 年化均值%(规模组内平均)": y.mean() * 1200,
                 "t(均值)": nw_reg(y, None, 4).tvalues.iloc[0], "高−低 FF6 alpha年化%": f["alpha年化%"], "t(alpha)": f["t(alpha)"]}
            for c in D.columns:
                z = D[c].dropna(); z = z if lo is None else z.loc[lo:]
                r[f"{c}(小→大) 高−低年化%"] = z.mean() * 1200
            out.append(r)
        print(cn, "完成", flush=True)
    O = pd.DataFrame(out); O.to_csv(OUT / "a6_size_controlled.csv", index=False)
    print(O.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
