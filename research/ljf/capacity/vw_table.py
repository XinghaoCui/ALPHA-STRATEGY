"""市值加权与前 1000 版本（同一信号）：毛/净收益、夏普、FF6 alpha、换手。

口径：
  毛多空   = 未对冲、未缩放的十分位多空（月内买入持有；小盘为开盘到开盘），比较不同加权方式的原始信号强度。
  净收益   = 动量组合：(多空 − beta·市场)·lev，再扣 10bp × Σ|dw|（含换股、漂移再平衡、杠杆变化）和期货成本
             （1bp × |ΔH| + 季度展期 2bp × |H|）；小盘：多空 − 10bp × Σ|dw|。
  同学口径净 = 等权原版按 CSV 的算法（10bp × 2 × 名单换手 × lev，不含漂移、杠杆变化和对冲成本），只对等权版有意义。
  换手     = Σ|dw|/2（每月单边，占该部分资金；动量组合已含 lev），另给同学的名单换手。
输出：vw_table.csv、vw_monthly.csv
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from common_cap import OUTC, C10, load_c, stats_row, win
import costs as K

COMPS = [("core_ew", "动量组合 原版（top3000 等权）"), ("core_vw", "动量组合 市值加权（NYSE 断点）"),
         ("core_top1000", "动量组合 仅前1000 等权"), ("sc_ew", "小盘隔夜反转 原版（等权）"),
         ("sc_vw", "小盘隔夜反转 市值加权（NYSE 断点）")]


def main():
    rows, M = [], {}
    for cn, lab in COMPS:
        C = load_c(f"comp_{cn}")
        gross = C["comp"].dropna()
        sdw = pd.Series({t: float(np.abs(dw).sum()) for t, _, dw in C["trades"]}).reindex(gross.index)
        hc = K.hedge_cost(C).reindex(gross.index).fillna(0.0)
        net = gross - C10 * sdw - hc
        cm = (gross - 2 * C10 * C["cto"].reindex(gross.index) * C["lev"].reindex(gross.index)) if cn.endswith("ew") else None
        M[f"{cn}__ls"] = C["ls"]; M[f"{cn}__net_flat10"] = net
        if cm is not None:
            M[f"{cn}__net_classmate"] = cm
        for w in ["全样本", "2010+"]:
            base = dict(组合=lab, 窗口=w)
            for nm, y in [("毛多空(未对冲未缩放)", C["ls"]), ("净(10bp×实际交易+对冲成本)", net),
                          ("同学口径净", cm)]:
                if y is None:
                    continue
                y = win(y, w)
                z = stats_row(y)
                r = dict(base, 序列=nm, **z)
                ix = y.index
                r["月单边换手Σ|dw|/2"] = float((sdw.reindex(ix) / 2).mean())
                r["同学名单换手"] = float(C["cto"].reindex(ix).mean())
                r["平均lev"] = float(C["lev"].reindex(ix).mean())
                r["平均名数_多"] = float(C["nL"].reindex(ix).mean()); r["平均名数_空"] = float(C["nS"].reindex(ix).mean())
                rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(OUTC / "vw_table.csv", index=False)
    pd.DataFrame(M).to_csv(OUTC / "vw_monthly.csv")
    pd.set_option("display.width", 250)
    print(T[["组合", "窗口", "序列", "起", "N月", "年化均值%", "夏普", "FF6_alpha%", "t(alpha)", "月单边换手Σ|dw|/2", "同学名单换手", "平均名数_空"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
