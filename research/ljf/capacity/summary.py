"""汇总表：整体策略在各口径下的夏普与 FF6 alpha；画净夏普随资金规模的曲线。

整体策略 = 44.8% 动量组合 + 19.2% 小盘隔夜反转 + 16% wq40 + 20% IPCA（2010+，IPCA 从 2010 起才有）；
另给 2004+ 的旧结构 56/24/20（无 IPCA）。IPCA 没有持仓，所有口径下都用 CSV 的净收益、不计借券费。
输出：summary_table.csv、fig_capacity.png
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common_cap import OUTC, COMPONENTS, SHARE, stats_row

plt.rcParams.update({"font.family": ["WenQuanYi Zen Hei Mono", "sans-serif"],
                     "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6})

MID = "中：大0.35%/中1%/小2%"
MIDH = "中+难借代理：另价格<$10且排名>2000按10%"


def combine(core, sc, wq, ipca):
    idx = core.dropna().index.intersection(sc.dropna().index).intersection(wq.dropna().index)
    new = (SHARE["core"] * core + SHARE["smallcap"] * sc + SHARE["wq40"] * wq).reindex(idx) + SHARE["ipca"] * ipca.reindex(idx)
    old = (0.56 * core + 0.24 * sc + 0.20 * wq).reindex(idx)
    return new.dropna().loc["2010-01-01":], old.dropna().loc["2004-01-01":]


def main():
    ref = pd.read_csv(COMPONENTS, index_col=0, parse_dates=True)
    vw = pd.read_csv(OUTC / "vw_monthly.csv", index_col=0, parse_dates=True)
    n10 = pd.read_csv(OUTC / "cap_net_10m_monthly.csv", index_col=0, parse_dates=True)
    fee = pd.read_csv(OUTC / "borrow_fee_monthly.csv", index_col=0, parse_dates=True).fillna(0.0)
    ip = ref["ipca_olsmu_net"]
    cur = dict(core=ref["core_net"], sc=ref["smallcap_on_rev_net"], wq=ref["wq40_net"])

    def f(cn, sn):
        return fee[f"{cn}|{sn}"]

    M = "主口径Y=0.5"
    cases = [
        ("1 现状（CSV，flat 10bp）", cur["core"], cur["sc"], cur["wq"]),
        ("1b 现状，10bp 按实际交易计（含漂移、杠杆变化、期货）", vw["core_ew__net_flat10"], vw["sc_ew__net_flat10"], cur["wq"]),
        ("2a 动量组合改市值加权（flat 10bp）", vw["core_vw__net_flat10"], cur["sc"], cur["wq"]),
        ("2b 动量组合与小盘均改市值加权（flat 10bp）", vw["core_vw__net_flat10"], vw["sc_vw__net_flat10"], cur["wq"]),
        ("3a 现状 + 借券费（中档）", cur["core"] - f("core_ew", MID), cur["sc"] - f("sc_ew", MID), cur["wq"] - f("wq40_ew", MID)),
        ("3b 现状 + 借券费（中档 + 难借代理）", cur["core"] - f("core_ew", MIDH), cur["sc"] - f("sc_ew", MIDH), cur["wq"] - f("wq40_ew", MIDH)),
        ("4a 现状 + 容量成本 $1000万（主口径 Y=0.5）", n10[f"core_ew|{M}|1e7"], n10[f"sc_ew|{M}|1e7"], n10[f"wq40_ew|{M}|1e7"]),
        ("4b 现状 + 容量成本 $1000万（保守 Y=1）", n10["core_ew|保守Y=1.0|1e7"], n10["sc_ew|保守Y=1.0|1e7"], n10["wq40_ew|保守Y=1.0|1e7"]),
        ("4c 现状 + 容量成本 $1000万（同学 FIM 原式）", n10["core_ew|同学FIM原式(参与率截断100%)|1e7"],
         n10["sc_ew|同学FIM原式(参与率截断100%)|1e7"], n10["wq40_ew|同学FIM原式(参与率截断100%)|1e7"]),
        ("5a 叠加：现状 + $1000万主口径 + 借券费中档", n10[f"core_ew|{M}|1e7"] - f("core_ew", MID),
         n10[f"sc_ew|{M}|1e7"] - f("sc_ew", MID), n10[f"wq40_ew|{M}|1e7"] - f("wq40_ew", MID)),
        ("5b 叠加：动量与小盘市值加权 + $1000万主口径 + 借券费中档", n10[f"core_vw|{M}|1e7"] - f("core_vw", MID),
         n10[f"sc_vw|{M}|1e7"] - f("sc_vw", MID), n10[f"wq40_ew|{M}|1e7"] - f("wq40_ew", MID)),
        ("5c 叠加：仅动量市值加权 + $1000万主口径 + 借券费中档", n10[f"core_vw|{M}|1e7"] - f("core_vw", MID),
         n10[f"sc_ew|{M}|1e7"] - f("sc_ew", MID), n10[f"wq40_ew|{M}|1e7"] - f("wq40_ew", MID)),
    ]
    rows = []
    for nm, c, s, w in cases:
        new, old = combine(c, s, w, ip)
        a = stats_row(new); b = stats_row(old)
        rows.append({"口径": nm, "2010+夏普": a["夏普"], "2010+FF6_alpha%": a["FF6_alpha%"], "2010+t": a["t(alpha)"],
                     "2010+年化均值%": a["年化均值%"], "2004+旧结构夏普": b["夏普"], "2004+旧结构alpha%": b["FF6_alpha%"],
                     "2004+t": b["t(alpha)"], "N月(2010+)": a["N月"]})
    T = pd.DataFrame(rows)
    T.to_csv(OUTC / "summary_table.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(2).to_string(index=False))

    # ---------------- 图
    D = pd.read_csv(OUTC / "cap_dense.csv")
    D = D[D["窗口"].isin(["2010+", "2010+(新结构,含IPCA)"])]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    col = {"core_ew": "#2a78d6", "sc_ew": "#eb6834", "wq40_ew": "#8a8984", "core_vw": "#1baf7a"}
    lab = {"core_ew": "动量组合（等权原版）", "sc_ew": "小盘隔夜反转（等权原版）", "wq40_ew": "wq40", "core_vw": "动量组合（市值加权）"}
    ax = axs[0]
    for cn in col:
        g = D[(D["部分"] == cn) & (D["模型"] == "主口径Y=0.5")]
        ax.plot(g["总资金"], g["净夏普"], color=col[cn], lw=2, label=lab[cn])
        g2 = D[(D["部分"] == cn) & (D["模型"] == "同学FIM原式(参与率截断100%)")]
        ax.plot(g2["总资金"], g2["净夏普"], color=col[cn], lw=1, ls="--")
    ax.set_xscale("log"); ax.set_xlim(1e5, 1e10); ax.set_ylim(-2, 1.8); ax.axhline(0, color="k", lw=0.6)
    ax.set_title("各组成部分：净夏普 vs 策略总资金（2010+）\n实线=主口径(价差+0.5σ√参与率)，虚线=同学 FIM 原式")
    ax.set_xlabel("策略总资金（美元，按占比分给各部分）"); ax.set_ylabel("净夏普"); ax.legend(fontsize=8)
    ax = axs[1]
    for (cmb, mdl), (c_, ls) in {("原版（等权）", "主口径Y=0.5"): ("#2a78d6", "-"), ("原版（等权）", "保守Y=1.0"): ("#2a78d6", ":"),
                                 ("原版（等权）", "同学FIM原式(参与率截断100%)"): ("#2a78d6", "--"),
                                 ("原版（等权）", "主口径Y=0.5+开盘成交量按ADV的10%"): ("#eb6834", "-"),
                                 ("动量组合与小盘均市值加权", "主口径Y=0.5"): ("#1baf7a", "-"),
                                 ("动量组合与小盘均市值加权", "同学FIM原式(参与率截断100%)"): ("#1baf7a", "--")}.items():
        g = D[(D["部分"].isna()) & (D["组合"] == cmb) & (D["模型"] == mdl)] if "组合" in D else None
        if g is None or g.empty:
            continue
        ax.plot(g["总资金"], g["净夏普"], color=c_, ls=ls, lw=2 if ls == "-" else 1.3, label=f"{cmb}｜{mdl}")
    ax.axhline(0.5 * 1.84, color="#2a78d6", lw=0.6, ls="-.")
    ax.text(3e8, 0.5 * 1.84 + 0.06, "等权原版无成本夏普的一半", fontsize=8, color="#2a78d6")
    ax.set_xscale("log"); ax.set_xlim(1e5, 1e10); ax.set_ylim(-2, 2.0); ax.axhline(0, color="k", lw=0.6)
    ax.set_title("整体策略（44.8/19.2/16/20，2010+）：净夏普 vs 总资金\nIPCA 20% 固定用 CSV 净值，不计借券费")
    ax.set_xlabel("策略总资金（美元）"); ax.set_ylabel("净夏普"); ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(OUTC / "fig_capacity.png", dpi=130); plt.close(fig)
    print("图已存")


if __name__ == "__main__":
    main()
