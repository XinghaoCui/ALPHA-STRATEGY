"""第 3 步：临界资金规模（对数插值）与容量曲线图。读 capacity_grid.csv，写 thresholds.csv、fig_capacity_fiveleg.png。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
g = pd.read_csv(HERE / "capacity_grid.csv")
g["B"] = g["借券口径"].str[:2]
SCEN = {"main": "主口径（Y=0.5）", "Y1": "保守：冲击系数 Y=1", "open10": "小盘开盘只用 ADV 的 10%", "hshalf": "半价差减半"}


def cross(x, y, level):
    """y 随 x 下降，第一次跌破 level 的 x（对 log x 线性插值）。全在 level 之上返回 >最大值。"""
    lx = np.log(x)
    for i in range(1, len(x)):
        if y[i - 1] >= level > y[i]:
            return float(np.exp(lx[i - 1] + (y[i - 1] - level) / (y[i - 1] - y[i]) * (lx[i] - lx[i - 1])))
    return np.nan if y[0] < level else np.inf


rows = []
for s in SCEN:
    for b in ["B0", "B1", "B2", "B3"]:
        z = g[(g["成本口径"] == "zero") & (g["B"] == b)].iloc[0]
        d = g[(g["成本口径"] == s) & (g["B"] == b)].sort_values("总资金")
        x = d["总资金"].values
        rows.append({"成本口径": SCEN[s], "借券口径": d["借券口径"].iloc[0],
                     "无交易成本夏普": z["夏普(相对现金)"],
                     "夏普降到无成本一半_百万美元": cross(x, d["夏普(相对现金)"].values, z["夏普(相对现金)"] / 2) / 1e6,
                     "夏普跌破1_百万美元": cross(x, d["夏普(相对现金)"].values, 1.0) / 1e6,
                     "alpha的t跌破2_百万美元": cross(x, d["t_NW4"].values, 2.0) / 1e6,
                     "alpha归零_百万美元": cross(x, d["FF6_alpha%_NW4"].values, 0.0) / 1e6})
th = pd.DataFrame(rows)
th.to_csv(HERE / "thresholds.csv", index=False)
print(th.round(1).to_string())

# ---------------------------------------------------------------- 图：B2 借券口径下的夏普与 alpha
COL = {"main": "#2a78d6", "Y1": "#eb6834", "open10": "#1baf7a", "hshalf": "#eda100"}
MK = {"main": "o", "Y1": "s", "open10": "^", "hshalf": "D"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e6e5e0"
plt.rcParams.update({"font.family": ["Microsoft YaHei", "Microsoft YaHei UI", "WenQuanYi Zen Hei", "sans-serif"], "font.size": 10})
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)
ref = g[(g["成本口径"] == "flat10") & (g["B"] == "B0")].iloc[0]
for ax, col, ttl, unit in [(axes[0], "夏普(相对现金)", "夏普比率（相对现金）", ""),
                           (axes[1], "FF6_alpha%_NW4", "FF6 年化 alpha（%）", "%")]:
    for s in SCEN:
        d = g[(g["成本口径"] == s) & (g["B"] == "B2")].sort_values("总资金")
        ax.plot(d["总资金"] / 1e6, d[col], color=COL[s], lw=2, marker=MK[s], ms=6,
                markeredgecolor="white", markeredgewidth=1.2, label=SCEN[s])
        dy = {"hshalf": 7, "main": -7}.get(s, 0)
        ax.annotate(SCEN[s], (d["总资金"].iloc[-1] / 1e6, d[col].iloc[-1]), xytext=(7, dy),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.axhline(ref[col], color=MUTED, lw=1, ls="--")
    ax.annotate(f"原文口径（单边 10bp + 他的借券设定）{ref[col]:.2f}{unit}", (1400, ref[col]), xytext=(0, 5),
                textcoords="offset points", fontsize=8.5, color=MUTED, ha="right")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xscale("log"); ax.set_xlim(0.8, 1400)
    ax.minorticks_off(); ax.set_xticks([1, 3, 10, 30, 50, 100, 300]); ax.set_xticklabels(["1", "3", "10", "30", "50", "100", "300"])
    ax.set_xlabel("总资金（百万美元，对数刻度）", color=MUTED)
    ax.set_title(ttl, loc="left", color=INK, fontsize=11)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED)
axes[0].legend(loc="lower left", frameon=False, fontsize=8.5)
fig.suptitle("五部分策略的容量：价差 + 平方根冲击成本，借券费按中档 35/100/200bp 和实际空头分布（2015-02 至 2025-12，131 个月）",
             x=0.01, ha="left", fontsize=10.5, color=INK)
fig.tight_layout()
fig.savefig(HERE / "fig_capacity_fiveleg.png")
print("saved")
