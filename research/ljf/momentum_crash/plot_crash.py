"""作图：读取 momentum_crash.py 导出的 monthly_series.csv。
图1 cum_returns.png：UMD（1973-07 起）与 core（2004-02 起）V0/V1/V2 累计收益（对数轴），灰底为 I_B=1 月份。
图2 bear_rebound_zoom.png：2008-07~2010-06（DM 样本内）与 2022-07~2023-12（样本外唯一一次）熊市窗口放大。
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": ["WenQuanYi Zen Hei", "sans-serif"],
                     "axes.unicode_minus": False, "font.size": 10})
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {"V0": "#2a78d6", "V1": "#eb6834", "V2": "#1baf7a", "raw": "#9a9993"}
NAME = {"V0": "V0 目标波动(现状)", "V1": "V1 DM 动态权重", "V2": "V2 熊市高波减半", "raw": "UMD 原始(不缩放)"}

S = pd.read_csv(HERE / "monthly_series.csv", index_col=0, parse_dates=True)
S["rm"] = pd.PeriodIndex(S["ret_month"], freq="M").to_timestamp(how="end").normalize()


def style(ax):
    ax.set_facecolor(SURF)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def shade_bear(ax, D):
    ib = D["I_B"].fillna(0).values == 1
    x = D["rm"].values
    i = 0
    while i < len(ib):
        if ib[i]:
            j = i
            while j + 1 < len(ib) and ib[j + 1]:
                j += 1
            ax.axvspan(x[i] - np.timedelta64(31, "D"), x[j], color="#ecebe6", lw=0, zorder=0)
            i = j + 1
        else:
            i += 1


def cum_panel(ax, D, cols, title, log=True, label_end=True):
    style(ax); shade_bear(ax, D)
    ends = []
    for key, c in cols.items():
        s = D[c].fillna(0)
        curve = np.r_[1.0, (1 + s.values).cumprod()]
        x = np.r_[D["rm"].values[0] - np.timedelta64(31, "D"), D["rm"].values]
        ax.plot(x, curve, color=COL[key], lw=2 if key != "raw" else 1.5, label=NAME[key], zorder=3)
        ends.append((curve[-1], key))
    if log:
        ax.set_yscale("log")
    if label_end:
        ax.figure.canvas.draw()
        tr = ax.transData
        pts = sorted([(tr.transform((matplotlib.dates.date2num(x[-1]), v))[1], v, key) for v, key in ends])
        placed = []
        for py, v, key in pts:          # 自下而上，至少间隔 11 像素，避免标签重叠
            py2 = max(py, placed[-1] + 11) if placed else py
            placed.append(py2)
            ax.annotate(f"{v:.1f}x" if log else f"{v:.2f}", (x[-1], v), xytext=(4, (py2 - py) * 72 / ax.figure.dpi),
                        textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_ylabel("累计净值（起点=1）", color=INK2)


# ---------------- 图1
U = S.dropna(subset=["umd_V0", "umd_V1", "umd_V2"]).copy()
C = S.dropna(subset=["core_V0", "core_V1", "core_V2"]).copy()
fig, axes = plt.subplots(2, 1, figsize=(10, 9), facecolor=SURF)
cum_panel(axes[0], U, {"raw": "umd", "V0": "umd_V0", "V1": "umd_V1", "V2": "umd_V2"},
          "长历史 UMD 动量因子，1973-07 至 2025-12（毛收益，V1 缩放到与 V0 同波动）")
cum_panel(axes[1], C, {"V0": "core_V0", "V1": "core_V1", "V2": "core_V2"},
          "core 动量组合，2004-02 至 2025-12（净收益，含换手成本与仓位变化成本）")
axes[0].legend(loc="upper left", frameon=False, fontsize=9)
fig.text(0.01, 0.005, "灰底 = 熊市状态 I_B=1（过去 24 个月市场累计收益 < 0，t 时点已知）。对数纵轴。",
         color=INK2, fontsize=9)
fig.tight_layout(rect=(0, 0.02, 0.97, 1))
fig.savefig(HERE / "cum_returns.png", dpi=150, facecolor=SURF)

# ---------------- 图2
wins = [("2008-07-01", "2010-06-30", "2008-07 至 2010-06（DM 论文样本内）"),
        ("2022-07-01", "2023-12-31", "2022-07 至 2023-12（论文样本外唯一的熊市期）")]
fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor=SURF)
for j, (a, b, lab) in enumerate(wins):
    for i, (D, cols, nm) in enumerate([(S, {"raw": "umd", "V0": "umd_V0", "V1": "umd_V1", "V2": "umd_V2"}, "UMD"),
                                       (S, {"V0": "core_V0", "V1": "core_V1", "V2": "core_V2"}, "core")]):
        DD = D[(D["rm"] >= a) & (D["rm"] <= b)].copy()
        cum_panel(axes[i, j], DD, cols, f"{nm}：{lab}", log=False)
        axes[i, j].tick_params(axis="x", labelrotation=30)
axes[0, 0].legend(loc="lower left", frameon=False, fontsize=9)
fig.text(0.01, 0.005, "灰底 = I_B=1。2009 年 3-5 月是熊市中的市场急涨（熊市反弹），动量空头端（过去的输家）暴涨，动量组合崩溃。",
         color=INK2, fontsize=9)
fig.tight_layout(rect=(0, 0.02, 0.98, 1))
fig.savefig(HERE / "bear_rebound_zoom.png", dpi=150, facecolor=SURF)
print("ok")
