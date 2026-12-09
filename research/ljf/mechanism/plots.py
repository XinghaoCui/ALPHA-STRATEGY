"""根据各拆解输出的 CSV 画图（PNG，供幻灯片使用）。不读原始数据。"""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": ["Microsoft YaHei UI", "WenQuanYi Zen Hei Mono", "sans-serif"],
                     "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.edgecolor": "#8a8984",
                     "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
C1, C2, C3, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"


def cum(y):
    return (1 + y.fillna(0)).cumprod()


def fig_legs():
    S = pd.read_csv(OUT / "a1_legs_monthly.csv", index_col=0, parse_dates=True)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, nm, title in [(axs[0], "core", "动量组合：两端各自相对池子等权的累计超额"),
                          (axs[1], "smallcap", "小盘隔夜反转：两端各自相对池子等权的累计超额")]:
        a = cum(S[f"{nm}_long_minus_pool"].dropna()); b = cum(S[f"{nm}_pool_minus_short"].dropna())
        ax.plot(a.index, a, color=C1, lw=2, label="做多端 − 池子")
        ax.plot(b.index, b, color=C2, lw=2, label="池子 − 做空端")
        ax.text(a.index[-1], a.iloc[-1], " 做多端", color="#52514e", va="center", fontsize=9)
        ax.text(b.index[-1], b.iloc[-1], " 做空端", color="#52514e", va="center", fontsize=9)
        ax.axhline(1, color=GRAY, lw=0.8)
        ax.set_title(title, fontsize=11); ax.set_ylabel("累计净值（起点 = 1）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig1_legs.png", dpi=150); plt.close(fig)


def fig_subgroups():
    T = pd.read_csv(OUT / "a2_subgroups_table.csv")
    T = T[(T["窗口"] == "全样本") & (T["组"].isin(["G1(低)", "G2", "G3(高)"]))]
    jobs = [("core", c) for c in ["规模", "换手率", "总波动率", "上市年限", "价格"]] + [("smallcap", "规模"), ("smallcap", "换手率")]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    x = np.arange(len(jobs)); w = 0.26
    for gi, (g, col) in enumerate([("G1(低)", "#a9c9ef"), ("G2", "#6aa1e2"), ("G3(高)", C1)]):
        vals = [T[(T["组合"] == s) & (T["特征"] == c) & (T["组"] == g)]["alpha年化%"].iloc[0] for s, c in jobs]
        ts = [T[(T["组合"] == s) & (T["特征"] == c) & (T["组"] == g)]["t(alpha)"].iloc[0] for s, c in jobs]
        bars = ax.bar(x + (gi - 1) * w, vals, w - 0.02, color=col, label={"G1(低)": "特征最低三分之一", "G2": "中间", "G3(高)": "特征最高三分之一"}[g])
        for xi, v, t in zip(x + (gi - 1) * w, vals, ts):
            ax.text(xi, v + 0.4 if v >= 0 else v - 0.4, f"{t:.1f}", va="bottom" if v >= 0 else "top", ha="center", fontsize=7, color="#52514e")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([("动量 · " if s == "core" else "小盘反转 · ") + c for s, c in jobs], fontsize=9)
    ax.set_ylabel("FF6 alpha（年化 %）"); ax.set_title("按特征三分组后组内十分位多空的 FF6 alpha（2001–2025，柱上数字为 t 值）", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(); fig.savefig(OUT / "fig2_subgroups.png", dpi=150); plt.close(fig)


def fig_daynight():
    T = pd.read_csv(OUT / "a3_daynight_table.csv")
    T = T[(T["口径"] == "主口径") & (T["端"] == "多空") & (T["窗口"] == "全样本")]
    E = pd.read_csv(OUT / "a6_daynight_by_signal.csv")
    E = E[E["窗口"] == "全样本"]
    groups = [("动量组合（合成）", T[T["组合"] == "core"].set_index("部分")["年化均值%"]),
              ("其中：只用12-1动量", E[E["信号"] == "12-1动量"].set_index("部分")["年化均值%"].rename({"overnight": "隔夜", "intraday": "日内", "total": "合计"})),
              ("其中：只用日内动量", E[E["信号"] == "日内动量"].set_index("部分")["年化均值%"].rename({"overnight": "隔夜", "intraday": "日内", "total": "合计"})),
              ("其中：只用52周新高", E[E["信号"] == "52周新高"].set_index("部分")["年化均值%"].rename({"overnight": "隔夜", "intraday": "日内", "total": "合计"})),
              ("小盘隔夜反转", T[T["组合"] == "smallcap"].set_index("部分")["年化均值%"])]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(groups)); w = 0.26
    for i, (part, col) in enumerate([("隔夜", C2), ("日内", C1), ("合计", GRAY)]):
        vals = [g[1][part] for g in groups]
        ax.bar(x + (i - 1) * w, vals, w - 0.02, color=col, label=part)
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + (1 if v >= 0 else -3.5), f"{v:.0f}", ha="center", fontsize=8, color="#52514e")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax.set_ylabel("多空收益，年化 %"); ax.set_title("持有期多空收益拆成隔夜与日内（2001–2025，毛收益、未对冲）", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig3_daynight.png", dpi=150); plt.close(fig)


def fig_industry():
    S = pd.read_csv(OUT / "a4_industry_monthly.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    for c, col, lab in [("原版", C1, "原版"), ("行业中性版", C3, "行业中性版"), ("纯行业动量B(行业12-1市值加权)", C2, "纯行业动量")]:
        y = cum(S[c].dropna())
        ax.plot(y.index, y, color=col, lw=2, label=lab)
        ax.text(y.index[-1], y.iloc[-1], " " + lab, color="#52514e", va="center", fontsize=9)
    ax.axhline(1, color=GRAY, lw=0.8)
    ax.set_ylabel("累计净值（起点 = 1）"); ax.set_title("原版、行业中性版与纯行业动量（12-1 市值加权）的累计毛收益", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig4_industry.png", dpi=150); plt.close(fig)


def fig_smallcap_dd():
    R = pd.read_csv(OUT / "rebuild_monthly.csv", index_col=0, parse_dates=True)
    st = pd.read_csv(OUT / "a5_states_monthly.csv", index_col=0, parse_dates=True)
    y = R["smallcap_net"].dropna()
    c = cum(y); dd = c / c.cummax() - 1
    fig, ax = plt.subplots(figsize=(10, 3.6))
    hv = st["D_高波动"].reindex(y.index)
    for t, v in hv.items():
        if v == 1:
            ax.axvspan(t, t + pd.offsets.MonthEnd(1), color="#efeeea", lw=0)
    ax.fill_between(dd.index, dd * 100, 0, color=C2, alpha=0.35, lw=0)
    ax.plot(dd.index, dd * 100, color=C2, lw=1.5)
    ax.set_ylabel("距前高回撤 %"); ax.set_title("小盘隔夜反转（净）回撤；灰底 = 建仓时上月市场波动高于历史中位数", fontsize=11)
    i = dd.idxmin(); ax.annotate(f"{dd.min() * 100:.0f}%（建仓月 {i:%Y-%m}）", (i, dd.min() * 100), xytext=(-170, -4),
                                 textcoords="offset points", fontsize=9, color="#52514e")
    fig.tight_layout(); fig.savefig(OUT / "fig5_smallcap_drawdown.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    fig_legs(); fig_subgroups(); fig_daynight(); fig_industry(); fig_smallcap_dd()
    print("图已生成")
