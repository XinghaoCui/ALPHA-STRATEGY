"""出图（只读本目录已存的 CSV，不重算任何结果）。配色：参考调色板前三个类别色 + 灰色作参照线。"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

from lib import OUT               # noqa: E402

plt.rcParams.update({"font.sans-serif": ["WenQuanYi Zen Hei", "Microsoft YaHei", "DejaVu Sans"],
                     "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8984", "axes.labelcolor": "#52514e", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                     "font.size": 9})
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9993"
INK = "#0b0b0b"


def fig_alpha():
    A = pd.read_csv(OUT / "alpha_all.csv")
    A = A[(A.NW滞后 == 4) & (A.K == 5) & (A.ver == "A") & (A.窗口 == "2010+")]
    specs = ["a", "b0", "b", "c", "cb"]
    lab = {"a": "(a)\n18", "b0": "(b0)\n+中期动量\n+长期反转", "b": "(b)\n+52周新高", "c": "(c)\n+日内\n+隔夜",
           "cb": "(c+β)\n+市场beta"}
    sers = [("UMD", "FF 的 UMD"), ("core_gross_unhedged", "动量组合 毛多空（未对冲）"),
            ("core_net", "动量组合 净收益"), ("total_new", "整体策略")]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.8), sharey=True)
    for ax, (s, title) in zip(axs, sers):
        x = A[A.序列 == s].set_index("spec").loc[specs]
        ax.bar(range(5), x["alpha年化"], color=BLUE, width=0.62, edgecolor="white", linewidth=2)
        for i, (v, t) in enumerate(zip(x["alpha年化"], x["t"])):
            ax.text(i, v + (0.3 if v >= 0 else -0.3), f"{v:.1f}\n(t={t:.1f})", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=7.5, color=INK)
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_xticks(range(5)); ax.set_xticklabels([lab[s_] for s_ in specs], fontsize=7.5)
        ax.set_title(title, fontsize=10, color=INK); ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("IPCA K=5 alpha，年化 %")
    axs[0].set_ylim(-6, 13.5)
    fig.suptitle("实验 1：加入不同特征后的 IPCA alpha（2010-01 至 2025-12 持有月，Γ 全样本，NW 滞后 4）",
                 fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(OUT / "fig_alpha_specs.png", dpi=140); plt.close(fig)


def fig_beta():
    D = pd.read_csv(OUT / "beta_deciles.csv")
    D = D[D.窗口 == "2010+"]
    sig = [("mom", "12-1 动量"), ("high52w", "52 周新高"), ("intra_mom", "日内动量"), ("on_mom", "12 个月隔夜收益"),
           ("core_comp", "动量组合复合信号")]
    fig, axs = plt.subplots(1, 5, figsize=(14, 3.4), sharey=True)
    for ax, (s, title) in zip(axs, sig):
        x = D[D.信号 == s].set_index("组")
        ax.plot(x.index, x["real_mkt"], color=BLUE, lw=2, marker="o", ms=4, label="下月实现（日度 Dimson）")
        ax.plot(x.index, x["pred_mkt|cbB"], color=ORANGE, lw=2, marker="o", ms=4, label="IPCA 预测（c+β，Γ 只用 2010 前）")
        ax.set_title(title, fontsize=10, color=INK); ax.set_xticks([1, 5, 10]); ax.set_xlabel("十分组（1=信号最低）")
    axs[0].set_ylabel("等权十分组的市场 beta")
    axs[0].legend(fontsize=7.5, loc="upper center", frameon=False)
    fig.suptitle("实验 1：按信号分组后，下个月的市场 beta（2010+ 平均）", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(OUT / "fig_beta_deciles.png", dpi=140); plt.close(fig)


def fig_hedge():
    M = pd.read_csv(OUT / "hedge_monthly.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(M.index, M["real_beta_dimson"].rolling(6, min_periods=3).mean(), color=GRAY, lw=1.2,
            label="下月实现 beta（日度 Dimson，6 个月平滑）")
    ax.plot(M.index, M["beta|现状(滚动36月)"], color=ORANGE, lw=2, label="现状：36 个月滚动 beta")
    ax.plot(M.index, M["beta|IPCA(主)"], color=BLUE, lw=2, label="IPCA 条件 beta（Γ 只用 2010 年前）")
    ax.axvline(pd.Timestamp("2010-01-01"), color="#52514e", ls="--", lw=0.8)
    ax.text(pd.Timestamp("2010-03-01"), 0.88, "左：Γ 样本内 | 右：样本外", fontsize=8, color="#52514e")
    ax.axhline(0, color="#52514e", lw=0.6)
    ax.set_ylabel("动量组合（未缩放）对市场的 beta")
    ax.set_title("实验 2：对冲比率与事后实现的 beta", fontsize=11, color=INK)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "fig_hedge_beta.png", dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4))
    for c, col, nm in [("net10bp|现状(滚动36月)", ORANGE, "现状：滚动 beta 对冲"), ("net10bp|IPCA(主)", BLUE, "IPCA beta 对冲（主变体）"),
                       ("net10bp|平均(稳健)", AQUA, "两者平均（稳健性变体）")]:
        y = M[c].loc["2010-01-01":]
        ax.plot(y.index, (1 + y).cumprod(), color=col, lw=2, label=nm)
    ax.set_yscale("log"); ax.set_ylabel("净值（对数坐标）")
    ax.set_title("实验 2：动量组合净值，10bp + 期货成本，2010-01 起", fontsize=11, color=INK)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "fig_hedge_cum.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    fig_alpha(); fig_beta(); fig_hedge()
