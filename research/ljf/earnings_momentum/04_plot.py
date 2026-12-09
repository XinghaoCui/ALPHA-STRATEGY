"""累计净收益图：(a) EM 单独、(c) 替换、(e) 现状 core、价格动量 12-1 单独。共同窗口，左 10bp、右现实成本。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "Source Han Sans SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
M = pd.read_csv(HERE / "monthly_series.csv", index_col=0, parse_dates=True)
common = M[[f"{k}__net10" for k in "abcde"]].dropna().index
S = [("e", "(e) 现状 core", "#2a78d6"), ("c", "(c) 用 EM 替换 12-1 动量", "#eb6834"),
     ("a", "(a) EM 单独", "#1baf7a"), ("p", "价格动量 12-1 单独", "#eda100")]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, facecolor="#fcfcfb")
for ax, (col, title) in zip(axes, [("net10", "单边 10bp"), ("net_iii", "现实成本（1000 万美元，含中档借券费）")]):
    ax.set_facecolor("#fcfcfb")
    for k, lab, c in S:
        y = M[f"{k}__{col}"].reindex(common)
        # 持有月 = 建仓日 t 的下一个月，横轴按持有月末画
        x = (y.index.to_period("M") + 1).to_timestamp(how="end")
        cum = (1 + y).cumprod()
        ax.plot(x, cum, color=c, lw=2, label=lab)
        ax.annotate(f"{cum.iloc[-1]:.1f}", (x[-1], cum.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=9, color="#52514e")
    ax.set_yscale("log")
    ax.set_title(title, fontsize=11, color="#0b0b0b")
    ax.grid(True, which="major", color="#e6e5e1", lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(colors="#52514e")
axes[0].set_ylabel("1 美元的累计净值（对数坐标）", color="#52514e")
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
fig.suptitle(f"盈利动量与价格动量：累计净收益（持有月 {(common[0].to_period('M') + 1)} 至 {(common[-1].to_period('M') + 1)}，"
             "均已对冲市场并缩放到 12% 目标波动）", fontsize=11.5, color="#0b0b0b")
fig.tight_layout()
fig.savefig(HERE / "fig_cumulative.png", dpi=150, facecolor=fig.get_facecolor())
print("saved")
