"""Generate the paired weight and net-wealth exhibits from audited outputs."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parent / "out"


def main():
    check = json.loads((OUT / "audit.json").read_text(encoding="utf8"))
    raw = (OUT / "manifest.json").read_bytes()
    if check["status"] != "PASS" or hashlib.sha256(raw).hexdigest() != check["manifest_hash"]:
        raise ValueError("未通过独立复算")
    for name, sha in json.loads(raw)["outputs"].items():
        if hashlib.sha256((OUT / name).read_bytes()).hexdigest() != sha:
            raise ValueError(name)
    m = pd.read_csv(OUT / "monthly.csv", parse_dates=["formation_date"])
    m = m[(m.core_id == "core") & (m.bp == 10)]
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False, "font.size": 11, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#cbd5e1", "text.color": "#14364a",
        "axes.titleweight": "bold"})
    fig, ax = plt.subplots(2, 2, figsize=(13, 7), layout="constrained", sharey="row")
    fig.suptitle("同一笔 IBES 持仓预算，用谁的波动率来算？", fontsize=18, fontweight="bold")
    for col, (pool, label) in enumerate((("wq40Q", "历史 WQ40 参照池"), ("pit", "当时可知的 WQ40 参照池"))):
        top, bottom = ax[:, col]
        top.set_title(label, pad=10)
        for source, tag, color in (("small", "沿用小盘波动", "#9b6234"), ("ibes", "使用 IBES 波动", "#007b77")):
            g = m[(m.pool == pool) & (m.source == source)].sort_values("formation_date")
            w = g.weight_ibes * 100
            top.step(g.formation_date, w, where="post", color=color, lw=2,
                     label=f"{tag}  均值 {w.mean():.2f}%")
            wealth = (1 + g.v10).cumprod()
            dates = pd.to_datetime(g.month + "-01") + pd.offsets.MonthEnd(0)
            bottom.plot(dates, wealth, color=color, lw=2, label=f"{tag}  期末 {wealth.iloc[-1]:.3f}")
        for axis in (top, bottom):
            axis.grid(axis="y", alpha=.2)
            axis.legend(frameon=False, loc="best", fontsize=10)
        bottom.set_xlabel("收益实现月  ·  2015 年 2 月至 2025 年 11 月")
    ax[0, 0].set_ylabel("IBES 占五腿预算（%，按形成月）")
    ax[1, 0].set_ylabel("V10 扣费净值（起始资金为 1）")
    fig.savefig(OUT / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
