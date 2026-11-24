"""合并全因子刷新频次扫描 M/SM/W → 全因子×频次表 + 各因子最优频次 + 近年强势高频清单。

只读 results/exp_allfreq_refresh_{M,SM,W}.csv（刷新版，信号在每个调仓日重算，无前视）。
输出：
  exp_allfreq_refresh_merged.csv  长表（因子×频率×全样本/近年/弱段）
  exp_allfreq_best.csv            每因子最优频次（按全样本净夏普）+ 近年/弱段
  exp_recent_strong.csv           近年强势清单（近年净夏普≥0.6 且 全样本或弱段不极差）
用法：py merge_allfreq.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / "results"
FREQS = ["M", "SM", "W"]


def main():
    parts = []
    for f in FREQS:
        p = R / f"exp_allfreq_refresh_{f}.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
        else:
            print(f"[warn] 缺 {p.name}（该档未完成）")
    if not parts:
        print("无任何刷新频次结果，退出"); return
    tbl = pd.concat(parts, ignore_index=True)
    tbl.to_csv(R / "exp_allfreq_refresh_merged.csv", index=False)
    print(f"合并 {len(tbl)} 行（{tbl['因子'].nunique()} 因子 × {tbl['频率'].nunique()} 频次）")

    # 每因子最优频次（按全样本净夏普）
    rows = []
    for fac, g in tbl.groupby("因子"):
        g = g.dropna(subset=["全样本"])
        if g.empty:
            continue
        best = g.loc[g["全样本"].idxmax()]
        row = dict(因子=fac, 最优频次=best["频率"], 全样本=best["全样本"],
                   近年=best["近年"], 弱段=best["弱段"])
        for f in FREQS:
            sub = g[g["频率"] == f]
            row[f"全样本_{f}"] = float(sub["全样本"].iloc[0]) if len(sub) else np.nan
            row[f"近年_{f}"] = float(sub["近年"].iloc[0]) if len(sub) else np.nan
        rows.append(row)
    best = pd.DataFrame(rows).sort_values("全样本", ascending=False)
    best.to_csv(R / "exp_allfreq_best.csv", index=False)
    print("\n=== 各因子最优频次（按全样本净夏普）===")
    print(best[["因子", "最优频次", "全样本", "近年", "弱段"]].round(4).to_string(index=False))

    # 近年强势高频清单（晨审）：近年净夏普≥0.6，且全样本≥0.2（非纯近年噪声）
    strong = tbl[(tbl["近年"] >= 0.6) & (tbl["全样本"] >= 0.2)].copy()
    strong = strong.sort_values("近年", ascending=False)
    strong.to_csv(R / "exp_recent_strong.csv", index=False)
    print("\n=== 近年强势清单（近年≥0.6 且 全样本≥0.2）===")
    print(strong.round(4).to_string(index=False))
    print("\n已存 exp_allfreq_refresh_merged.csv / exp_allfreq_best.csv / exp_recent_strong.csv")


if __name__ == "__main__":
    main()