"""第 4 步：给 K=5 的 IPCA 因子起名用的诊断。

每个因子输出：
  - Γ 该列绝对值最大的 4 个特征（带符号）。Γ 说明“哪些特征决定股票在该因子上的暴露”；
  - 因子收益与 18 个单特征管理组合收益的相关系数（最大的 3 个）；
  - 因子收益与 FF6 因子（同区间对齐）的相关系数；
  - 年化均值、波动、夏普（全样本）。
注意：alpha 和 R² 只取决于 Γ 张成的空间；单个因子的方向、系数会随旋转变化，不要跨设定比较单个因子的符号。
输出：factor_names_K5.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, "/path/to/quant_lab/class/analysis")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from alpha_regs import ff_forward          # noqa: E402
from ff6_alpha import FACTORS              # noqa: E402

OUT = Path(__file__).resolve().parent


def main():
    F = ff_forward()
    cp = pd.read_csv(OUT / "char_portfolios.csv", index_col=0, parse_dates=True)
    rows = []
    for spec in ["nc", "c"]:
        for ver in ["A", "B"]:
            G = pd.read_csv(OUT / f"gamma_K5_{spec}_{ver}.csv", index_col=0)
            fac = pd.read_csv(OUT / f"factors_{spec}_{ver}.csv", index_col=0, parse_dates=True)
            for k in range(5):
                f = fac[f"K5_F{k+1}"]
                g = G[f"F{k+1}"]
                top = g.reindex(g.abs().sort_values(ascending=False).index)[:4]
                cc = cp.corrwith(f)
                cc = cc.reindex(cc.abs().sort_values(ascending=False).index)[:3]
                fc = F[FACTORS].corrwith(f)
                ann, vol = f.mean() * 12, f.std() * np.sqrt(12)
                rows.append(dict(
                    特征设定=spec, 版本=ver, 因子=f"F{k+1}",
                    Gamma最大4项=", ".join(f"{i}{v:+.2f}" for i, v in top.items()),
                    相关最高特征组合=", ".join(f"{i}{v:+.2f}" for i, v in cc.items()),
                    **{f"corr_{x}": fc[x] for x in FACTORS},
                    年化均值=ann, 年化波动=vol, 夏普=ann / vol))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "factor_names_K5.csv", index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_colwidth", 80)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
