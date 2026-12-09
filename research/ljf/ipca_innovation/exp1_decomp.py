"""实验 1 补充：吸收是由哪个因子完成的？（K=5，版本 A；均为聚合量）

1. Γ 表：设定 a、b、c 的 K=5 Γ（加粗阈值在 README 里说明）。
2. 均值拆解：序列均值 = alpha + Σ_k 暴露_k × 因子均值_k，逐因子列出贡献。
3. 去掉单个特征再估（留一法，只对 c 的 7 个过去收益类特征）：看是哪一个特征让 alpha 消失。
输出：gamma_K5_{a,b,c}_A.csv、decomp_K5.csv、leave_one_out_K5.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lib import OUT, SPECS, load_z, fit, month_blocks, factor_returns, nw

S = pd.read_csv(OUT / "exp1_series.csv", index_col=0, parse_dates=True)
SER = ["UMD", "mom_q5q1", "core_gross_unhedged", "core_net"]


def main():
    g = pd.read_csv(OUT / "gamma_long.csv")
    for sp in ["a", "b", "c", "cb"]:
        x = g[(g.spec == sp) & (g.ver == "A") & (g.K == 5)].pivot(index="char", columns="factor", values="gamma")
        x.loc[SPECS[sp]].to_csv(OUT / f"gamma_K5_{sp}_A.csv")
    rows = []
    for sp in ["a", "b", "c"]:
        Fac = pd.read_csv(OUT / f"factors_{sp}_A.csv", index_col=0, parse_dates=True)
        X = Fac[[f"K5_F{k}" for k in range(1, 6)]]
        X.columns = [f"F{k}" for k in range(1, 6)]
        for s in SER:
            for win, y in [("2010+", S[s].dropna().loc["2010-01-01":]), ("全期", S[s].dropna())]:
                r = nw(y, X.reindex(y.index), 4)
                row = dict(spec=sp, 序列=s, 窗口=win, 均值=y.mean() * 1200, alpha=r.params["const"] * 1200,
                           t_alpha=r.tvalues["const"], R2=r.rsquared)
                for f in X.columns:
                    fm = X[f].reindex(y.index).mean() * 1200
                    row[f"暴露_{f}"] = r.params[f]; row[f"t_{f}"] = r.tvalues[f]
                    row[f"因子均值_{f}"] = fm; row[f"贡献_{f}"] = r.params[f] * fm
                rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "decomp_K5.csv", index=False)

    # 留一法
    z = load_z(); zest = z[z["has_ret"]].reset_index(drop=True)
    out = []
    base = SPECS["c"]
    drops = [None, "high52w", "intra_mom", "on_mom", "int_mom", "lt_rev", "mom", "rev"]
    for dr in drops:
        cols = [c for c in base if c != dr]
        G, _ = fit(zest, cols, 5)
        Fz, _ = factor_returns(G, month_blocks(zest, cols))
        for s in SER:
            for win, y in [("2010+", S[s].dropna().loc["2010-01-01":]), ("全期", S[s].dropna())]:
                r = nw(y, Fz.reindex(y.index), 4)
                out.append(dict(去掉=dr or "（不去，=c）", 序列=s, 窗口=win, alpha=r.params["const"] * 1200,
                                t=r.tvalues["const"], R2=r.rsquared))
        print("去掉", dr, "完成", flush=True)
    pd.DataFrame(out).to_csv(OUT / "leave_one_out_K5.csv", index=False)


if __name__ == "__main__":
    main()
