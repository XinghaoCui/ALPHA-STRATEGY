"""实验 1 第 1 步：估计各特征设定的 IPCA（K=3..6，版本 A/B），保存 Γ 与因子收益。

设定见 lib.SPECS：a（原 18）、b0（+中期动量、长期反转）、b（再 +52 周新高，即 KMP 过去收益类特征补齐）、
c（再 +日内动量、12 个月隔夜收益）、cb（再 +过去一年市场 beta）。全部带常数列（KPS/KMP 做法）。
所有设定用同一批股票-月（zpanel 中 t+1 收益存在的 788,828 行）。

另做复现检查：用 ipca_alpha 的旧面板 z18.parquet、同一 fit 函数，K=5 版本 A，看因子是否与 ipca_alpha 的 factors_c_A.csv 张成同一空间。
输出：gamma_long.csv、factors_{spec}_{ver}.csv、fit_diagnostics.csv、repro_check.txt
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from lib import OUT, SPECS, B_CUTOFF, load_z, fit, month_blocks, factor_returns

KS = [3, 4, 5, 6]


def repro():
    old = pd.read_parquet("/tmp/ljf/"
                          "scratchpad/ipca_cache/z18.parquet")
    old["const"] = 1.0
    cols = SPECS["a"]
    G, _ = fit(old, cols, 5)
    F, _ = factor_returns(G, month_blocks(old, cols))
    ref = pd.read_csv("/path/to/quant_lab/class/analysis/ipca_alpha/factors_c_A.csv", index_col=0, parse_dates=True)
    ref = ref[[f"K5_F{k}" for k in range(1, 6)]].reindex(F.index)
    # 两组因子是否张成同一空间：互相回归的 R²
    import statsmodels.api as sm
    r2 = [sm.OLS(F[c], sm.add_constant(ref)).fit().rsquared for c in F.columns]
    return f"旧面板 z18 + 本目录 fit()，c/A/K=5：本目录因子对 ipca_alpha 因子回归 R² = {np.round(r2, 6).tolist()}"


def main():
    t0 = time.time()
    msg = repro()
    print(msg, flush=True)
    (OUT / "repro_check.txt").write_text(msg + "\n")
    z = load_z()
    zest = z[z["has_ret"]].reset_index(drop=True)
    print(f"估计样本 {len(zest)} 行，{zest['t'].nunique()} 月", flush=True)
    gam, diag = [], []
    for spec, cols in SPECS.items():
        blocks = month_blocks(zest, cols)
        for ver, zz in [("A", zest), ("B", zest[zest["t"] <= B_CUTOFF])]:
            allF = {}
            for K in KS:
                t1 = time.time()
                G, Fp = fit(zz, cols, K)
                F, cond = factor_returns(G, blocks)
                gap = float((F.loc[Fp.index] - Fp).abs().max().max())
                diag.append(dict(spec=spec, ver=ver, K=K, L=len(cols), n_months_fit=zz["t"].nunique(),
                                 max_abs_gap_vs_pkg=gap, max_cond=cond,
                                 orth_err=float(np.abs(G.T @ G - np.eye(K)).max()), secs=time.time() - t1))
                print(f"{spec}/{ver}/K={K}: gap {gap:.1e} cond {cond:.1f} {time.time()-t1:.0f}s", flush=True)
                for k in range(K):
                    allF[f"K{K}_F{k+1}"] = F[f"F{k+1}"]
                for li, c in enumerate(cols):
                    for k in range(K):
                        gam.append(dict(spec=spec, ver=ver, K=K, factor=f"F{k+1}", char=c, gamma=G[li, k]))
            pd.DataFrame(allF).to_csv(OUT / f"factors_{spec}_{ver}.csv")
    pd.DataFrame(gam).to_csv(OUT / "gamma_long.csv", index=False)
    pd.DataFrame(diag).to_csv(OUT / "fit_diagnostics.csv", index=False)
    print(f"完成 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
