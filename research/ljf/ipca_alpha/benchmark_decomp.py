"""补充诊断（README 第 5 节引用的数字都出自这里）。

1) benchmark_pricing_K5.csv：K=5 IPCA 因子能否定价 FF 因子与 mom/rev 特征组合（alpha、t、R²）。
2) mean_decomp_K5.csv：2010+ 策略平均收益 = alpha + sum_k b_k * mean(f_k)，逐因子贡献（年化 %）。
   同时对 FF6 做同样拆解，用于解释 IPCA 与 FF6 alpha 的差别。
3) factor_means_2010.csv：K=5 因子 2010+ 年化均值与夏普。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, "/path/to/quant_lab/class/analysis")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ff6_alpha import regress, FACTORS     # noqa: E402
from alpha_regs import ff_forward, SERIES, COLS   # noqa: E402

OUT = Path(__file__).resolve().parent
END = "2025-11-28"


def main():
    F = ff_forward()
    cp = pd.read_csv(OUT / "char_portfolios.csv", index_col=0, parse_dates=True)
    s = pd.read_csv(SERIES, index_col=0, parse_dates=True)
    rows, dec, fm = [], [], []
    for spec in ["nc", "c"]:
        for ver in ["A", "B"]:
            fac = pd.read_csv(OUT / f"factors_{spec}_{ver}.csv", index_col=0, parse_dates=True)
            X = fac[[f"K5_F{k}" for k in range(1, 6)]]
            X.columns = [f"F{k}" for k in range(1, 6)]
            for nm, y in [("UMD", F["umd"]), ("HML", F["hml"]), ("RMW", F["rmw"]), ("SMB", F["smb"]),
                          ("CMA", F["cma"]), ("mom特征组合", cp["mom"]), ("rev特征组合", cp["rev"])]:
                for w, a in [("2010+", "2010-01-01"), ("2002+", "2002-01-01")]:
                    yy = y.loc[a:END].dropna()
                    r = regress(yy, X, 4)
                    rows.append(dict(特征设定=spec, 版本=ver, 被解释=nm, 窗口=w, N月=r["N月"],
                                     原始年化均值pct=yy.mean() * 1200, alpha年化pct=r["alpha年化%"],
                                     t=r["t(alpha)"], R2=r["R2"]))
            s10 = s.loc["2010-01-01":]
            X10 = X.loc[s10.index]
            for k in X10.columns:
                f = X10[k]
                fm.append(dict(特征设定=spec, 版本=ver, 因子=k, 年化均值pct=f.mean() * 1200,
                               夏普=f.mean() / f.std() * np.sqrt(12)))
            for c in COLS:
                y = s10[c].dropna()
                r = regress(y, X, 4)
                row = dict(模型=f"IPCA_{spec}_{ver}_K5", 序列=c, 年化均值pct=y.mean() * 1200,
                           alpha年化pct=r["alpha年化%"])
                for k in X.columns:
                    row[f"贡献_{k}"] = r[f"b_{k}"] * X.loc[y.index, k].mean() * 1200
                dec.append(row)
    s10 = s.loc["2010-01-01":]
    for c in COLS:
        y = s10[c].dropna()
        r = regress(y, F[FACTORS], 4)
        row = dict(模型="FF6", 序列=c, 年化均值pct=y.mean() * 1200, alpha年化pct=r["alpha年化%"])
        for k in FACTORS:
            row[f"贡献_{k}"] = r[f"b_{k}"] * F.loc[y.index, k].mean() * 1200
        dec.append(row)
    pd.set_option("display.width", 250)
    b = pd.DataFrame(rows); b.to_csv(OUT / "benchmark_pricing_K5.csv", index=False)
    d = pd.DataFrame(dec); d.to_csv(OUT / "mean_decomp_K5.csv", index=False)
    m = pd.DataFrame(fm); m.to_csv(OUT / "factor_means_2010.csv", index=False)
    print(b[(b.版本 == "A")].round(2).to_string(index=False))
    print(d[d.模型.isin(["IPCA_c_A_K5", "IPCA_nc_A_K5", "FF6"])].round(2).to_string(index=False))
    print(m[m.版本 == "A"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
