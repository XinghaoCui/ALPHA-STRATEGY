# -*- coding: utf-8 -*-
"""用同事提交的回归代码（aptree baseline.regression，QR-HAC）测新基线三基准 alpha。

数据：新基线收益=adoption_monthly_*.csv（H8 落盘）；AP10_B/IPCA 因子=同事归档 CSV；
FF6=本地 ff_fivefactors 日度复利（同事官方月频 zip 未入库，vintage 差异披露）。
不重跑回测；回归函数直接 import 同事 baseline.regression（其 alpha_table 锁131月，
底层 regression 不锁窗，故用底层）。与 adoption_ff6/ipca_alpha 交叉校验。
用法：PYTHONIOENCODING=utf-8 py -B results/ibes6_baseline_20261209/colleague_code_alpha.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "research" / "aptree_alpha"))
sys.path.insert(0, str(ROOT / "results" / "sharpe_offensive_20261202"))
from baseline import regression as her_regression          # 同事 AP-tree 回归代码
from ff6_fiveleg_exposure import ff6_monthly

WIN = pd.period_range("2015-02", "2025-11", freq="M")
AP = (ROOT / "research" / "aptree_alpha" / "final_research_delivery" / "run_001" /
      "results" / "LEVEL3_REBUILT_AP_FACTORS.csv")
IPCA = (ROOT / "research" / "ipca_alpha" / "final_delivery" / "run_001" /
        "IPCA_FINAL_RESEARCH" / "05_Final_Results" / "portfolio" / "ipca_factor_returns.csv")


def load_y(label):
    g = pd.read_csv(HERE / f"adoption_monthly_{label}.csv", parse_dates=["realized_month"])
    g = g.sort_values("realized_month")
    per = pd.PeriodIndex(g["realized_month"].dt.to_period("M").values)
    assert per.equals(WIN), label
    return pd.Series(g["excess"].values, index=per)


def main():
    ff = ff6_monthly()
    ff.index = ff.index.to_period("M")
    ff = ff.loc[WIN]
    ff.columns = ["MKT-RF", "SMB", "HML", "RMW", "CMA", "MOM"]
    ap = pd.read_csv(AP)
    ap["per"] = pd.to_datetime(ap["realized_month"]).dt.to_period("M")
    ap10 = ap.set_index("per")["AP10_B"].loc[WIN]
    ip = pd.read_csv(IPCA)
    ipw = {}
    for K in (5, 6):
        h = ip[ip["K"] == K].pivot(index="month", columns="factor", values="return_decimal")
        h.index = pd.PeriodIndex(h.index, freq="M")
        ipw[K] = h.loc[WIN]

    benches = {
        "FF6": ff.to_numpy(),
        "FF6+AP10_B": np.column_stack([ff.to_numpy(), ap10.to_numpy()]),
        "AP10_B_only": ap10.to_numpy()[:, None],
        "IPCA_K5": ipw[5].to_numpy(),
        "IPCA_K6": ipw[6].to_numpy(),
    }
    rows = []
    for label in ["ibes6", "base5", "four_leg"]:
        y = load_y(label)
        for bname, X in benches.items():
            for lag in ((3, 4, 5) if bname == "FF6" else (4,)):
                fit = her_regression(y.to_numpy(), X, lag=lag)
                a, se = fit["coef"][0], fit["se"][0]
                rows.append(dict(variant=label, benchmark=bname, lag=lag, n=fit["n"],
                                 alpha_annual=12 * a, se_annual=12 * se, t=fit["t"][0],
                                 p_two=fit["p_two"][0], r2=fit["r2"],
                                 ci_lo=12 * (a - 1.959963985 * se),
                                 ci_hi=12 * (a + 1.959963985 * se)))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "colleague_code_alpha.csv", index=False)

    # 交叉校验：与采纳脚本（独立实现）NW5/FF6 与 IPCA K5 HAC4 对比
    mine_f = pd.read_csv(HERE / "adoption_ff6.csv")
    mine_a = pd.read_csv(HERE / "adoption_ipca_alpha.csv")
    maxdiff = 0.0
    for label in ["ibes6", "base5", "four_leg"]:
        r = df[(df.variant == label) & (df.benchmark == "FF6") & (df.lag == 5)].iloc[0]
        m = mine_f[(mine_f.variant == label) & (mine_f.lag == 5)].iloc[0]
        maxdiff = max(maxdiff, abs(r.alpha_annual - m.alpha_annual_arith))
        r = df[(df.variant == label) & (df.benchmark == "IPCA_K5") & (df.lag == 4)].iloc[0]
        m = mine_a[(mine_a.variant == label) & (mine_a.benchmark == "IPCA_K5_her_archive")
                   & (mine_a.lag == 4)].iloc[0]
        maxdiff = max(maxdiff, abs(r.alpha_annual - m.alpha_annual))
    print(f"[交叉校验] 同事代码 vs 采纳独立实现 alpha 最大差 {maxdiff:.2e}", flush=True)

    pd.set_option("display.width", 250)
    print("=== 新基线 ibes6 三基准 alpha（同事回归代码，130月）===", flush=True)
    print(df[(df.variant == "ibes6") & (df.lag == 4)][
        ["benchmark", "alpha_annual", "t", "p_two", "r2", "ci_lo", "ci_hi"]]
        .round(4).to_string(index=False), flush=True)
    print("=== 三变体 FF6+AP10_B / IPCA_K5 (lag4) ===", flush=True)
    print(df[(df.lag == 4) & (df.benchmark.isin(["FF6+AP10_B", "IPCA_K5"]))][
        ["variant", "benchmark", "alpha_annual", "t", "p_two"]]
        .round(4).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())