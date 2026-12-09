# -*- coding: utf-8 -*-
"""独立复算：从落盘月度输出重算关键统计量（不 import 实验脚本的指标函数）。

验收（PREREG §5.8）：
- 每变体正式窗 131 月连续；夏普/CAGR/MDD/CVaR95/最差月与 summary 差 ≤1e-10；
- 账本恒等式：excess_total=total_net−rf；total_net=ls_net+各资本分项（逐月 ≤1e-10）；
- rf 与独立日度复利一致（≤1e-12）；A0 与冻结 p03_pb 逐月差 ≤1e-12；
- FF6 NW5 与 IPCA K5（同事归档因子）alpha 用 statsmodels 独立复算（≤1e-10）；
  A0 对同事 K5 因子 alpha 应复现她发表的 29.764561258808463 bp/月（外部锚，≤1e-6 bp）；
- A2 vs A0 配对区块 bootstrap 独立重实现复算 CI（≤1e-10）。
用法：PYTHONIOENCODING=utf-8 py -B results/ipca_true_20261209/verify_ipca_true.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIVELEG = ROOT / "results" / "fiveleg_improvement_20261201"
HER_FACTORS = (ROOT / "research" / "ipca_alpha" / "final_delivery" / "run_001" /
               "IPCA_FINAL_RESEARCH" / "05_Final_Results" / "portfolio" / "ipca_factor_returns.csv")
FF6_PATH = ROOT / "DAta.updated" / "Compustat" / "raw" / "ff_fivefactors.parquet"
FF_PATH = ROOT / "Data" / "ff_factors_daily.parquet"
TOL = 1e-10
HER_A0_ALPHA_BP = 29.764561258808463  # 同事发表全精度值（K5/NM_B/Panel A/Restricted, HAC4）


def sharpe(e):
    e = np.asarray(e, float)
    return float(np.sqrt(12) * e.mean() / e.std(ddof=1))


def cagr(r):
    r = np.asarray(r, float)
    return float(np.prod(1 + r) ** (12 / len(r)) - 1)


def mdd(r):
    nav = np.concatenate([[1.0], np.cumprod(1 + np.asarray(r, float))])
    peak = np.maximum.accumulate(nav)
    return float((nav / peak - 1).min())


def cvar(r, q):
    r = np.asarray(r, float)
    thr = np.quantile(r, q)
    return float(r[r <= thr].mean())


def main() -> int:
    monthly = pd.read_csv(HERE / "ipca_true_monthly.csv",
                          parse_dates=["formation_date", "realized_month"],
                          float_precision="round_trip")
    summary = pd.read_csv(HERE / "ipca_true_summary.csv", float_precision="round_trip")
    inference = pd.read_csv(HERE / "ipca_true_inference.csv", float_precision="round_trip")
    ff6 = pd.read_csv(HERE / "ipca_true_ff6.csv", float_precision="round_trip")
    alpha = pd.read_csv(HERE / "ipca_true_ipca_alpha.csv", float_precision="round_trip")

    # rf 独立复利
    rf_daily = pd.read_parquet(FF_PATH, columns=["date", "rf"]).set_index("date")["rf"]
    rf_m = (1 + rf_daily).groupby(rf_daily.index.to_period("M")).prod() - 1

    n_checked = 0
    for (variant, mode), g in monthly.groupby(["variant", "outer_mode"]):
        per = g["realized_month"].dt.to_period("M")
        expect = pd.period_range("2015-02", "2025-12", freq="M")
        assert per.tolist() == expect.tolist(), f"{variant}/{mode} 正式窗月份不完整"
        assert len(g) == 131
        # rf 对齐
        rf_ind = rf_m.reindex(per).to_numpy()
        np.testing.assert_allclose(g["rf"].to_numpy(), rf_ind, atol=1e-12, rtol=0)
        # 恒等式
        np.testing.assert_allclose(g["excess_total"].to_numpy(),
                                   (g["total_net"] - g["rf"]).to_numpy(), atol=TOL, rtol=0)
        comp = (g["ls_net"] + g["cash_interest"] + g["proceeds_interest"]
                + g["short_margin_interest"] + g["futures_margin_interest"]
                - g["financing_cost"] - g["violation_spread_cost"]
                - g["borrow_fee"] - g["unborrowable_cost"] - g["futures_basis_roll_cost"])
        np.testing.assert_allclose(g["total_net"].to_numpy(), comp.to_numpy(), atol=TOL, rtol=0)
        # 指标独立复算
        row = summary[(summary["variant"] == variant) & (summary["outer_mode"] == mode)]
        assert len(row) == 1
        row = row.iloc[0]
        e = (g["total_net"] - g["rf"]).to_numpy()
        r = g["total_net"].to_numpy()
        checks = {
            "sharpe_rf_excess_STANDARD": sharpe(e),
            "port_cagr": cagr(r),
            "mdd": mdd(r),
            "cvar95": cvar(r, 0.05),
            "worst_month": float(r.min()),
            "vol_annual": float(np.std(r, ddof=1) * np.sqrt(12)),
        }
        for k, v in checks.items():
            assert abs(v - float(row[k])) <= TOL, f"{variant}/{mode}.{k}: {v} vs {row[k]}"
        n_checked += 1
    print(f"[1] {n_checked} 变体×模式：窗口/rf/恒等式/6指标 独立复算 PASS")

    # A0 vs 冻结 PB
    frozen = pd.read_csv(FIVELEG / "p03_pb" / "p03_ledger_monthly.csv",
                         parse_dates=["realized_month"], float_precision="round_trip")
    a0 = monthly[(monthly["variant"] == "A0_prod5") & (monthly["outer_mode"] == "adaptive_outer")]
    j = a0.merge(frozen, on="realized_month", suffixes=("", "_fr"))
    assert len(j) == 131
    diff = float(np.max(np.abs(j["total_net"].to_numpy() - j["total_net_fr"].to_numpy())))
    assert diff <= 1e-12, f"A0 vs 冻结 PB max diff {diff}"
    print(f"[2] A0 vs 冻结 p03_pb 逐月 max|Δ|={diff:.2e} PASS")

    # FF6 NW5 独立 statsmodels 复算（A0 + A2 + B1）
    f6 = pd.read_parquet(FF6_PATH)
    f6["date"] = pd.to_datetime(f6["date"])
    f6 = f6.set_index("date").sort_index()
    cols = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
    f6m = (1 + f6[cols]).groupby(f6.index.to_period("M")).prod() - 1
    f6m.index = f6m.index.to_timestamp(how="end")
    for variant in ("A0_prod5", "A2_4leg_newK5", "B1_minvar_K5"):
        g = monthly[(monthly["variant"] == variant) & (monthly["outer_mode"] == "adaptive_outer")]
        y = pd.Series((g["total_net"] - g["rf"]).to_numpy(),
                      index=pd.DatetimeIndex(g["realized_month"]))
        df = pd.concat([y.rename("y"), f6m], axis=1).dropna()
        X = sm.add_constant(df[cols].to_numpy())
        fit = sm.OLS(df["y"].to_numpy(), X).fit()
        hac = fit.get_robustcov_results(cov_type="HAC", maxlags=5,
                                        use_correction=False, use_t=False)
        saved = ff6[(ff6["variant"] == variant) & (ff6["lag"] == 5)].iloc[0]
        assert abs(hac.params[0] - saved["alpha_monthly"]) <= 1e-10
        assert abs(hac.bse[0] - saved["alpha_se"]) <= 1e-10
        assert abs(fit.rsquared - saved["r2"]) <= 1e-10
    print("[3] FF6 NW5（A0/A2/B1）statsmodels 独立复算 PASS")

    # IPCA K5 同事归档因子：A0 外部锚 + A2/B1 复算
    her = pd.read_csv(HER_FACTORS)
    her5 = her[her["K"] == 5].pivot(index="month", columns="factor", values="return_decimal")
    her5.index = pd.PeriodIndex(her5.index, freq="M").to_timestamp(how="end")
    her5.columns = [f"F{int(c)}" for c in her5.columns]
    for variant in ("A0_prod5", "A2_4leg_newK5", "B1_minvar_K5"):
        g = monthly[(monthly["variant"] == variant) & (monthly["outer_mode"] == "adaptive_outer")]
        y = pd.Series((g["total_net"] - g["rf"]).to_numpy(),
                      index=pd.DatetimeIndex(g["realized_month"]))
        df = pd.concat([y.rename("y"), her5], axis=1).dropna()
        assert len(df) == 130
        X = sm.add_constant(df[her5.columns].to_numpy())
        fit = sm.OLS(df["y"].to_numpy(), X).fit()
        hac = fit.get_robustcov_results(cov_type="HAC", maxlags=4,
                                        use_correction=False, use_t=False)
        saved = alpha[(alpha["variant"] == variant)
                      & (alpha["benchmark"] == "IPCA_K5_her_archive")
                      & (alpha["lag"] == 4)].iloc[0]
        assert abs(hac.params[0] - saved["alpha_monthly"]) <= 1e-10
        assert abs(hac.bse[0] - saved["alpha_se"]) <= 1e-10
        if variant == "A0_prod5":
            bp = hac.params[0] * 1e4
            assert abs(bp - HER_A0_ALPHA_BP) <= 1e-6, f"A0 外部锚 {bp} vs {HER_A0_ALPHA_BP}"
            print(f"[4] A0 对同事 K5 因子 alpha={bp:.6f} bp/月（发表值 {HER_A0_ALPHA_BP}）PASS")
    print("[5] IPCA K5 alpha（A0/A2/B1）独立复算 PASS")

    # 配对 bootstrap 独立重实现（A2 vs A0）
    def boot(v_ex, b_ex, v_net, b_net, nboot=2000, block=12, seed=20261209):
        n = len(v_ex)
        rng = np.random.default_rng(seed)
        starts = np.arange(n - block + 1)
        nblocks = int(np.ceil(n / block))
        ds, dc = [], []
        for _ in range(nboot):
            idx = np.concatenate([np.arange(s, s + block)
                                  for s in rng.choice(starts, nblocks, replace=True)])[:n]
            ds.append(sharpe(v_ex[idx]) - sharpe(b_ex[idx]))
            dc.append(cagr(v_net[idx]) - cagr(b_net[idx]))
        return np.percentile(ds, [2.5, 97.5]), np.percentile(dc, [2.5, 97.5])

    base = monthly[(monthly["variant"] == "A0_prod5") & (monthly["outer_mode"] == "adaptive_outer")]
    cand = monthly[(monthly["variant"] == "A2_4leg_newK5") & (monthly["outer_mode"] == "adaptive_outer")]
    sci, cci = boot((cand["total_net"] - cand["rf"]).to_numpy(),
                    (base["total_net"] - base["rf"]).to_numpy(),
                    cand["total_net"].to_numpy(), base["total_net"].to_numpy())
    saved = inference[(inference["variant"] == "A2_4leg_newK5")
                      & (inference["baseline"] == "A0_prod5")].iloc[0]
    np.testing.assert_allclose(sci, [saved["d_sharpe_ci_lo"], saved["d_sharpe_ci_hi"]],
                               atol=1e-10, rtol=0)
    np.testing.assert_allclose(cci, [saved["d_cagr_ci_lo"], saved["d_cagr_ci_hi"]],
                               atol=1e-10, rtol=0)
    print("[6] A2 vs A0 配对区块 bootstrap 独立重实现 CI 复算 PASS")
    print("ALL VERIFY PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())