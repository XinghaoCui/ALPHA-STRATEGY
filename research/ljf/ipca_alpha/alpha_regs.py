"""第 3 步：策略收益对 IPCA 因子做时间序列回归，求 alpha；附对齐检查。

回归写法直接复用 /path/to/quant_lab/class/analysis/ff6_alpha.py 的 regress()
（statsmodels OLS + Newey-West HAC，maxlags = 3/4/5）和 forward_monthly_factors()
（FF 日度因子在 (t, t+1] 区间复利）。

策略：results/new_baseline_components.csv（index = 建仓月末 t，值 = t -> t+1 净收益，自融资，不减 rf）。
IPCA 因子：factors_{spec}_{ver}.csv（index 同为建仓月末 t，值 = t -> t+1 因子收益）。两者直接按 t 对齐。

窗口：2010+（2010-01-29 起，与 total_new 一致）；三个 2004 年起有数的组成部分再报全期。
版本 B 的全期回归中，2010 之前的因子收益落在 Γ 的估计样本内，结果表里用 b_insample_pre2010 标注。

输出：alpha_all.csv（全部结果，长表）、alpha_key_lag4.csv（关键表）、ff6_check.csv、alignment_check.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, "/path/to/quant_lab/class/analysis")
from ff6_alpha import regress, forward_monthly_factors, FACTORS   # noqa: E402

OUT = Path(__file__).resolve().parent
SERIES = Path("/path/to/quant_lab/class/work_legacy/results/new_baseline_components.csv")
FF5 = Path("/path/to/quant_lab/class/data_views/full/Compustat/raw/ff_fivefactors.parquet")
COLS = ["total_new", "core_net", "smallcap_on_rev_net", "wq40_net", "ipca_olsmu_net"]
LAGS = [3, 4, 5]


def ff_forward():
    ff_dates = pd.read_parquet(FF5, columns=["date"])["date"]
    me = ff_dates.groupby(ff_dates.dt.to_period("M")).max()
    rebal = pd.DatetimeIndex(me.values)
    F = forward_monthly_factors(FF5, rebal)
    ffd = pd.read_parquet(FF5).set_index("date").sort_index()
    rows = {}
    for a, b in zip(rebal[:-1], rebal[1:]):
        w = ffd.loc[(ffd.index > a) & (ffd.index <= b), "mkt"]
        rows[a] = (1 + w).prod() - 1
    F["mkt"] = pd.Series(rows)
    return F


def alignment(s, F, log):
    def p(*a):
        print(*a); log.append(" ".join(str(x) for x in a))
    p("=== 对齐检查 ===")
    p(f"策略 index 是否都是 FF 月末交易日: {s.index.isin(F.index).all()}")
    m = pd.concat([s["mkt_fwd"], F["mkt"], F["mktrf"] + F["rf"]], axis=1, keys=["mkt_fwd", "ff_mkt", "ff_mktrf_plus_rf"]).dropna()
    p(f"mkt_fwd vs FF mkt (t,t+1]: N={len(m)} 最大绝对差 {(m.mkt_fwd - m.ff_mkt).abs().max():.4f}, "
      f"相关 {m.mkt_fwd.corr(m.ff_mkt):.4f}")
    for L in (-1, 1):
        p(f"  mkt_fwd vs FF mkt 错位 {L:+d} 月 相关 {m.mkt_fwd.corr(m.ff_mkt.shift(L)):.4f}")
    cp = pd.read_csv(OUT / "char_portfolios.csv", index_col=0, parse_dates=True)
    x = pd.concat([s["core_gross_unhedged"], cp["mom"]], axis=1).dropna()
    for L in (-1, 0, 1):
        p(f"core_gross_unhedged vs mom 特征组合 错位 {L:+d} 月 相关 {x.iloc[:,0].corr(x.iloc[:,1].shift(L)):.4f}")
    fc = pd.read_csv(OUT / "factors_c_A.csv", index_col=0, parse_dates=True)
    y = pd.concat([s["mkt_fwd"], fc["K1_F1"]], axis=1).dropna()
    for L in (-1, 0, 1):
        p(f"mkt_fwd vs IPCA(含常数,A) K=1 因子 错位 {L:+d} 月 相关 {y.iloc[:,0].corr(y.iloc[:,1].shift(L)):.4f}")
    for t in ["2008-09-30", "2020-02-28", "2020-03-31"]:
        t = pd.Timestamp(t)
        p(f"抽查 t={t.date()}（收益区间到下月末）: 策略 mkt_fwd={s['mkt_fwd'].get(t, np.nan):.4f} "
          f"FF mkt={F['mkt'].get(t, np.nan):.4f} IPCA K1_F1={fc['K1_F1'].get(t, np.nan):.4f} "
          f"mom 特征组合={cp['mom'].get(t, np.nan):.4f} core_gross={s['core_gross_unhedged'].get(t, np.nan):.4f}")


def main():
    s = pd.read_csv(SERIES, index_col=0, parse_dates=True)
    F = ff_forward()
    log = []
    alignment(s, F, log)

    # FF6 复现（与 ff6_alpha.py 结果对照：total_new 2010+ 年化 5.6%, t=4.9）
    chk = []
    for L in LAGS:
        r = regress(s.loc["2010-01-01":, "total_new"].dropna(), F[FACTORS], L)
        r.update(NW滞后=L); chk.append(r)
    chk = pd.DataFrame(chk)
    print("FF6 复现 total_new 2010+:\n", chk[["NW滞后", "N月", "alpha年化%", "t(alpha)", "R2"]].round(3).to_string(index=False))
    log.append("FF6 复现 total_new 2010+:\n" + chk[["NW滞后", "N月", "alpha年化%", "t(alpha)", "R2"]].round(3).to_string(index=False))
    chk.to_csv(OUT / "ff6_check.csv", index=False)

    rows = []
    for spec in ["nc", "c"]:
        for ver in ["A", "B"]:
            fac = pd.read_csv(OUT / f"factors_{spec}_{ver}.csv", index_col=0, parse_dates=True)
            for K in range(1, 7):
                X = fac[[f"K{K}_F{k+1}" for k in range(K)]]
                X.columns = [f"F{k+1}" for k in range(K)]
                for c in COLS:
                    y_all = s[c].dropna()
                    wins = [("2010+", y_all.loc["2010-01-01":])]
                    if y_all.index.min() < pd.Timestamp("2010-01-01"):
                        wins.append(("全期", y_all))
                    for wname, y in wins:
                        for L in LAGS:
                            r = regress(y, X, L)
                            r.update(序列=c, 窗口=wname, 起=y.index.min().date(), 止=y.index.max().date(),
                                     特征设定=spec, 版本=ver, K=K, NW滞后=L,
                                     b_insample_pre2010=(ver == "B" and wname == "全期"))
                            rows.append(r)
    out = pd.DataFrame(rows)
    lead = ["序列", "窗口", "起", "止", "特征设定", "版本", "K", "NW滞后", "N月", "alpha年化%", "t(alpha)", "R2",
            "b_insample_pre2010"]
    out = out[lead + [c for c in out.columns if c not in lead]]
    out.to_csv(OUT / "alpha_all.csv", index=False)

    # 关键表：NW 滞后 4
    k = out[out["NW滞后"] == 4].copy()
    k["cell"] = k["alpha年化%"].map("{:.2f}".format) + " (" + k["t(alpha)"].map("{:.2f}".format) + ")"
    key = k.pivot_table(index=["序列", "窗口", "K"], columns=["特征设定", "版本"], values="cell", aggfunc="first")
    key.to_csv(OUT / "alpha_key_lag4.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(key.to_string())
    nchk = out.groupby(["序列", "窗口"])["N月"].agg(["min", "max"])
    print(nchk); log.append("样本月数:\n" + nchk.to_string())
    (OUT / "alignment_check.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
