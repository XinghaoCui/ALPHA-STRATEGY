"""FF 六因子（Mkt-RF, SMB, HML, RMW, CMA, UMD）时间序列回归 + Newey-West 标准误。

输入：策略月度收益 CSV（index = 建仓月末交易日 t，值 = t→t+1 的收益，自融资多空组合，无需再减 rf）。
因子：Data/Compustat/raw/ff_fivefactors.parquet 的日度因子，在 (t, t+1] 区间内复利，
      与策略收益同区间对齐（避免把同月因子当成下月因子）。
用法：python ff6_alpha.py <components.csv> <crsp_daily_dates_source_dir> [--cols a b c] [--start 2010-01-01]
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

FACTORS = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]


def forward_monthly_factors(ff5_path: Path, rebal: pd.DatetimeIndex) -> pd.DataFrame:
    ff = pd.read_parquet(ff5_path).set_index("date").sort_index()
    rows = {}
    for a, b in zip(rebal[:-1], rebal[1:]):
        w = ff.loc[(ff.index > a) & (ff.index <= b), FACTORS + ["rf"]]
        if len(w):
            rows[a] = (1 + w).prod() - 1
    return pd.DataFrame(rows).T


def regress(y: pd.Series, X: pd.DataFrame, lags: int) -> dict:
    df = pd.concat([y.rename("y"), X], axis=1, sort=True).dropna()
    res = sm.OLS(df["y"], sm.add_constant(df[X.columns])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    out = {"N月": len(df), "alpha月%": res.params["const"] * 100, "alpha年化%": res.params["const"] * 1200,
           "t(alpha)": res.tvalues["const"], "R2": res.rsquared}
    for f in X.columns:
        out[f"b_{f}"] = res.params[f]; out[f"t_{f}"] = res.tvalues[f]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("series_csv")
    ap.add_argument("--ff5", required=True)
    ap.add_argument("--cols", nargs="*")
    ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--lags", nargs="*", type=int, default=[3, 4, 5])
    ap.add_argument("--out")
    a = ap.parse_args()
    s = pd.read_csv(a.series_csv, index_col=0, parse_dates=True)
    cols = a.cols or list(s.columns)
    # 因子区间：用策略自己的建仓日序列；最后一个月的右端点取下一个月末（从 ff 日期推出）
    ff_dates = pd.read_parquet(a.ff5, columns=["date"])["date"]
    me = ff_dates.groupby(ff_dates.dt.to_period("M")).max()
    rebal = pd.DatetimeIndex(me.values)
    F = forward_monthly_factors(Path(a.ff5), rebal)
    if a.start: s = s.loc[a.start:]
    if a.end: s = s.loc[:a.end]
    rows = []
    for c in cols:
        y = s[c].dropna()
        for L in a.lags:
            r = regress(y, F[FACTORS], L); r.update(序列=c, NW滞后=L, 模型="FF6"); rows.append(r)
        r = regress(y, F[["mktrf"]], a.lags[len(a.lags) // 2]); r.update(序列=c, NW滞后=a.lags[len(a.lags) // 2], 模型="CAPM"); rows.append(r)
        sh = y.mean() / y.std() * np.sqrt(12)
        rows[-1]["年化夏普"] = sh
    out = pd.DataFrame(rows)
    lead = ["序列", "模型", "NW滞后", "N月", "alpha年化%", "t(alpha)", "R2"]
    out = out[lead + [c for c in out.columns if c not in lead]]
    pd.set_option("display.width", 250)
    print(out.round(3).to_string(index=False))
    if a.out:
        out.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
