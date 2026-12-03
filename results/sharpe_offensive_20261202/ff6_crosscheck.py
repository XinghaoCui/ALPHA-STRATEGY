# -*- coding: utf-8 -*-
"""FF6 开源交叉比对：本模块 vs statsmodels OLS/HAC vs 纯numpy手算。

对全部6序列×NW3/4/5逐回归比较 alpha/β/SE/t/p/R²；输出 ff6_crosscheck.csv。
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE.parent.parent))
import ff6_fiveleg_exposure as h


def numpy_ols_nw(X, y, lag):
    bread = np.linalg.pinv(X.T @ X)
    beta = bread @ X.T @ y
    resid = y - X @ beta
    S = X.T @ (X * resid[:, None] ** 2)
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)
        G = X[k:].T @ (X[:-k] * resid[k:, None] * resid[:-k, None])
        S += w * (G + G.T)
    cov = bread @ S @ bread
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    t = beta / se
    p = 2.0 * norm.sf(np.abs(t))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(resid @ resid) / sst if sst > 0 else np.nan
    return beta, se, t, p, r2


def main():
    reg = pd.read_csv(HERE / "ff6_regressions.csv")
    mon = pd.read_csv(HERE / "ff6_leg_monthly.csv", parse_dates=["realized_month"])
    factors = h.ff6_monthly()
    rows = []
    for _, row in reg.iterrows():
        s = mon[mon["series"] == row["series"]].set_index("realized_month")["excess_total"]
        df = pd.concat([s.rename("y"), factors], axis=1)
        per = df.index.to_period("M")
        df = df.loc[(per >= pd.Period("2015-02", "M")) & (per <= pd.Period("2025-12", "M"))].dropna()
        X = sm.add_constant(df[h.FF6].to_numpy(float), has_constant="add")
        y = df["y"].to_numpy(float)
        lag = int(row["lag"])
        fit = sm.OLS(y, X).fit()
        cov = cov_hac(fit, nlags=lag, use_correction=False)
        se = np.sqrt(np.diag(cov)); t = fit.params / se
        p = 2.0 * norm.sf(np.abs(t))
        nb, nse, nt, np_, nr2 = numpy_ols_nw(X, y, lag)
        diffs = {"series": row["series"], "lag": lag,
                 "sm_alpha": abs(row["alpha_monthly"] - fit.params[0]),
                 "sm_alpha_se": abs(row["alpha_se"] - se[0]),
                 "sm_alpha_t": abs(row["alpha_t"] - t[0]),
                 "sm_alpha_p": abs(row["alpha_p"] - p[0]),
                 "sm_r2": abs(row["r2"] - fit.rsquared),
                 "np_alpha": abs(row["alpha_monthly"] - nb[0]),
                 "np_alpha_se": abs(row["alpha_se"] - nse[0]),
                 "np_alpha_t": abs(row["alpha_t"] - nt[0]),
                 "np_alpha_p": abs(row["alpha_p"] - np_[0]),
                 "np_r2": abs(row["r2"] - nr2)}
        for j, c in enumerate(h.FF6):
            diffs[f"sm_beta_{c}"] = abs(row[f"beta_{c}"] - fit.params[j + 1])
            diffs[f"sm_se_{c}"] = abs(row[f"se_{c}"] - se[j + 1])
            diffs[f"sm_t_{c}"] = abs(row[f"t_{c}"] - t[j + 1])
            diffs[f"sm_p_{c}"] = abs(row[f"p_{c}"] - p[j + 1])
            diffs[f"np_beta_{c}"] = abs(row[f"beta_{c}"] - nb[j + 1])
            diffs[f"np_se_{c}"] = abs(row[f"se_{c}"] - nse[j + 1])
            diffs[f"np_t_{c}"] = abs(row[f"t_{c}"] - nt[j + 1])
            diffs[f"np_p_{c}"] = abs(row[f"p_{c}"] - np_[j + 1])
        rows.append(diffs)
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "ff6_crosscheck.csv", index=False)
    sm_max = float(out[[c for c in out if c.startswith("sm_")]].to_numpy().max())
    np_max = float(out[[c for c in out if c.startswith("np_")]].to_numpy().max())
    print(f"FF6 crosscheck: {len(out)} regressions (6 series x NW3/4/5)")
    print(f"max |module - statsmodels| = {sm_max:.3e}")
    print(f"max |module - numpy manual| = {np_max:.3e}")
    assert sm_max < 1e-10 and np_max < 1e-10
    print("OPEN-SOURCE CROSSCHECK PASS")


if __name__ == "__main__":
    main()
