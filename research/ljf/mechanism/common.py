"""公用：路径、缓存读取、FF6 回归、统计小工具。

缓存（授权数据派生的面板）放在 scratch 的 mech_cache/，本目录只放月度序列、表和图。
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

LEGACY = Path("/path/to/quant_lab/class/work_legacy")
if str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))
sys.path.insert(0, "/path/to/quant_lab/class/analysis")
sys.dont_write_bytecode = True

OUT = Path(__file__).resolve().parent
CACHE = Path("/tmp/ljf/scratchpad/mech_cache")
CACHE.mkdir(parents=True, exist_ok=True)
FF5 = Path("/path/to/quant_lab/class/data_views/full/Compustat/raw/ff_fivefactors.parquet")
FF_DAILY_FULL = Path("/path/to/quant_lab/class/data_views/full/ff_factors_daily.parquet")
FULL_CRSP = Path("/path/to/quant_lab/class/data_views/full/crsp_clean_daily.parquet")
OAP = Path("/path/to/quant_lab/class/AlphaLabWS_extract/AlphaLabWS/Data/OpenAssetPricing/PredictorLSretWide.parquet")
COMPONENTS = LEGACY / "results" / "new_baseline_components.csv"
FACTORS = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
C10 = 0.0010


def save_panel(name: str, df):
    pd.to_pickle(df, CACHE / f"{name}.pkl")


def load_panel(name: str):
    return pd.read_pickle(CACHE / f"{name}.pkl")


def load_d():
    """从缓存重建 FactorData（列集合/列序与 rerun_new_baseline 的 act 完全一致）。"""
    from factors import FactorData
    p = {k: load_panel(k) for k in ["close", "ret", "mcap", "dollarvol", "ff", "rebal", "univ"]}
    return FactorData(p["close"], p["ret"], p["mcap"], p["dollarvol"], p["ff"], p["rebal"], p["univ"])


_FF = None


def ff_monthly() -> pd.DataFrame:
    """(t, t+1] 区间复利的 FF5+UMD+rf，index = 建仓月 t。与 ff6_alpha.py 同口径。"""
    global _FF
    if _FF is None:
        from ff6_alpha import forward_monthly_factors
        ff_dates = pd.read_parquet(FF5, columns=["date"])["date"]
        me = ff_dates.groupby(ff_dates.dt.to_period("M")).max()
        rebal = pd.DatetimeIndex(me.values)
        rebal = rebal[rebal >= "1999-12-01"]
        _FF = forward_monthly_factors(FF5, rebal)
    return _FF


def nw_reg(y: pd.Series, X: pd.DataFrame | None, lags: int = 4):
    """OLS + Newey-West。X=None 时只回归常数（均值的 NW t）。"""
    if X is None:
        df = y.dropna().to_frame("y")
        res = sm.OLS(df["y"], np.ones((len(df), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        return res
    df = pd.concat([y.rename("y"), X], axis=1, sort=True).dropna()
    return sm.OLS(df["y"], sm.add_constant(df[X.columns])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def ff6(y: pd.Series, lags: int = 4, extra: pd.DataFrame | None = None, excess_rf: bool = False) -> dict:
    """FF6 alpha（年化 %）与暴露。excess_rf=True 时 y 先减 rf（单端组合不是自融资的）。"""
    F = ff_monthly()
    y = y.dropna()
    if excess_rf:
        y = y - F["rf"].reindex(y.index)
    X = F[FACTORS].reindex(y.index)
    if extra is not None:
        X = pd.concat([X, extra.reindex(y.index)], axis=1)
    res = nw_reg(y, X, lags)
    out = {"N月": int(res.nobs), "alpha年化%": res.params["const"] * 1200, "t(alpha)": res.tvalues["const"],
           "R2": res.rsquared}
    for f in X.columns:
        out[f"b_{f}"] = res.params[f]
        out[f"t_{f}"] = res.tvalues[f]
    return out


def basic(y: pd.Series) -> dict:
    """年化均值、波动、夏普、均值 NW t、最大回撤（按简单收益复利）。"""
    y = y.dropna()
    ann = y.mean() * 12
    vol = y.std() * np.sqrt(12)
    t = nw_reg(y, None, 4).tvalues.iloc[0]
    curve = (1 + y).cumprod()
    mdd = float((curve / curve.cummax() - 1).min())
    return {"起": y.index.min().strftime("%Y-%m"), "止": y.index.max().strftime("%Y-%m"), "N月": len(y),
            "年化均值%": ann * 100, "年化波动%": vol * 100, "夏普": ann / vol if vol > 0 else np.nan,
            "t(均值)": t, "最大回撤%": mdd * 100}


def periods(y: pd.Series):
    """全样本与 2010+ 两个窗口（按建仓月 t 切）。"""
    y = y.dropna()
    return [("全样本", y), ("2010+", y.loc["2010-01-01":])]


def qtile_masks(char: pd.DataFrame, base: pd.DataFrame, n: int = 3) -> list[pd.DataFrame]:
    """每月在 base 掩码内按特征分 n 组（rank first + qcut），返回 n 个布尔掩码，组 0 = 特征最低。"""
    c = char.where(base)
    r = c.rank(axis=1, method="first", pct=False)
    cnt = r.notna().sum(axis=1)
    pct = r.sub(0.5).div(cnt, axis=0)
    out = []
    for g in range(n):
        m = (pct >= g / n) & (pct < (g + 1) / n)
        out.append(m & c.notna())
    return out


def env_ok():
    assert os.environ.get("PYTHONDONTWRITEBYTECODE") == "1" or sys.dont_write_bytecode
