"""价值因子对 FF 多因子暴露（FF4/FF5 通用）。

因子毛 LS 月收益 ~ FF 因子时序回归（月频，Newey-West(6)，statsmodels）。
build_all_ls() 重建价值因子+组合腿+基线的 LS 月收益（可复用）。
main() 默认 FF4（mktrf/smb/hml/umd，旧 Data/ff_factors_daily）。
FF5 见 exp_ff5_exposure.py（mktrf/smb/hml/rmw/cma，新 ff_fivefactors）。
用法：py exp_ff_exposure.py
"""
from __future__ import annotations
import gc
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

from data_loader import load_crsp, load_ff
from factors import FactorData, prepare, raw_momentum
from factor_eval import forward_returns, evaluate
from characteristics_alpha import _monthly_from_daily
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4, EXPECT_SIGN as ES4
from overnight_smallcap_leg import rank_band

R = Path(__file__).resolve().parent / "results"
ROOT = Path(__file__).resolve().parent
FF4 = ["mktrf", "smb", "hml", "umd"]
SIGN_OVERRIDE = {"wq_alpha40": 1}


def nw_ols(y, X, lag=6):
    model = sm.OLS(np.asarray(y), np.asarray(X)).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    return model.params, model.bse, model.tvalues, model.rsquared


def ff_monthly(path=None, cols=FF4):
    ff = load_ff() if path is None else pd.read_parquet(path)
    ff["date"] = pd.to_datetime(ff["date"])
    ff = ff.set_index("date").sort_index()
    m = (1 + ff[cols]).groupby([ff.index.year, ff.index.month]).prod() - 1
    m.index = ff.groupby([ff.index.year, ff.index.month]).apply(lambda x: x.index.max()).values
    m.index = pd.DatetimeIndex(m.index)
    return m


def realized_month(formation_returns):
    """Index a t to next-month return by its calendar month of realization."""
    result = formation_returns.copy()
    result.index = pd.DatetimeIndex(result.index).to_period("M") + 1
    if not result.index.is_unique:
        raise ValueError("Expected one observation per formation month")
    return result


def regress(name, ls, ffm, cols):
    factors = ffm.copy()
    factors.index = pd.DatetimeIndex(factors.index).to_period("M")
    df = pd.concat([realized_month(ls).rename("y"), factors], axis=1).dropna()
    if len(df) < 36:
        return None
    y = df["y"].values
    X = np.column_stack([np.ones(len(df)), df[cols].values])
    b, se, t, r2 = nw_ols(y, X)
    row = dict(因子=name, 月数=len(df), 年化alpha=b[0] * 12, alpha_t=t[0], R2=r2)
    for i, f in enumerate(cols):
        row[f"beta_{f}"] = b[i + 1]; row[f"t_{f}"] = t[i + 1]
    return row


def build_all_ls():
    """重建价值因子 + 组合腿 + 基线 的 LS 月收益 dict（毛收益，无前视）。"""
    legs = current_returns("combo_legs.csv", ["exp_combo_methods.py", "holdings_ledger.py"])
    baseline = current_returns("new_baseline_series.csv", ["rerun_new_baseline.py", "holdings_ledger.py"])
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    fwd = forward_returns(d)
    g3 = all_chars_alpha3(d)
    g4 = all_chars_alpha4(d)
    sigs = {"raw_momentum": raw_momentum(d)}
    for nm in ["net_equity_iss", "asset_growth", "f_score", "idio_vol", "max_ret",
               "amihud", "high52w", "low_vol", "range_vol", "wq_alpha12"]:
        if nm in g3:
            sigs[nm] = ES3[nm] * g3[nm]
    for nm in ["quiet_mom", "intra_mom", "pv_diverge", "wq_alpha40"]:
        if nm in g4:
            sigs[nm] = SIGN_OVERRIDE.get(nm, ES4.get(nm, 1)) * g4[nm]
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index().reindex(index=d.close.index, columns=d.close.columns)
    del px; gc.collect()
    with np.errstate(divide="ignore", invalid="ignore"):
        on = op / d.close.shift(1) - 1.0
    on_m = _monthly_from_daily(d, on); onv = on_m.values
    on_mom = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j in range(len(d.rebal)):
        if j < 13:
            continue
        block = onv[j - 12:j]; cnt = (~np.isnan(block)).sum(0)
        cum = np.nanprod(1.0 + block, axis=0) - 1.0; cum[cnt < 8] = np.nan
        on_mom.iloc[j] = np.where(d.univ.iloc[j].values, cum, np.nan)
    band = rank_band(d, d.rebal, 1000, 3000, top=3000)
    sigs["小盘隔夜反转"] = (-on_mom).where(band)
    del g3, g4, on, on_m, onv, op; gc.collect()
    ls_dict = {}
    for nm, sig in sigs.items():
        ls_dict[nm] = evaluate(sig.where(d.univ), d, fwd, nm, pit_selection=True)["ls_series"]
    del d
    gc.collect()
    for c in ["core", "small", "wq40Q", "neissQ", "ipca"]:
        ls_dict[f"腿_{c}"] = legs[c]
    ls_dict["新基线"] = baseline["新旗舰_含OLS_IPCA"]
    return ls_dict


def current_returns(name, inputs):
    path = R / name
    deps = [((ROOT if item.endswith(".py") else R) / item) for item in inputs]
    if not path.is_file() or any(not src.is_file() or src.stat().st_mtime_ns > path.stat().st_mtime_ns for src in deps):
        raise RuntimeError(f"Missing or stale {path}. Regenerate from {', '.join(inputs)} first.")
    result = pd.read_csv(path, index_col=0, parse_dates=True)
    if result.empty or not result.index.is_unique or not result.index.is_monotonic_increasing:
        raise ValueError(f"Invalid formation-month series: {path}")
    return result


def main():
    print("[1/2] 重建因子 LS ...", flush=True)
    ls_dict = build_all_ls()
    pd.DataFrame(ls_dict).to_csv(R / "exp_factor_ls.csv")
    print("[2/2] FF4 回归 ...", flush=True)
    ffm = ff_monthly(cols=FF4)
    rows = [r for nm, ls in ls_dict.items() if (r := regress(nm, ls, ffm, FF4))]
    tbl = pd.DataFrame(rows)
    tbl.to_csv(R / "exp_ff_exposure.csv", index=False)
    print(tbl[["因子", "月数", "年化alpha", "alpha_t", "R2", "beta_mktrf", "beta_smb", "beta_hml", "beta_umd"]].round(3).to_string(index=False))
    print("已存 exp_ff_exposure.csv / exp_factor_ls.csv")


if __name__ == "__main__":
    main()
