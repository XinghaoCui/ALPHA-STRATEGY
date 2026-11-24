"""价值因子对 FF 多因子暴露（负责人「跑一下有价值的因子对ff多因子的暴露」）。

方法：因子毛 LS 月收益 ~ FF4(mktrf/smb/hml/umd) 时序回归。
  - FF 日频复利到月（与月频 LS 对齐）；FF 已含 rf 超额，LS 为多空价差，直接回归。
  - OLS + Newey-West(lag=6) 标准误（月收益自相关稳健）。
  - 报：年化 alpha(×12) / alpha_t / 各 beta(t) / R²。
解读：R²高＝收益主要由已知 FF 风险暴露解释（beta 渠道）；alpha 显著正＝真异常收益。
对象：价值单因子（动量族/低波族/融资/质量/量价/WQ）+ 组合 5 腿 + 新基线。
复用 evaluate.ls_series（毛 LS）+ combo_legs.csv。严格无前视（信号≤t，持有 t+1）。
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
FF = ["mktrf", "smb", "hml", "umd"]
SIGN_OVERRIDE = {"wq_alpha40": 1}   # 生产符号学习+1


def nw_ols(y, X, lag=6):
    """复用 statsmodels OLS + HAC(Newey-West, maxlags=lag) 稳健标准误。返回 beta, se, t, R²。X 含常数列。"""
    model = sm.OLS(np.asarray(y), np.asarray(X)).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    return model.params, model.bse, model.tvalues, model.rsquared


def ff_monthly():
    ff = load_ff()
    ff["date"] = pd.to_datetime(ff["date"])
    ff = ff.set_index("date").sort_index()
    m = (1 + ff[FF]).groupby([ff.index.year, ff.index.month]).prod() - 1
    m.index = ff.groupby([ff.index.year, ff.index.month]).apply(lambda x: x.index.max()).values
    m.index = pd.DatetimeIndex(m.index)
    return m


def regress(name, ls, ffm):
    df = pd.concat([ls.rename("y"), ffm], axis=1).dropna()
    if len(df) < 36:
        return None
    y = df["y"].values
    X = np.column_stack([np.ones(len(df)), df[FF].values])
    b, se, t, r2 = nw_ols(y, X)
    row = dict(因子=name, 月数=len(df), 年化alpha=b[0] * 12, alpha_t=t[0], R2=r2)
    for i, f in enumerate(FF):
        row[f"beta_{f}"] = b[i + 1]; row[f"t_{f}"] = t[i + 1]
    return row


def main():
    print("[1/3] 数据 + FF月频 ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    fwd = forward_returns(d)
    ffm = ff_monthly()

    print("[2/3] 重建价值因子 LS ...", flush=True)
    g3 = all_chars_alpha3(d)
    g4 = all_chars_alpha4(d)
    sigs = {"raw_momentum": raw_momentum(d)}
    for nm in ["net_equity_iss", "asset_growth", "f_score", "idio_vol", "max_ret",
               "amihud", "high52w", "low_vol", "range_vol", "wq_alpha12"]:
        if nm in g3:
            sigs[nm] = ES3[nm] * g3[nm]
    for nm in ["quiet_mom", "intra_mom", "pv_diverge", "wq_alpha40"]:
        if nm in g4:
            sgn = SIGN_OVERRIDE.get(nm, ES4.get(nm, 1))
            sigs[nm] = sgn * g4[nm]
    # 小盘隔夜反转（band1000-3000）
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

    rows = []
    for nm, sig in sigs.items():
        res = evaluate(sig.where(d.univ), d, fwd, nm)
        row = regress(nm, res["ls_series"], ffm)
        if row:
            rows.append(row)
        print(f"  {nm} 完成", flush=True)

    print("[3/3] 组合腿 + 新基线...", flush=True)
    legs = pd.read_csv(R / "combo_legs.csv", index_col=0, parse_dates=True)
    for c in ["core", "small", "wq40Q", "neissQ", "ipca"]:
        row = regress(f"腿_{c}", legs[c], ffm)
        if row:
            rows.append(row)
    base = 0.8 * (0.56 * legs["core"] + 0.24 * legs["small"] + 0.20 * legs["wq40M"]) + 0.2 * legs["ipca"]
    row = regress("新基线", base, ffm)
    if row:
        rows.append(row)

    tbl = pd.DataFrame(rows)
    tbl.to_csv(R / "exp_ff_exposure.csv", index=False)
    show = tbl[["因子", "月数", "年化alpha", "alpha_t", "R2", "beta_mktrf", "beta_smb", "beta_hml", "beta_umd"]]
    print("\n=== FF4 暴露（毛LS，年化alpha＋NW t）===")
    print(show.round(3).to_string(index=False))
    print("\n已存 results/exp_ff_exposure.csv")


if __name__ == "__main__":
    main()