"""新一批 alpha 候选因子（2026-11-14，负责人「筛选可能存 alpha 的因子并用我们的数据回测」）。

来源：四路全网调研 + Chen & Welch 2026《What Useful Alphas?》仅存幸存者 + 正交黑马。
全部用本地数据（CRSP 日频 + Compustat 年报/季报），零 WRDS 下载。严格沿用现有
PIT 口径（merge_comp_crsp 固定滞后 as-of：年报 +6mo / 季报 +4mo；绝不 join 日频；
gvkey 字符串；价格信号 t 日用 ≤t 数据）。不改动 characteristics.py / factors.py。

年报 6（盈利质量 / 融资 / 基本面动量）：
  op       = oibdp / at                 经营盈利（扣 SG&A、未扣 D&A；Novy-Marx 风格）
  cash_op  = (oibdp − (ni − oancf)) / at 现金经营盈利（Ball et al.2020 分解 OP=现金OP+应计，
                                        Chen-Welch 头号幸存者；应计=ni−oancf 为现金流应计代理）
  rd_op    = (oibdp + xrd) / at         R&D 调整经营盈利（把研发当投资加回；Chen-Welch #2；
                                        xrd 缺失填 0＝未披露研发≈无研发）
  debt_iss = Δ(dltt+dlc) / at_lag       净债务发行（Chen-Welch #4 债务侧；我们已测股权发行 issuance，
                                        债务侧是新信息；高发行→低收益，预期负）
  dgp      = gp_fy − gp_fy_lag          毛利率变化（基本面动量；超越已测的「水平」gp）
  droa     = roa_fy − roa_fy_lag        ROA 变化（基本面动量）

季报 1（盈余惊喜 / PEAD）：
  sue      = (ibq − ibq_lag4) / std(UE, 8 季)  标准化意外盈余（季节性随机游走，Foster-Olsen-Shevlin
                                        1984 / Bernard-Thomas 1989；高 SUE→高未来收益，预期正）

价量 3（正交行为 / 季节性）：
  seas_mom = 过去 5 年同日历月收益均值（滞后 12mo 起，Heston-Sadka 2008；Chen-Welch #6/#7）
  on_mom   = 过去 12-1 月隔夜收益复利（隔夜动量分量，Lou-Polk-Skouras 2019）
  oi_tug   = 当月隔夜收益 − 当月日内收益（隔夜-日内拉锯，Akbas et al.2022 JFE；
             隔夜散户压力 vs 日内机构修正；高拉锯→高未来收益，预期正）

每个因子返回 (rebal × permno) DataFrame，非 universe / 源缺失处 NaN。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_loader import load_comp, load_crsp, crsp_monthend_me, merge_comp_crsp
from factors import FactorData, _monthly
from characteristics import _to_rebal_frame

ALPHA_FUND_COLS = ["gvkey", "datadate", "at", "sale", "cogs", "ni", "oancf",
                   "ib", "oibdp", "xrd", "dltt", "dlc"]
ALPHA_FUND_CHARS = ["op", "cash_op", "rd_op", "debt_iss", "dgp", "droa"]
ALPHA_Q_CHARS = ["sue"]
ALPHA_PRICE_CHARS = ["seas_mom", "on_mom", "oi_tug"]
ALL_ALPHA_CHARS = ALPHA_FUND_CHARS + ALPHA_Q_CHARS + ALPHA_PRICE_CHARS


def fundamental_chars_alpha(d: FactorData) -> dict[str, pd.DataFrame]:
    """年报 6 因子，固定滞后 PIT（+6mo as-of），与 fundamental_chars_ext 同口径。

    所有滞后（at_lag / gp_fy_lag / roa_fy_lag / debt_lag）都在年报层面按
    (gvkey,datadate) 排序后 shift(1)＝上一财年，再走 merge_comp_crsp 月末 as-of。
    """
    fa = load_comp("a", columns=ALPHA_FUND_COLS)
    fa["gvkey"] = fa["gvkey"].astype(str)
    fa = fa.sort_values(["gvkey", "datadate"])
    g = fa.groupby("gvkey")
    fa["at_lag"] = g["at"].shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        fa["gp_fy"] = (fa["sale"] - fa["cogs"]) / fa["at"].where(fa["at"] > 0)
        fa["roa_fy"] = fa["ib"] / fa["at"].where(fa["at"] > 0)
    fa["gp_fy_lag"] = g["gp_fy"].shift(1)
    fa["roa_fy_lag"] = g["roa_fy"].shift(1)
    fa["debt"] = fa["dltt"].fillna(0.0) + fa["dlc"].fillna(0.0)
    fa["debt_lag"] = g["debt"].shift(1)

    me = crsp_monthend_me()
    m = merge_comp_crsp(fa, me, freq="a")
    at = m["at"]
    at_lag = m["at_lag"]
    with np.errstate(divide="ignore", invalid="ignore"):
        m["op"] = m["oibdp"] / at.where(at > 0)
        m["cash_op"] = (m["oibdp"] - (m["ni"] - m["oancf"])) / at.where(at > 0)
        m["rd_op"] = (m["oibdp"] + m["xrd"].fillna(0.0)) / at.where(at > 0)
        m["debt_iss"] = (m["debt"] - m["debt_lag"]) / at_lag.where(at_lag > 0)
        m["dgp"] = m["gp_fy"] - m["gp_fy_lag"]
        m["droa"] = m["roa_fy"] - m["roa_fy_lag"]

    out = {}
    for nm in ALPHA_FUND_CHARS:
        piv = m.pivot(index="date", columns="permno", values=nm)
        out[nm] = _to_rebal_frame(piv, d)
    return out


def quarterly_chars_alpha(d: FactorData) -> dict[str, pd.DataFrame]:
    """季报 SUE（季节性随机游走），固定滞后 PIT（+4mo as-of）。

    UE = ibq − ibq_{t-4}（去年同季）；SUE = UE / 过去 8 季 UE 的标准差。
    ibq_lag4 用 shift(4)（季报按 datadate 排序后近似连续季度）；std 用 rolling(8,
    min_periods=6)，仅用截至当季已公告信息。merge_comp_crsp(freq='q') 月末 as-of。
    """
    fq = load_comp("q", columns=["gvkey", "datadate", "fyearq", "fqtr", "ibq", "atq"])
    fq["gvkey"] = fq["gvkey"].astype(str)
    fq = fq.sort_values(["gvkey", "datadate"])
    g = fq.groupby("gvkey")
    fq["ibq_lag4"] = g["ibq"].shift(4)
    fq["ue"] = fq["ibq"] - fq["ibq_lag4"]
    fq["ue_std"] = g["ue"].transform(lambda x: x.rolling(8, min_periods=6).std())
    with np.errstate(divide="ignore", invalid="ignore"):
        fq["sue"] = fq["ue"] / fq["ue_std"].where(fq["ue_std"] > 0)

    me = crsp_monthend_me()
    m = merge_comp_crsp(fq, me, freq="q")
    piv = m.pivot(index="date", columns="permno", values="sue")
    return {"sue": _to_rebal_frame(piv, d)}


def _monthly_from_daily(d: FactorData, daily: pd.DataFrame) -> pd.DataFrame:
    """把日频收益框按调仓月复利聚合到 (rebal × permno)，与 factors._monthly 同窗。"""
    rv = daily.reindex(index=d.close.index, columns=d.close.columns).values
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    out = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for k in range(len(d.rebal)):
        a = rpos[k - 1] + 1 if k > 0 else 0
        b = rpos[k] + 1
        out.iloc[k] = np.nanprod(1.0 + rv[a:b], axis=0) - 1.0
    return out


def price_chars_alpha(d: FactorData) -> dict[str, pd.DataFrame]:
    """价量 3 因子（季节性动量 / 隔夜动量 / 隔夜-日内拉锯），只用 ≤t 数据。"""
    # --- 隔夜 / 日内日频收益（adjopen/adjclose，价格收益不含股息，文献标准）---
    px = load_crsp(columns=["permno", "date", "adjopen", "adjclose"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    cl = px.pivot(index="date", columns="permno", values="adjclose").sort_index()
    del px
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    cl = cl.reindex(index=d.close.index, columns=d.close.columns)
    with np.errstate(divide="ignore", invalid="ignore"):
        on = op / cl.shift(1) - 1.0                 # 隔夜 = 今开/昨收 − 1
        intr = cl / op.where(op > 0) - 1.0          # 日内 = 今收/今开 − 1
    on_m = _monthly_from_daily(d, on)
    intr_m = _monthly_from_daily(d, intr)

    # --- 季节性动量：过去 5 年同日历月收益均值（j-12/-24/-36/-48/-60，均滞后≥12mo）---
    mret, _, _ = _monthly(d)
    mv = mret.values
    seas = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j in range(len(d.rebal)):
        lags = [l for l in (j - 12, j - 24, j - 36, j - 48, j - 60) if l >= 0]
        if len(lags) < 3:
            continue
        block = mv[lags]
        cnt = (~np.isnan(block)).sum(0)
        avg = np.nanmean(block, axis=0)
        avg[cnt < 3] = np.nan
        seas.iloc[j] = np.where(d.univ.iloc[j].values, avg, np.nan)

    # --- 隔夜动量：过去 12-1 月隔夜收益复利（跳过当月，避短期反转）---
    onv = on_m.values
    on_mom = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j in range(len(d.rebal)):
        if j < 13:
            continue
        block = onv[j - 12:j]
        cnt = (~np.isnan(block)).sum(0)
        cum = np.nanprod(1.0 + block, axis=0) - 1.0
        cum[cnt < 8] = np.nan
        on_mom.iloc[j] = np.where(d.univ.iloc[j].values, cum, np.nan)

    # --- 隔夜-日内拉锯：当月隔夜 − 当月日内（形成月止于 t，≤t）---
    oi_tug = (on_m - intr_m).where(d.univ)

    return {"seas_mom": seas, "on_mom": on_mom, "oi_tug": oi_tug}


def all_chars_alpha(d: FactorData) -> dict[str, pd.DataFrame]:
    """10 个新 alpha 候选（6 年报 + 1 季报 + 3 价量）。"""
    return {**fundamental_chars_alpha(d), **quarterly_chars_alpha(d),
            **price_chars_alpha(d)}