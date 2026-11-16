"""Point-in-time characteristic panel for IPCA (monthly, top-N universe).

Two data sources, both lagged so a signal at month-end t uses only data <= t:

  Price chars (CRSP, already in FactorData):
    size = log(mvel1)         lagged market equity ($M); universe-consistent
    mom  = 12-1 momentum      raw_momentum(d), skips most recent month
    rev  = 1-month reversal   short_term_reversal(d)

  Fundamental chars (Compustat annual, fixed-lag PIT via merge_comp_crsp):
    bm   = BE / ME            book-to-market (value); BE = ceq(+seq) + txditc - pstk
    gp   = (sale - cogs)/at   gross profitability (quality)
    ag   = at / at_lag - 1    asset growth (investment); at_lag = prior fiscal year
    accr = (ni - oancf)/at    accruals (earnings quality)
    lev  = lt / at            leverage

Pitfalls handled here (the reason this module exists):
  * Fundamentals are RESTATED, not true point-in-time (comp_pit unsubscribed).
    merge_comp_crsp uses a conservative fixed publication lag (annual +6mo) and
    drops stale reports, the standard mitigation. Mild look-ahead caveat remains.
  * Never join fundamentals to daily rows (~100x explosion). We as-of merge at
    MONTH-END only, then pivot to (rebal x permno).
  * Calendar month-end (crsp_monthend_me) != last trading day (FactorData.rebal).
    We align by year-month PERIOD, not exact timestamp, to avoid silent misalignment.
  * gvkey stays string (leading zeros); Compustat $millions matches ME $millions.

Each char is a (rebal x permno) DataFrame; NaN outside universe / where source
missing. build_panel stacks them into IPCA's long (obs x L) format.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_loader import load_comp, crsp_monthend_me, merge_comp_crsp
from factors import FactorData, raw_momentum, short_term_reversal

# annual Compustat fields needed for the fundamental chars (+ at for at_lag)
FUND_COLS = ["gvkey", "datadate", "ceq", "seq", "at", "sale", "cogs",
             "ni", "oancf", "lt", "pstk", "txditc"]

FUND_CHARS = ["bm", "gp", "ag", "accr", "lev"]
PRICE_CHARS = ["size", "mom", "rev"]

# --- 扩展特征（2026-11-14，负责人「两个方向都做 + 完整 IPCA + K 从小到大」）---
# 用已核实的年报新字段（AGENT.md 第 2 节能力清单）把 L=8 扩到 L=18，喂养方向 B
# （基本面分散）与完整 IPCA 的 K 扫描（K=1..L 才有意义；K=L 退化为无约束 OLS）。
# 全部走原 merge_comp_crsp 固定滞后 PIT（年报 +6mo），与现有 8 特征同一防前视口径。
# 额外需要的年报列（ceq/at/sale/oancf 已在 FUND_COLS）：
EXT_FUND_COLS = ["ib", "capx", "xrd", "act", "che", "lct", "txp", "dlc",
                 "dp", "csho", "ajex"]
# 10 个新基本面特征（ spanning 价值/盈利/投资/应计/研发/发行 ）：
#   ep      = ib/ME            盈利收益率（价值；Basu 1977, Fama-French 1992）
#   roe     = ib/ceq_lag       净资产收益率（盈利/质量；Novy-Marx 2013, AFP QMJ 2019）
#   roa     = ib/at_lag        总资产收益率（盈利/质量）
#   cfo_at  = oancf/at         现金流盈利（盈利质量，与应计互补）
#   ato     = sale/at          资产周转率（效率；DuPont）
#   pm      = ib/sale          利润率（效率；DuPont）
#   capx_at = capx/at          资本开支强度（投资；Hou-Xue-Zhang 2015）
#   issuance= Δ(csho*ajex)     净股票发行（发行；Pontiff-Woodgate 2008，高→低收益）
#   accr_bs = 资产负债表应计    （Sloan 1996/Richardson 2005，比现金流应计更稳健）
#   rd_at   = xrd/at           研发强度（Chan-Lakonishok-Sougiannis 2001）
EXT_FUND_CHARS = ["ep", "roe", "roa", "cfo_at", "ato", "pm",
                  "capx_at", "issuance", "accr_bs", "rd_at"]
# 所有基本面特征（原 5 + 新 10）——build_panel 据此中位数插补（价格特征不插补）。
ALL_FUND_CHARS = FUND_CHARS + EXT_FUND_CHARS


def _to_rebal_frame(piv: pd.DataFrame, d: FactorData) -> pd.DataFrame:
    """(calendar-month-end x permno) -> (d.rebal x d.close.columns), align by period."""
    piv = piv.copy()
    piv.index = piv.index.to_period("M")
    out = piv.reindex(d.rebal.to_period("M"))   # one row per rebal month
    out.index = d.rebal
    return out.reindex(columns=d.close.columns)


def fundamental_chars(d: FactorData) -> dict[str, pd.DataFrame]:
    """Book-to-market / profitability / investment / accruals / leverage, PIT."""
    fa = load_comp("a", columns=FUND_COLS)
    fa["gvkey"] = fa["gvkey"].astype(str)
    fa = fa.sort_values(["gvkey", "datadate"])
    fa["at_lag"] = fa.groupby("gvkey")["at"].shift(1)   # prior fiscal year assets

    me = crsp_monthend_me()
    m = merge_comp_crsp(fa, me, freq="a")               # one row per (permno, month-end)

    be = m["ceq"].fillna(m["seq"]) + m["txditc"].fillna(0) - m["pstk"].fillna(0)
    be = be.where(be > 0)                               # non-positive book equity -> NaN
    at = m["at"].where(m["at"] > 0)                     # at<=0 -> NaN（防 inf，与 ext 版一致）
    at_lag = m["at_lag"].where(m["at_lag"] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        m["bm"] = be / m["ME"].where(m["ME"] > 0)
        m["gp"] = (m["sale"] - m["cogs"]) / at
        m["ag"] = at / at_lag - 1.0
        m["accr"] = (m["ni"] - m["oancf"]) / at
        m["lev"] = m["lt"] / at

    out = {}
    for nm in FUND_CHARS:
        piv = m.pivot(index="date", columns="permno", values=nm)
        out[nm] = _to_rebal_frame(piv, d)
    return out


def price_chars(d: FactorData) -> dict[str, pd.DataFrame]:
    """Size / momentum / reversal from CRSP, masked to universe, no look-ahead."""
    mc = d.mcap.loc[d.rebal]                            # mvel1, lagged $M
    size = np.log(mc.where(mc > 0)).where(d.univ)
    return {"size": size, "mom": raw_momentum(d), "rev": short_term_reversal(d)}


def all_chars(d: FactorData) -> dict[str, pd.DataFrame]:
    return {**price_chars(d), **fundamental_chars(d)}


def fundamental_chars_ext(d: FactorData) -> dict[str, pd.DataFrame]:
    """10 个新基本面特征（年报，固定滞后 PIT），与 fundamental_chars 同口径。

    防前视：所有滞后（at_lag/ceq_lag/资产负债表各项 lag/ shares_lag）都在年报
    层面按 (gvkey,datadate) 排序后 shift(1)＝上一财年，再走 merge_comp_crsp 月末
    as-of（avail<=t）。绝不把基本面 join 到日频。rd 缺失填 0（未披露研发≈无研发，
    经济上合理；手册警告 xrd 缺 55.8% 不能简单中位数插补，故先填 0 再算比率）。
    """
    cols = FUND_COLS + EXT_FUND_COLS
    fa = load_comp("a", columns=cols)
    fa["gvkey"] = fa["gvkey"].astype(str)
    fa = fa.sort_values(["gvkey", "datadate"])
    g = fa.groupby("gvkey")
    fa["at_lag"] = g["at"].shift(1)
    fa["ceq_lag"] = g["ceq"].shift(1)
    for c in ["act", "che", "lct", "dlc", "txp"]:
        fa[c + "_lag"] = g[c].shift(1)
    fa["shares"] = fa["csho"] * fa["ajex"]          # 拆股调整后股本（百万股）
    fa["shares_lag"] = g["shares"].shift(1)

    me = crsp_monthend_me()
    m = merge_comp_crsp(fa, me, freq="a")           # 月末 as-of，stale 已置 NaN

    at = m["at"]
    at_lag = m["at_lag"]
    with np.errstate(divide="ignore", invalid="ignore"):
        m["ep"] = m["ib"] / m["ME"]
        m["roe"] = m["ib"] / m["ceq_lag"].where(m["ceq_lag"] > 0)
        m["roa"] = m["ib"] / at_lag.where(at_lag > 0)
        m["cfo_at"] = m["oancf"] / at.where(at > 0)
        m["ato"] = m["sale"] / at.where(at > 0)
        m["pm"] = m["ib"] / m["sale"].where(m["sale"] > 0)
        m["capx_at"] = m["capx"] / at.where(at > 0)
        m["issuance"] = m["shares"] / m["shares_lag"].where(m["shares_lag"] > 0) - 1.0
        # 资产负债表应计（Sloan 1996 / Richardson 2005）：
        # (Δ流动资产 − Δ现金) − (Δ流动负债 − Δ短期债 − Δ应交税) − 折旧，除上年资产
        d_ca = m["act"] - m["act_lag"]
        d_cash = m["che"] - m["che_lag"]
        d_cl = m["lct"] - m["lct_lag"]
        d_std = m["dlc"] - m["dlc_lag"]
        d_tp = m["txp"] - m["txp_lag"]
        accr_bs = (d_ca - d_cash) - (d_cl - d_std - d_tp) - m["dp"]
        m["accr_bs"] = accr_bs / at_lag.where(at_lag > 0)
        m["rd_at"] = m["xrd"].fillna(0.0) / at.where(at > 0)

    out = {}
    for nm in EXT_FUND_CHARS:
        piv = m.pivot(index="date", columns="permno", values=nm)
        out[nm] = _to_rebal_frame(piv, d)
    return out


def all_chars_ext(d: FactorData) -> dict[str, pd.DataFrame]:
    """L=18 扩展面板：3 价格 + 5 原基本面 + 10 新基本面。原 all_chars 保持不变。"""
    return {**price_chars(d), **fundamental_chars(d), **fundamental_chars_ext(d)}


def build_panel(d: FactorData, fwd: pd.DataFrame, chars: dict[str, pd.DataFrame],
                impute_fund: bool = True):
    """Stack chars into long format restricted to universe, with forward return.

    Returns (panel, complete, names, coverage):
      panel    all universe stock-months (NaN where a char is missing)
      complete rows usable by IPCA (no NaN in ret or any char) -> IPCA input
      names    char column order
      coverage per-char non-NaN fraction within universe (before imputation)

    DATA-QUALITY (impute_fund): complete-case dropping biases the sample toward
    large/old firms because fundamental coverage is only ~0.65. We impute missing
    FUNDAMENTAL chars with the month-t cross-sectional median (GKX 2020 style),
    which becomes ~0 (neutral) after standardization and keeps the sample. Uses
    only the month-t cross-section -> no look-ahead. Price chars and ret are NOT
    imputed: a missing price signal means "no position", not a fake neutral one.
    """
    names = list(chars)
    frames = []
    for t in d.rebal[:-1]:                              # last month has no fwd return
        idx = d.close.columns[d.univ.loc[t].values]
        if len(idx) < 50:
            continue
        sub = pd.DataFrame({"permno": idx, "t": t})
        sub["ret"] = fwd.loc[t, idx].values
        for nm in names:
            sub[nm] = chars[nm].loc[t, idx].values
        frames.append(sub)
    panel = pd.concat(frames, ignore_index=True)

    coverage = {nm: float(panel[nm].notna().mean()) for nm in names}
    coverage["ret"] = float(panel["ret"].notna().mean())
    if impute_fund:
        for nm in names:
            if nm in ALL_FUND_CHARS:
                panel[nm] = panel[nm].fillna(panel.groupby("t")[nm].transform("median"))
    complete = panel.dropna(subset=["ret"] + names).reset_index(drop=True)
    return panel, complete, names, coverage


def standardize(complete: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Cross-sectional winsorize (1/99) + z-score per month per char.

    Uses only month-t cross-section -> no look-ahead. Removes scale/units so
    Gamma maps comparable instruments. KPS rank/z-normalize characteristics.
    """
    out = complete.copy()
    for nm in names:
        z = np.full(len(out), np.nan)
        for t, g in out.groupby("t", sort=False):
            x = g[nm].to_numpy()
            lo, hi = np.nanpercentile(x, [1, 99])
            xw = np.clip(x, lo, hi)
            mu, sd = np.nanmean(xw), np.nanstd(xw)
            z[g.index] = (xw - mu) / sd if sd > 0 else 0.0
        out[nm] = z
    return out