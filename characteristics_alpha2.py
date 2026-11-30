"""③ batch-2 因子特征模块（2026-11-14，负责人「把这三步都做」之第三步）。

在 characteristics_alpha（10 候选）基础上，用已核实的季报新字段 + 年报优先股字段
再扩一批，并修正季节性动量的 horizon。所有字段语义先经 verify_q_fields.py 实测：

  季度流量（sum4/年报≈1.000，可直接当季用，无需去累计）：
    ibq / oancfq / oibdpq / xrdq / dpq
  资产负债表存量（无 YTD 问题，滞后=上一季度 shift(1)）：
    atq / ceqq / actq / cheq / lctq / dlcq / txpq
  年报优先股（Davis-Fama-French 2000 账面权益精修）：pstkrv > pstkl > pstk

新增因子：
  季报 6（rdq 真 PIT as-of，审计 P0-2 修复；旧固定 +4mo 对慢公告者前视）：
    roe_q     = ibq / ceqq_{q-1}        季度净资产收益率（盈利/质量）
    roa_q     = ibq / atq_{q-1}         季度总资产收益率
    op_q      = oibdpq / atq            季度经营盈利（年报 op 的季度版）
    cash_op_q = (oibdpq-(ibq-oancfq))/atq  季度现金经营盈利
    rd_q      = xrdq / atq              季度研发强度（xrdq 缺→0，未披露≈无研发）
    accr_bs_q = 季度资产负债表应计 / atq_{q-1}（Sloan 1996/Richardson 2005 季度版，
                Δ=季环比；dpq 为季度折旧流量，已核实）
  年报 1：
    bm_p      = 精修账面权益 / ME        优先股按赎回/清算价值扣（更准的账面市值比）
  价量 1（horizon 修正）：
    seas_mom_hs = 过去5年「下一日历月」收益均值（Heston-Sadka 2008 正确 horizon）
                原版 seas_mom 用「当前日历月」历史预测下月（不同日历月）=误配；
                修正版用日历月(j+1)的历史均值预测 j+1 月收益，对齐同日历月。
                滞后 j-11/-23/-35/-47/-59 均≥11mo，严格无前视。

防前视：所有滞后在季报/年报层面按 (gvkey,datadate) 排序后 shift(1)，再走
merge_comp_crsp 月末 as-of（avail<=t，stale 置 NaN）。绝不把基本面 join 到日频。
每个因子返回 (rebal × permno) DataFrame，非 universe / 源缺失处 NaN。
不改动任何其他文件。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_loader import load_comp, crsp_monthend_me, merge_comp_crsp
from factors import FactorData, _monthly
from characteristics import _to_rebal_frame

# 季报所需列（全部经 verify_q_fields.py 实测语义；rdq 用于真 PIT avail，审计 P0-2）
Q_COLS2 = ["gvkey", "datadate", "fyearq", "fqtr", "rdq", "ibq", "atq", "ceqq",
           "actq", "cheq", "lctq", "dlcq", "txpq", "dpq", "xrdq", "oibdpq", "oancfq"]
Q_CHARS2 = ["roe_q", "roa_q", "op_q", "cash_op_q", "rd_q", "accr_bs_q"]
# 年报精修账面权益所需列
A_COLS2 = ["gvkey", "datadate", "ceq", "seq", "pstk", "pstkrv", "pstkl", "txditc"]
A_CHARS2 = ["bm_p"]
P_CHARS2 = ["seas_mom_hs"]
ALL_ALPHA2_CHARS = Q_CHARS2 + A_CHARS2 + P_CHARS2


def quarterly_chars_alpha2(d: FactorData) -> dict[str, pd.DataFrame]:
    """季报 6 因子，rdq 真 PIT as-of（审计 P0-2：旧固定 +4mo 对慢公告者前视）。

    资产负债表存量滞后 = 上一季度（shift(1)，季报按 datadate 排序后近似连续季度）；
    季度流量（ibq/oibdpq/oancfq/xrdq/dpq）直接当季用（已核实非 YTD）。
    """
    fq = load_comp("q", columns=Q_COLS2)
    fq["gvkey"] = fq["gvkey"].astype(str)
    fq = fq.sort_values(["gvkey", "datadate"])
    g = fq.groupby("gvkey")
    for c in ["atq", "ceqq", "actq", "cheq", "lctq", "dlcq", "txpq"]:
        fq[c + "_lag"] = g[c].shift(1)            # 上一季度存量

    atq = fq["atq"]
    atq_lag = fq["atq_lag"]
    with np.errstate(divide="ignore", invalid="ignore"):
        fq["roe_q"] = fq["ibq"] / fq["ceqq_lag"].where(fq["ceqq_lag"] > 0)
        fq["roa_q"] = fq["ibq"] / atq_lag.where(atq_lag > 0)
        fq["op_q"] = fq["oibdpq"] / atq.where(atq > 0)
        fq["cash_op_q"] = (fq["oibdpq"] - (fq["ibq"] - fq["oancfq"])) / atq.where(atq > 0)
        fq["rd_q"] = fq["xrdq"].fillna(0.0) / atq.where(atq > 0)
        # 季度资产负债表应计：(Δ流动资产−Δ现金)−(Δ流动负债−Δ短期债−Δ应交税)−折旧
        d_ca = fq["actq"] - fq["actq_lag"]
        d_cash = fq["cheq"] - fq["cheq_lag"]
        d_cl = fq["lctq"] - fq["lctq_lag"]
        d_std = fq["dlcq"] - fq["dlcq_lag"]
        d_tp = fq["txpq"] - fq["txpq_lag"]
        accr = (d_ca - d_cash) - (d_cl - d_std - d_tp) - fq["dpq"]
        fq["accr_bs_q"] = accr / atq_lag.where(atq_lag > 0)

    me = crsp_monthend_me(decisions=d.rebal)
    m = merge_comp_crsp(fq, me, freq="q")
    del fq, me
    out = {}
    for nm in Q_CHARS2:
        piv = m.pivot(index="date", columns="permno", values=nm)
        out[nm] = _to_rebal_frame(piv, d)
    return out


def annual_chars_alpha2(d: FactorData) -> dict[str, pd.DataFrame]:
    """年报精修账面市值比 bm_p：优先股按赎回价值 pstkrv > 清算 pstkl > 账面 pstk 扣。

    Davis-Fama-French(2000) / Fama-French(1993) 标准：账面权益 = 普通股权益 + 递延税
    − 优先股（赎回价值最贴近真实清算索取权）。与既有 bm（用 pstk）对照。
    """
    fa = load_comp("a", columns=A_COLS2)
    fa["gvkey"] = fa["gvkey"].astype(str)
    me = crsp_monthend_me(decisions=d.rebal)
    m = merge_comp_crsp(fa, me, freq="a")
    del fa, me
    ps = m["pstkrv"].fillna(m["pstkl"]).fillna(m["pstk"]).fillna(0.0)
    be = m["ceq"].fillna(m["seq"]) + m["txditc"].fillna(0.0) - ps
    be = be.where(be > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        m["bm_p"] = be / m["ME"]
    piv = m.pivot(index="date", columns="permno", values="bm_p")
    return {"bm_p": _to_rebal_frame(piv, d)}


def price_chars_alpha2(d: FactorData) -> dict[str, pd.DataFrame]:
    """季节性动量：修正版 seas_mom_hs + 原版 seas_mom（对照），均由 _monthly 算，
    不加载日频价格（省内存）。

    _monthly: mv[k]=日历月 k 当月收益；forward_returns: fwd[j]=月 j+1 收益。
    修正版（Heston-Sadka 2008）：要预测月 j+1，信号用「日历月(j+1)」历史均值
      = mv[j-11/-23/-35/-47/-59]（均滞后≥11mo，无前视），同日历月对齐。
    原版（误配 horizon）：用 mv[j-12/-24/-36/-48/-60]（日历月 j）预测 j+1（不同
      日历月）——保留仅作对照，实证比较 horizon 修正的效果。
    """
    mret, _, _ = _monthly(d)
    mv = mret.values
    seas_hs = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    seas_orig = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j in range(len(d.rebal)):
        # 修正版：日历月(j+1) 的历史均值
        lags_h = [l for l in (j - 11, j - 23, j - 35, j - 47, j - 59) if l >= 0]
        if len(lags_h) >= 3:
            block = mv[lags_h]
            cnt = (~np.isnan(block)).sum(0)
            avg = np.nanmean(block, axis=0)
            avg[cnt < 3] = np.nan
            seas_hs.iloc[j] = np.where(d.univ.iloc[j].values, avg, np.nan)
        # 原版：日历月 j 的历史均值（horizon 错配）
        lags_o = [l for l in (j - 12, j - 24, j - 36, j - 48, j - 60) if l >= 0]
        if len(lags_o) >= 3:
            block = mv[lags_o]
            cnt = (~np.isnan(block)).sum(0)
            avg = np.nanmean(block, axis=0)
            avg[cnt < 3] = np.nan
            seas_orig.iloc[j] = np.where(d.univ.iloc[j].values, avg, np.nan)
    return {"seas_mom_hs": seas_hs, "seas_mom": seas_orig}


def hold_quarterly(sig: pd.DataFrame, d: FactorData) -> pd.DataFrame:
    """把月频信号改为「季末调仓、季内持有」以降换手（用于 sue_q）。

    季末月(3/6/9/12)取当季信号，其余月沿用上一季末截面；掩码到当月 universe
    （季内退出 universe 的名字剔除，新进入者季内不建仓）。沿用值来自更早的季末
    （<t），严格无前视。
    """
    out = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    last = None
    for j, t in enumerate(d.rebal):
        if t.month in (3, 6, 9, 12):
            last = sig.iloc[j].values.copy()
        if last is not None:
            out.iloc[j] = last
    return out.where(d.univ)


def all_chars_alpha2(d: FactorData) -> dict[str, pd.DataFrame]:
    """batch-2 全部新特征（6 季报 + 1 年报精修 + 1 价量修正）。"""
    return {**quarterly_chars_alpha2(d), **annual_chars_alpha2(d),
            **price_chars_alpha2(d)}
