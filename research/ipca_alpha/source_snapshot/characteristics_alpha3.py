"""④ batch-3 因子特征模块（2026-11-14，负责人「把现在可以测试的单因子都测试一遍，
再按不同来源的因子质量判断四个方向哪个能真正挖出 alpha」）。

本批 = 四路广搜候选名单（results/factor_candidates_batch3.md）里**本地数据可实现、
且从未过单因子 alpha 流水线**的因子，按**四个来源渠道**打标，供「按来源评估 alpha 质量」：

  A 学术论文（10）：净股权融资 / 资产增长 / 资本投资 / Piotroski F / 特质波动 /
                    MAX / Amihud 非流动性 / 52 周高 / BAB / 已实现偏度
  B 机构研报（2）：低波动（Robeco/USMV）/ QMJ-safety（AQR）
  C 量化赛事（2）：WorldQuant 公式化 alpha#101 / #12（月频化，探索性）
  D Kaggle+因子库（1）：Optiver 范围波动（Parkinson OHLC，低波异象）

数据实测纠错（真数据核验，2026-11-14）：调研子智能体曾称「净派息≈tot_ret−ret」——
证伪：tot_ret−ret 非零仅 0.0223% 行且 100% 与 delret 相关 → 是**退市调整非分红**
（CRSP ret 本已含分红）。故 net_payout 本地不可实现（派息分量需 Compustat dv，WRDS），
已从可测集剔除。noa/org_cap 与已测 accr/accr_bs_q 重叠或不在名单 → 不重复测。
conservative_formula（缺派息腿）/ TSMOM（市场级择时非横截面）/ PEAD-event（需 rdq
事件进场）→ 不合月频横截面流水线，单独标注、本批不测。

防前视（与既有 batch 完全同口径）：
  * 基本面：Compustat 年报固定滞后 PIT（merge_comp_crsp，avail<=t，年报 +6mo，
    stale 置 NaN）；所有滞后在年报层面按 (gvkey,datadate) 排序后 shift(1)；gvkey 字符串。
  * 价量：t 日信号只用 <=t 的日频数据（窗口止于 rebal 日 i）；evaluate 在 t+1 起交易。
  * 绝不把基本面 join 到日频（~100x 爆炸）；月末 as-of 后 pivot 到 (rebal×permno)。

每个因子返回 (rebal × permno) DataFrame，非 universe / 源缺失处 NaN。
不改动 characteristics.py / characteristics_alpha.py / characteristics_alpha2.py / factors.py。
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from data_loader import load_comp, load_crsp, crsp_monthend_me, merge_comp_crsp
from factors import FactorData, _ols_beta
from characteristics import _to_rebal_frame

# --- 来源标签（四渠道）：供 factor_alpha3 按来源聚合评估 ---
SOURCE = {
    # A 学术论文
    "net_equity_iss": "A 学术论文", "asset_growth": "A 学术论文",
    "capital_inv": "A 学术论文", "f_score": "A 学术论文",
    "idio_vol": "A 学术论文", "max_ret": "A 学术论文", "amihud": "A 学术论文",
    "high52w": "A 学术论文", "bab": "A 学术论文", "realized_skew": "A 学术论文",
    # B 机构研报
    "low_vol": "B 机构研报", "qmj_safety": "B 机构研报",
    # C 量化赛事
    "wq_alpha101": "C 量化赛事", "wq_alpha12": "C 量化赛事",
    # D Kaggle+因子库
    "range_vol": "D Kaggle+因子库",
}
# 经济方向先验（定向用，绝不用实现 IC 挑向 → 防前视）
EXPECT_SIGN = {
    "net_equity_iss": -1, "asset_growth": -1, "capital_inv": -1, "f_score": +1,
    "idio_vol": -1, "max_ret": -1, "amihud": +1, "high52w": +1, "bab": -1,
    "realized_skew": -1, "low_vol": -1, "qmj_safety": +1,
    "wq_alpha101": -1, "wq_alpha12": +1, "range_vol": -1,
}
A_CHARS3 = ["net_equity_iss", "asset_growth", "capital_inv", "f_score",
            "idio_vol", "max_ret", "amihud", "high52w", "bab", "realized_skew"]
B_CHARS3 = ["low_vol", "qmj_safety"]
C_CHARS3 = ["wq_alpha101", "wq_alpha12"]
D_CHARS3 = ["range_vol"]
ALL_ALPHA3_CHARS = A_CHARS3 + B_CHARS3 + C_CHARS3 + D_CHARS3

# 年报所需列（F-score 9 项 + 资产增长 + 资本投资 + QMJ 杠杆；ajex 用于拆股调整股本）
A_COLS3 = ["gvkey", "datadate", "at", "ni", "oancf", "capx", "dltt",
           "act", "lct", "csho", "sale", "cogs", "ajex"]
LN2 = np.log(2.0)


def fundamental_chars_alpha3(d: FactorData) -> dict[str, pd.DataFrame]:
    """年报 3 因子 + QMJ 杠杆分量，固定滞后 PIT（+6mo as-of），与既有 batch 同口径。

    asset_growth = at/at_lag − 1（Cooper-Gulen-Petkova 2009；高→低收益，预期 −1）
    capital_inv  = capx/at（Titman-Wei-Xie 2004；高投资→低收益，预期 −1）
    f_score      = Piotroski(2000) 9 项二值求和（0–9；高→高收益，预期 +1）
    _lev         = dltt/at（QMJ-safety 的杠杆分量，稍后与 beta 合成）

    F-score 9 项（Piotroski 2000, JAR）：ROA>0、ΔROA>0、CFO>0、CFO>ROA（应计质量）、
    Δ杠杆<0、Δ流动比率>0、无增发（csho<=csho_lag）、Δ毛利率>0、Δ周转率>0。
    所有滞后 shift(1)＝上一财年；缺基础数据（at<=0/ni 缺/ lag 缺）处 f_score=NaN，
    避免首年/缺失伪影。
    """
    fa = load_comp("a", columns=A_COLS3)
    fa["gvkey"] = fa["gvkey"].astype(str)
    fa = fa.sort_values(["gvkey", "datadate"])
    g = fa.groupby("gvkey")
    # 拆股调整股本（审计 P1-N：原始 csho 不抗拆股，2:1 拆股会被误判为增发；
    # 与 characteristics.py issuance 同口径 csho×ajex）
    fa["shares_adj"] = fa["csho"] * fa["ajex"]
    for c in ["at", "dltt", "act", "lct", "csho", "sale", "cogs", "shares_adj"]:
        fa[c + "_lag"] = g[c].shift(1)

    at = fa["at"].where(fa["at"] > 0)
    at_lag = fa["at_lag"].where(fa["at_lag"] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        fa["asset_growth"] = at / at_lag - 1.0
        fa["capital_inv"] = fa["capx"] / at
        fa["_lev"] = fa["dltt"].fillna(0.0) / at
        # F-score 中间量
        roa = fa["ni"] / at
        roa_lag = g["ni"].shift(1) / at_lag
        cfo = fa["oancf"] / at
        lever = fa["dltt"].fillna(0.0) / at
        lever_lag = fa["dltt_lag"].fillna(0.0) / at_lag
        liquid = fa["act"] / fa["lct"].where(fa["lct"] > 0)
        liquid_lag = fa["act_lag"] / fa["lct_lag"].where(fa["lct_lag"] > 0)
        margin = (fa["sale"] - fa["cogs"]) / fa["sale"].where(fa["sale"] > 0)
        margin_lag = (fa["sale_lag"] - fa["cogs_lag"]) / fa["sale_lag"].where(fa["sale_lag"] > 0)
        turn = fa["sale"] / at
        turn_lag = fa["sale_lag"] / at_lag
        f = pd.DataFrame(index=fa.index)
        # 每个分量仅在其全部输入非缺时计分，否则 NaN（缺失≠0分，避免 F 分数被系统性低估）
        f["roa"] = (roa > 0).astype(float).where(roa.notna())
        f["droa"] = (roa > roa_lag).astype(float).where(roa.notna() & roa_lag.notna())
        f["cfo"] = (cfo > 0).astype(float).where(cfo.notna())
        f["accr"] = (cfo > roa).astype(float).where(cfo.notna() & roa.notna())
        f["dlever"] = (lever < lever_lag).astype(float).where(lever.notna() & lever_lag.notna())
        f["dliquid"] = (liquid > liquid_lag).astype(float).where(liquid.notna() & liquid_lag.notna())
        f["eq"] = (fa["shares_adj"] <= fa["shares_adj_lag"]).astype(float).where(
            fa["shares_adj"].notna() & fa["shares_adj_lag"].notna())
        f["dmargin"] = (margin > margin_lag).astype(float).where(margin.notna() & margin_lag.notna())
        f["dturn"] = (turn > turn_lag).astype(float).where(turn.notna() & turn_lag.notna())
        # 9 项齐全才给总分（min_count=9）；任一分量输入缺失 → NaN，绝不以 0 分混入
        fa["f_score"] = f.sum(axis=1, min_count=9)

    me = crsp_monthend_me(decisions=d.rebal)
    m = merge_comp_crsp(fa, me, freq="a")
    del fa, me
    gc.collect()
    out = {}
    for nm in ["asset_growth", "capital_inv", "f_score", "_lev"]:
        piv = m.pivot(index="date", columns="permno", values=nm)
        out[nm] = _to_rebal_frame(piv, d)
    del m
    gc.collect()
    return out


def _resid_std(Y: np.ndarray, X: np.ndarray, min_obs: int) -> np.ndarray:
    """逐股回归 Y~X 的残差标准差（T×N → N）。不足观测处 NaN。用于 idio_vol。"""
    beta, ok = _ols_beta(Y, X, min_obs)
    E = Y - X @ beta.T
    E = np.where(np.isnan(Y), np.nan, E)
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(E, axis=0, ddof=X.shape[1])
    sd[~ok] = np.nan
    return sd


def _topk_mean(Y: np.ndarray, k: int, min_obs: int) -> np.ndarray:
    """逐股取最大 k 个值的均值（T×N → N）。用于 MAX（Bali 2011）。"""
    M = ~np.isnan(Y)
    cnt = M.sum(0)
    Ys = np.sort(np.where(M, Y, -np.inf), axis=0)     # 升序，NaN→-inf 沉底
    top = Ys[-k:, :]                                   # 最大 k 个
    top = np.where(np.isfinite(top), top, np.nan)
    with np.errstate(invalid="ignore"):
        out = np.nanmean(top, axis=0)
    out[cnt < min_obs] = np.nan
    return out


def crsp_daily_chars_alpha3(d: FactorData) -> dict[str, pd.DataFrame]:
    """CRSP 日频 11 因子 + beta 分量。只加载 5 个新列（adjopen/adjhigh/adjlow/vol/shrout），
    其余复用 FactorData（ret/close/dollarvol/ff）。窗口止于 rebal 日 i（<=t，无前视）。

    复用 d 的：ret=tot_ret（含退市）、close=adjclose、dollarvol=|prc|·vol、ff=FF 日频。
    一次加载 5 新列 → pivot → 逐 rebal 切片算 → 立即 del + gc（负责人「及时释放内存」）。
    """
    rv = d.ret.values                       # T×N tot_ret
    cv = d.close.values                     # T×N adjclose
    dv = d.dollarvol.values                 # T×N |prc|·vol
    mk = d.ff["mktrf"].values
    fac3 = d.ff[["mktrf", "smb", "hml"]].values
    N = cv.shape[1]
    cols = d.close.columns

    print("    [batch-3] 加载 6 个新日频列（adjopen/adjhigh/adjlow/vol/shrout/cfacshr）...", flush=True)
    px = load_crsp(columns=["permno", "date", "adjopen", "adjhigh", "adjlow", "vol", "shrout", "cfacshr"],
                   start=d.close.index.min(), end=d.close.index.max(), float32=True)
    panels = {}
    for c in ["adjopen", "adjhigh", "adjlow", "vol", "shrout", "cfacshr"]:
        p = px.pivot(index="date", columns="permno", values=c).sort_index()
        panels[c] = p.reindex(index=d.close.index, columns=cols).values
    del px
    gc.collect()
    ao, ah, al, vol, shr, cfs = (panels["adjopen"], panels["adjhigh"], panels["adjlow"],
                                 panels["vol"], panels["shrout"], panels["cfacshr"])
    # 拆股调整股本（审计 P1-N）：shrout×cfacshr 跨拆股连续（已数值验证：
    # adjclose×shares_adj≡|prc|×shrout；AAPL 2014 7:1 拆股处 raw 跳 log7、调整后连续）。
    shr_adj = shr * cfs

    names = ["net_equity_iss", "idio_vol", "max_ret", "amihud", "high52w", "bab",
             "realized_skew", "low_vol", "range_vol", "wq_alpha101", "wq_alpha12", "_beta"]
    out = {nm: pd.DataFrame(np.nan, index=d.rebal, columns=cols) for nm in names}
    W252, W21 = 252, 21

    for j, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        cidx = np.where(d.univ.iloc[j].values)[0]
        if len(cidx) < 10:
            continue
        u = d.univ.iloc[j].values

        # --- 252 日窗（止于 i，<=t）---
        if i >= W252 - 1:
            s252 = slice(i - W252 + 1, i + 1)
            r252 = rv[s252][:, cidx]
            # low_vol：总波动 std
            lv = np.nanstd(r252, axis=0, ddof=1)
            cnt = (~np.isnan(r252)).sum(0)
            lv[cnt < 120] = np.nan
            out["low_vol"].iloc[j, cidx] = lv
            # bab：市场 beta（ret ~ 1 + mktrf）
            Xb = np.column_stack([np.ones(W252), mk[s252]])
            if not np.isnan(Xb).any():
                beta, ok = _ols_beta(r252, Xb, 120)
                b = beta[:, 1]
                b[~ok] = np.nan
                out["bab"].iloc[j, cidx] = b
                out["_beta"].iloc[j, cidx] = b
            # high52w：adjclose / 252 日 adjhigh 最大
            hmax = np.nanmax(ah[s252][:, cidx], axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                h52 = cv[i, cidx] / hmax
            h52[~np.isfinite(h52)] = np.nan
            out["high52w"].iloc[j, cidx] = np.where(u[cidx], h52, np.nan)
            # net_equity_iss：log(shares_adj_t / shares_adj_{t-252})（Pontiff-Woodgate 2008）
            # 用拆股调整股本（审计 P1-N：原始 shrout 把拆股误判为发行）
            s_now, s_lag = shr_adj[i, cidx], shr_adj[i - W252 + 1, cidx]
            with np.errstate(divide="ignore", invalid="ignore"):
                nei = np.log(s_now / s_lag)
            nei[(s_now <= 0) | (s_lag <= 0) | ~np.isfinite(nei)] = np.nan
            out["net_equity_iss"].iloc[j, cidx] = nei

        # --- 21 日窗（止于 i，<=t）---
        if i >= W21 - 1:
            s21 = slice(i - W21 + 1, i + 1)
            r21 = rv[s21][:, cidx]
            cnt21 = (~np.isnan(r21)).sum(0)
            # idio_vol：FF3 残差 std（Ang-Hodrick-Xing-Zhang 2006）
            Xf = np.column_stack([np.ones(W21), fac3[s21]])
            if not np.isnan(Xf).any():
                iv = _resid_std(r21, Xf, 15)
                out["idio_vol"].iloc[j, cidx] = iv
            # max_ret：最大 5 个日收益均值（Bali-Cakici-Whitelaw 2011）
            out["max_ret"].iloc[j, cidx] = _topk_mean(r21, 5, 15)
            # realized_skew：√N·Σr³/(Σr²)^1.5（Amaya et al. 2015）
            r0 = np.where(np.isnan(r21), 0.0, r21)
            n = cnt21.astype(float)
            s2 = (r0 ** 2).sum(0)
            s3 = (r0 ** 3).sum(0)
            with np.errstate(divide="ignore", invalid="ignore"):
                skew = np.sqrt(n) * s3 / np.power(s2, 1.5)
            skew[(cnt21 < 15) | (s2 <= 0)] = np.nan
            out["realized_skew"].iloc[j, cidx] = skew
            # amihud：mean(|ret| / dollarvol)（Amihud 2002；×1e6 仅缩放，不影响排序）
            d21 = dv[s21][:, cidx]
            with np.errstate(divide="ignore", invalid="ignore"):
                illiq = np.abs(r21) / np.where(d21 > 0, d21, np.nan)
            am = np.nanmean(illiq, axis=0) * 1e6
            am[cnt21 < 15] = np.nan
            out["amihud"].iloc[j, cidx] = am
            # range_vol：Parkinson OHLC 范围波动（Optiver Kaggle 测度族；低波异象）
            with np.errstate(divide="ignore", invalid="ignore"):
                hl = np.log(ah[s21][:, cidx] / al[s21][:, cidx])
                pk = hl ** 2 / (4.0 * LN2)
            pk[~np.isfinite(pk)] = np.nan
            rvol = np.sqrt(np.nanmean(pk, axis=0))
            rcnt = (~np.isnan(pk)).sum(0)
            rvol[rcnt < 15] = np.nan
            out["range_vol"].iloc[j, cidx] = rvol
            # wq_alpha101：(close−open)/(high−low+.001) 21 日均（Kakushadze 2016 #101）
            with np.errstate(divide="ignore", invalid="ignore"):
                a101 = (cv[s21][:, cidx] - ao[s21][:, cidx]) / (ah[s21][:, cidx] - al[s21][:, cidx] + 0.001)
            a101m = np.nanmean(a101, axis=0)
            a101m[cnt21 < 15] = np.nan
            out["wq_alpha101"].iloc[j, cidx] = a101m
            # wq_alpha12：sign(Δvol)·(−日价格收益) 21 日均（Kakushadze 2016 #12）
            # 原版用 −Δclose（价格差），被高价股（BRK.A 等）量纲主导 → 改用 −日收益
            # （=−Δclose/close，尺度无关），保留「量价背离」经济意图，公平横截面检验。
            dvol = np.diff(vol[s21][:, cidx], axis=0)
            c21 = cv[s21][:, cidx]
            with np.errstate(divide="ignore", invalid="ignore"):
                pr = c21[1:] / c21[:-1] - 1.0          # 日价格收益（尺度无关）
            a12 = np.sign(dvol) * (-pr)
            a12m = np.nanmean(a12, axis=0)
            a12m[cnt21 < 15] = np.nan
            out["wq_alpha12"].iloc[j, cidx] = a12m

    del panels, ao, ah, al, vol, shr, rv, cv, dv
    gc.collect()
    return out


def qmj_safety(d: FactorData, beta: pd.DataFrame, lev: pd.DataFrame) -> pd.DataFrame:
    """QMJ-safety（Asness-Frazzini-Pedersen 2019, AQR）：低 beta + 低杠杆，截面 z-score 合成。

    safety = −[z(beta) + z(leverage)]（高 safety＝低 beta+低杠杆→高预期收益，预期 +1）。
    只取 safety 分量避开盈利重叠（盈利已证稀释动量）。逐 rebal 在 universe 内 z-score。
    """
    out = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    bv, lv = beta.values, lev.values
    for j in range(len(d.rebal)):
        u = d.univ.iloc[j].values
        b, l = bv[j], lv[j]
        ok = u & np.isfinite(b) & np.isfinite(l)
        if ok.sum() < 30:
            continue
        zb = (b - np.nanmean(b[ok])) / (np.nanstd(b[ok]) + 1e-12)
        zl = (l - np.nanmean(l[ok])) / (np.nanstd(l[ok]) + 1e-12)
        safety = -(zb + zl)
        out.iloc[j] = np.where(ok, safety, np.nan)
    return out


def all_chars_alpha3(d: FactorData) -> dict[str, pd.DataFrame]:
    """batch-3 全部 15 个新特征（A10 + B2 + C2 + D1），按来源打标。"""
    fund = fundamental_chars_alpha3(d)
    daily = crsp_daily_chars_alpha3(d)
    lev = fund.pop("_lev")
    beta = daily.pop("_beta")
    qmj = qmj_safety(d, beta, lev)
    del lev, beta
    gc.collect()
    chars = {**fund, **daily, "qmj_safety": qmj}
    # 只保留 15 个目标因子（顺序按来源）
    return {nm: chars[nm] for nm in ALL_ALPHA3_CHARS}
