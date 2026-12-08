"""④ batch-4 因子特征模块（2026-11-16，负责人「除了ML都回测」+「学习构造因子的方法，
找到属于自己的因子」）。

本批 = 17 个新单因子，按四来源打标（11 复用 + 6 自有构造）：
  A 学术论文（4）：经营杠杆 op_lev(Novy-Marx 2011) / 价格延迟 price_delay(Hou-Moskowitz 2005) /
                   显著性 salience(Cosemans-Frehen 2021，正交 MAX 后 salience_orth 为准) /
                   信息离散度 fip_id(Da-Gur-Warachka 2014 FIP，动量条件器)
  B 机构研报（3）：量价背离 pv_diverge(国金2022 Alpha掘金系列之二，日频改编) / 异常换手 abnormal_to(华泰多因子系列之五) /
                   换手拆分反转 to_split_rev(开源魏建榕，CRSP 无成交笔数→用换手 split)
  C 量化赛事（3）：WQ alpha#40 wq_alpha40 / CLV 动量 clv_mom / 换手 z to_zscore
  D 自有构造（6）：安静动量 quiet_mom / 日内动量 intra_mom / 行业换手冲击 ind_turn_shock /
                   量条件 CLV vclv / 秩背离 rank_div / 跳跃度 jumpiness
  （B4 波动管理动量 = 因子级缩放器，不进截面名单，见 factor_alpha4.py [3b]）

数据实测核实（2026-11-16）：CRSP turnover 列 = vol/(shrout·1000)（(vol/shrout)/turnover=1000
逐分位核实）→ 对 rank/quantile/ratio/zscore **尺度不变**，TO 类因子直接载 turnover；
C1 另载 vol（WQ 语义 rank(股数成交量)≠rank(换手)）。Compustat 年报含 at/cogs/xsga →
A1 经营杠杆本地全可实现，无需 WRDS。

防前视（与既有 batch 完全同口径）：
  * 基本面：Compustat 年报固定滞后 PIT（merge_comp_crsp，avail<=t，+6mo，stale 置 NaN）；
    gvkey 字符串。A1 严格缺失（cogs 与 xsga 均非 NaN 才计，绝不 fillna(0)）。
  * 价量：t 日信号只用 <=t 的日频数据（窗口止于 rebal 日 i；formation 窗止于 i-21）；
    evaluate 在 t+1 起交易。算子见 alpha_ops.py（含无前视性质自测）。
  * 绝不把基本面 join 到日频；月末 as-of 后 pivot 到 (rebal×permno)。
  * 行业：as-of SIC2（load_industry_map，secinfostartdt<=t，绝不回填最终 SIC）。

每个因子返回 (rebal × permno) DataFrame，非 universe / 源缺失处 NaN。
低波族 LOW_VOL_FAMILY（salience/salience_orth/jumpiness）→ 强制 beta 渠道证伪。
不改动 characteristics*.py / factors.py / factor_eval.py。
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from data_loader import load_comp, load_crsp, crsp_monthend_me, merge_comp_crsp
from factors import FactorData, _ols_beta
from characteristics import _to_rebal_frame
from characteristics_alpha3 import _topk_mean
from factor_fundamentals_ext import load_industry_map
import alpha_ops as ops

# --- 来源标签（四渠道）：供 factor_alpha4 按来源聚合评估 ---
SOURCE = {
    "op_lev": "A 学术论文", "price_delay": "A 学术论文",
    "salience": "A 学术论文", "salience_orth": "A 学术论文", "fip_id": "A 学术论文",
    "pv_diverge": "B 机构研报", "abnormal_to": "B 机构研报", "to_split_rev": "B 机构研报",
    "wq_alpha40": "C 量化赛事", "clv_mom": "C 量化赛事", "to_zscore": "C 量化赛事",
    "quiet_mom": "D 自有构造", "intra_mom": "D 自有构造", "ind_turn_shock": "D 自有构造",
    "vclv": "D 自有构造", "rank_div": "D 自有构造", "jumpiness": "D 自有构造",
}
# 经济方向先验（定向用，绝不用实现 IC 挑向 → 防前视）
EXPECT_SIGN = {
    "op_lev": +1, "price_delay": +1, "salience": -1, "salience_orth": -1,
    "fip_id": +1,        # 弱先验：连续信息路径→动量延续（条件器，独立腿先验弱）
    "pv_diverge": -1, "abnormal_to": -1, "to_split_rev": -1,
    "wq_alpha40": -1, "clv_mom": +1, "to_zscore": -1,
    "quiet_mom": +1, "intra_mom": +1, "ind_turn_shock": -1,
    "vclv": +1,          # 文档化先验：高量日收盘位置=被量确认方向→延续；探索性，可能反转
    "rank_div": -1, "jumpiness": -1,
}
# 截面关名单（A3 以正交 MAX 后的 salience_orth 为决策代表；raw salience 另返回供透明）
A_CHARS4 = ["op_lev", "price_delay", "salience_orth", "fip_id"]
B_CHARS4 = ["pv_diverge", "abnormal_to", "to_split_rev"]
C_CHARS4 = ["wq_alpha40", "clv_mom", "to_zscore"]
D_CHARS4 = ["quiet_mom", "intra_mom", "ind_turn_shock", "vclv", "rank_div", "jumpiness"]
ALL_ALPHA4_CHARS = A_CHARS4 + B_CHARS4 + C_CHARS4 + D_CHARS4      # 16 截面因子
LOW_VOL_FAMILY = ["salience", "salience_orth", "jumpiness"]        # beta 证伪强制名单

A_COLS4 = ["gvkey", "datadate", "at", "cogs", "xsga"]
LN2 = np.log(2.0)
GK_COEF = 2.0 * LN2 - 1.0
SAL_THETA = 0.1       # 显著性 σ 分母稳定项（BGS/CF）
SAL_DELTA = 0.7       # 显著性 rank 衰减权重


def fundamental_chars_alpha4(d: FactorData) -> dict[str, pd.DataFrame]:
    """A1 经营杠杆 op_lev=(cogs+xsga)/at（Novy-Marx 2011），固定滞后 PIT（+6mo as-of）。

    严格缺失：cogs 与 xsga 任一缺 → (cogs+xsga) 传播 NaN → op_lev NaN（绝不 fillna(0)，
    避免把缺失当零成本系统性高估经营杠杆）。at<=0 → NaN（审计 A2 口径）。
    """
    fa = load_comp("a", columns=A_COLS4)
    fa["gvkey"] = fa["gvkey"].astype(str)
    fa = fa.sort_values(["gvkey", "datadate"])
    n_cogs = int(fa["cogs"].notna().sum())
    n_xsga = int(fa["xsga"].notna().sum())
    n_both = int((fa["cogs"].notna() & fa["xsga"].notna()).sum())
    print(f"    [A1] 年报覆盖：cogs {n_cogs}/{len(fa)}，xsga {n_xsga}/{len(fa)}，"
          f"两者齐全 {n_both}/{len(fa)}（{n_both/len(fa):.3f}）", flush=True)
    at = fa["at"].where(fa["at"] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        fa["op_lev"] = (fa["cogs"] + fa["xsga"]) / at     # NaN 传播＝严格缺失
    me = crsp_monthend_me(decisions=d.rebal)
    m = merge_comp_crsp(fa, me, freq="a")
    del fa, me
    gc.collect()
    piv = m.pivot(index="date", columns="permno", values="op_lev")
    out = {"op_lev": _to_rebal_frame(piv, d)}
    del m, piv
    gc.collect()
    return out


def _r2(Y: np.ndarray, X: np.ndarray, beta: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """逐股回归 R²=1−SSR/SST（NaN 掩码）。不足观测/ SST<=0 → NaN。用于 price_delay。"""
    E = Y - X @ beta.T
    E = np.where(np.isnan(Y), np.nan, E)
    ssr = np.nansum(E ** 2, axis=0)
    mu = np.nanmean(Y, axis=0)
    sst = np.nansum((Y - mu) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = 1.0 - ssr / sst
    r2[(~ok) | (sst <= 0)] = np.nan
    return r2


def crsp_daily_chars_alpha4(d: FactorData) -> dict[str, pd.DataFrame]:
    """CRSP 日频 14 因子 + _max_ret 辅助。一次载 6 新列（adjopen/adjhigh/adjlow/high/vol/turnover），
    其余复用 FactorData（ret=tot_ret/close=adjclose/mcap=mvel1滞后/ff）。窗口止于 rebal 日 i
    （<=t，无前视）；formation 窗止于 i-21。逐 rebal 切片算 → 立即 del+gc。
    """
    rv = d.ret.values                       # T×N tot_ret（含退市）
    cv = d.close.values                     # T×N adjclose
    mk = d.ff["mktrf"].values               # T 市场日收益
    mcap = d.mcap.values                    # T×N mvel1（滞后市值，<=t）
    cols = d.close.columns
    N = cv.shape[1]

    print("    [batch-4] 加载 6 个新日频列（adjopen/adjhigh/adjlow/high/vol/turnover）...", flush=True)
    px = load_crsp(columns=["permno", "date", "adjopen", "adjhigh", "adjlow", "high", "vol", "turnover"],
                   start=d.close.index.min(), end=d.close.index.max(), float32=True)
    panels = {}
    for c in ["adjopen", "adjhigh", "adjlow", "high", "vol", "turnover"]:
        p = px.pivot(index="date", columns="permno", values=c).sort_index()
        panels[c] = p.reindex(index=d.close.index, columns=cols).values
    del px
    gc.collect()
    ao, ah, al, raw_high, vol, to = (panels["adjopen"], panels["adjhigh"], panels["adjlow"],
                                     panels["high"], panels["vol"], panels["turnover"])

    names = ["price_delay", "salience", "_max_ret", "fip_id", "pv_diverge", "abnormal_to",
             "to_split_rev", "wq_alpha40", "clv_mom", "to_zscore", "quiet_mom", "intra_mom",
             "vclv", "rank_div", "jumpiness"]
    out = {nm: pd.DataFrame(np.nan, index=d.rebal, columns=cols) for nm in names}

    for j, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        cidx = np.where(d.univ.iloc[j].values)[0]
        if len(cidx) < 10:
            continue
        nc = len(cidx)

        # ---- price_delay (A2)：252d，受限(市场) vs 无受限(市场+4滞后) R² 之比 ----
        if i >= 256 and not np.isnan(mk[i - 255:i + 1]).any():
            s252 = slice(i - 251, i + 1)
            r252 = rv[s252][:, cidx].astype(float)
            mkw = mk[i - 251:i + 1]
            Xr = np.column_stack([np.ones(252), mkw])
            Xu = np.column_stack([np.ones(252), mkw,
                                  mk[i - 252:i], mk[i - 253:i - 1],
                                  mk[i - 254:i - 2], mk[i - 255:i - 3]])
            br, okr = _ols_beta(r252, Xr, 120)
            bu, oku = _ols_beta(r252, Xu, 120)
            r2r = _r2(r252, Xr, br, okr)
            r2u = _r2(r252, Xu, bu, oku)
            with np.errstate(divide="ignore", invalid="ignore"):
                delay = 1.0 - r2r / r2u
            delay[(r2u < 1e-6) | ~np.isfinite(delay)] = np.nan
            out["price_delay"].iloc[j, cidx] = np.clip(delay, 0.0, 1.0)

        # ---- 21d 窗（止于 i）----
        if i >= 20:
            s21 = slice(i - 20, i + 1)
            r21 = rv[s21][:, cidx].astype(float)
            to21 = to[s21][:, cidx].astype(float)
            cnt21 = (~np.isnan(r21)).sum(0)
            # salience (A3)：σ 加权日收益，δ-rank 衰减
            rbar = np.nanmean(r21, axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                sig = np.abs(r21 - rbar) / (np.abs(r21) + np.abs(rbar) + SAL_THETA)
            sfill = np.where(np.isnan(sig), -np.inf, sig)
            ranks = np.argsort(np.argsort(-sfill, axis=0, kind="stable"), axis=0) + 1
            valid = ~np.isnan(r21)
            w = (SAL_DELTA ** (ranks - 1)) * valid
            wsum = w.sum(0)
            with np.errstate(invalid="ignore", divide="ignore"):
                st = (w * np.where(valid, r21, 0.0)).sum(0) / wsum
            st[(cnt21 < 15) | (wsum <= 0)] = np.nan
            out["salience"].iloc[j, cidx] = st
            # _max_ret：最大5日均值（复用 batch-3 同定义 → 正交 apples-to-apples）
            out["_max_ret"].iloc[j, cidx] = _topk_mean(r21, 5, 15)
            # pv_diverge (B1)：corr(日收益, Δ换手)
            dto = np.diff(to21, axis=0)
            out["pv_diverge"].iloc[j, cidx] = ops.ts_corr(r21[1:], dto, min_obs=15)

        # ---- fip_id (A4)：formation 252 skip 21，ID=sign(PR)·(%neg−%pos) ----
        if i >= 252:
            sf = slice(i - 251, i - 20)        # 231 日收益（close[i-252]→close[i-21]）
            rf = rv[sf][:, cidx].astype(float)
            vf = ~np.isnan(rf)
            cntf = vf.sum(0)
            with np.errstate(invalid="ignore"):
                pr = np.nanprod(1.0 + rf, axis=0) - 1.0
            nz = vf & (rf != 0)
            nnz = nz.sum(0)
            nneg = (vf & (rf < 0)).sum(0)
            npos = (vf & (rf > 0)).sum(0)
            with np.errstate(invalid="ignore", divide="ignore"):
                idv = np.sign(pr) * (nneg / nnz - npos / nnz)
            idv[(cntf < 120) | (nnz < 60)] = np.nan
            out["fip_id"].iloc[j, cidx] = idv

        # ---- abnormal_to (B2)：240d，mean20/mean240 再对 log 市值残差化 ----
        if i >= 239:
            s240 = slice(i - 239, i + 1)
            to240 = to[s240][:, cidx].astype(float)
            m240 = ops.ts_mean(to240, min_obs=120)
            m20 = ops.ts_mean(to240[-20:], min_obs=15)
            with np.errstate(invalid="ignore", divide="ignore"):
                at = m20 / m240
            at[(m240 <= 0) | ~np.isfinite(at)] = np.nan
            mc = mcap[i, cidx].astype(float)
            logmc = np.where(mc > 0, np.log(np.where(mc > 0, mc, 1.0)), np.nan)
            Xd = np.column_stack([np.ones(nc), logmc])
            out["abnormal_to"].iloc[j, cidx] = ops.cs_resid(at, Xd)

        # ---- 20d 窗（止于 i）：to_split_rev / vclv / jumpiness ----
        if i >= 19:
            s20 = slice(i - 19, i + 1)
            r20 = rv[s20][:, cidx].astype(float)
            to20 = to[s20][:, cidx].astype(float)
            ah20 = ah[s20][:, cidx].astype(float)
            al20 = al[s20][:, cidx].astype(float)
            ao20 = ao[s20][:, cidx].astype(float)
            cv20 = cv[s20][:, cidx].astype(float)
            vto = ~np.isnan(to20)
            vr = ~np.isnan(r20)
            cnt_to = vto.sum(0)
            # to_split_rev (B3)：窗内换手 median split，高量日均收益 − 低量日均收益
            med = ops.ts_quantile(to20, 0.5, min_obs=15)
            hi = vto & vr & (to20 >= med[None, :])
            lo = vto & vr & (to20 < med[None, :])
            nhi, nlo = hi.sum(0), lo.sum(0)
            with np.errstate(invalid="ignore"):
                rhi = np.nanmean(np.where(hi, r20, np.nan), axis=0)
                rlo = np.nanmean(np.where(lo, r20, np.nan), axis=0)
            tsv = rhi - rlo
            tsv[(cnt_to < 15) | (nhi < 3) | (nlo < 3)] = np.nan
            out["to_split_rev"].iloc[j, cidx] = tsv
            # CLV（20d，供 vclv）
            with np.errstate(invalid="ignore", divide="ignore"):
                rng = ah20 - al20
                clv20 = (2 * cv20 - ah20 - al20) / np.where(rng > 0, rng, np.nan)
            vclv_ok = ~np.isnan(clv20)
            # vclv (D4)：高量日(TO>q0.6) CLV 均值 − 低量日(TO<q0.4) CLV 均值
            q06 = ops.ts_quantile(to20, 0.6, min_obs=15)
            q04 = ops.ts_quantile(to20, 0.4, min_obs=15)
            hv = vto & vclv_ok & (to20 > q06[None, :])
            lv = vto & vclv_ok & (to20 < q04[None, :])
            nhv, nlv = hv.sum(0), lv.sum(0)
            with np.errstate(invalid="ignore"):
                chv = np.nanmean(np.where(hv, clv20, np.nan), axis=0)
                clv = np.nanmean(np.where(lv, clv20, np.nan), axis=0)
            vclvv = chv - clv
            vclvv[(cnt_to < 15) | (nhv < 3) | (nlv < 3)] = np.nan
            out["vclv"].iloc[j, cidx] = vclvv
            # jumpiness (D6)：Var_cc − Var_GK（GK 排除隔夜跳空 → 部分=隔夜方差，须 beta 证伪）
            var_cc = np.nanvar(r20, axis=0, ddof=1)
            cnt_r = vr.sum(0)
            with np.errstate(invalid="ignore", divide="ignore"):
                hl = np.log(np.where((ah20 > 0) & (al20 > 0), ah20 / al20, np.nan))
                co = np.log(np.where((cv20 > 0) & (ao20 > 0), cv20 / ao20, np.nan))
                gk = 0.5 * hl ** 2 - GK_COEF * co ** 2
            var_gk = np.nanmean(gk, axis=0)
            cnt_gk = (~np.isnan(gk)).sum(0)
            jump = var_cc - var_gk
            jump[(cnt_r < 15) | (cnt_gk < 15) | ~np.isfinite(jump)] = np.nan
            out["jumpiness"].iloc[j, cidx] = jump

        # ---- wq_alpha40 (C1)：10d，−corr(cs_rank(high), cs_rank(vol))，全截面秩 ----
        if i >= 9:
            s10 = slice(i - 9, i + 1)
            # WQ40 ranks an observed price level across stocks. A future split
            # rewrites historical adjusted-price levels and would therefore alter
            # an old cross-sectional rank. Raw high is the point-in-time level.
            ah10 = raw_high[s10]               # 10×N 全截面（WQ 语义）
            vol10 = vol[s10]
            rh = np.empty((10, N), dtype=float)
            rvol = np.empty((10, N), dtype=float)
            for dd in range(10):
                rh[dd] = ops.cs_rank(ah10[dd])
                rvol[dd] = ops.cs_rank(vol10[dd])
            c40 = -ops.ts_corr(rh, rvol, min_obs=8)
            out["wq_alpha40"].iloc[j, cidx] = c40[cidx]

        # ---- clv_mom (C2)：14d，ts_decay_linear(ts_delta(CLV,9),5) ----
        if i >= 13:
            s14 = slice(i - 13, i + 1)
            ah14 = ah[s14][:, cidx].astype(float)
            al14 = al[s14][:, cidx].astype(float)
            cv14 = cv[s14][:, cidx].astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                rng14 = ah14 - al14
                clv14 = (2 * cv14 - ah14 - al14) / np.where(rng14 > 0, rng14, np.nan)
            delta = clv14[9:14] - clv14[0:5]   # 末5日 CLV[d]−CLV[d−9]
            out["clv_mom"].iloc[j, cidx] = ops.ts_decay_linear(delta, 5, min_obs=3)

        # ---- 60d 窗（止于 i）：to_zscore(C3) / rank_div(D5) ----
        if i >= 59:
            s60 = slice(i - 59, i + 1)
            to60 = to[s60][:, cidx].astype(float)
            cv60 = cv[s60][:, cidx].astype(float)
            out["to_zscore"].iloc[j, cidx] = ops.ts_zscore(to60, min_obs=40)
            out["rank_div"].iloc[j, cidx] = ops.ts_rank(to60, 40) - ops.ts_rank(cv60, 40)

        # ---- quiet_mom (D1) / intra_mom (D2)：formation 126 skip 21 ----
        if i >= 126:
            sff = slice(i - 125, i - 20)       # 105 日（close[i-126]→close[i-21]）
            rff = rv[sff][:, cidx].astype(float)
            toff = to[sff][:, cidx].astype(float)
            aof = ao[sff][:, cidx].astype(float)
            cvf = cv[sff][:, cidx].astype(float)
            # quiet_mom：窗内 TO q0.4 阈值（past-only 自包含），安静日收益求和
            thr = ops.ts_quantile(toff, 0.4, min_obs=60)
            vto_f = ~np.isnan(toff)
            vr_f = ~np.isnan(rff)
            quiet = vto_f & vr_f & (toff < thr[None, :])
            nquiet = quiet.sum(0)
            cnt_to_f = vto_f.sum(0)
            qm = np.where(quiet, rff, 0.0).sum(0)
            qm[(cnt_to_f < 60) | (nquiet < 20) | (thr <= 0)] = np.nan
            out["quiet_mom"].iloc[j, cidx] = qm
            # intra_mom：仅日内 Σ(close_d/open_d − 1)，排除隔夜
            with np.errstate(invalid="ignore", divide="ignore"):
                intra = cvf / np.where(aof > 0, aof, np.nan) - 1.0
            vi = ~np.isnan(intra)
            cnt_i = vi.sum(0)
            im = np.where(vi, intra, 0.0).sum(0)
            im[cnt_i < 60] = np.nan
            out["intra_mom"].iloc[j, cidx] = im

    del panels, ao, ah, al, vol, to, rv, cv, mk, mcap
    gc.collect()
    return out


def salience_orthogonalize(d: FactorData, sal: pd.DataFrame,
                           max_ret: pd.DataFrame) -> pd.DataFrame:
    """A3 显著性正交化 vs MAX：逐月 universe 内 jointly-finite，z-score 两者后取残差。
    去除与 MAX（已测低波族）的重叠 → 隔离显著性独有成分。关决策以本正交版为准。
    """
    out = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    sv_all, mv_all = sal.values, max_ret.values
    for j in range(len(d.rebal)):
        u = d.univ.iloc[j].values
        sv, mv = sv_all[j], mv_all[j]
        ok = u & np.isfinite(sv) & np.isfinite(mv)
        if ok.sum() < 30:
            continue
        idx = np.where(ok)[0]
        zs = ops.cs_zscore(sv[idx])
        zm = ops.cs_zscore(mv[idx])
        X = np.column_stack([np.ones(len(idx)), zm])
        out.iloc[j, idx] = ops.cs_resid(zs, X)
    return out


def industry_chars_alpha4(d: FactorData, ind: pd.DataFrame,
                          to_zscore: pd.DataFrame) -> pd.DataFrame:
    """D3 行业换手冲击 ind_turn_shock = z(TO) − 行业均值 z(TO)，z=ts_zscore(TO,60)（复用 C3）。
    as-of 行业、universe 内去均值（照妖镜口径，无行业股 → NaN）。
    """
    out = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    zv_all = to_zscore.values
    gv_all = ind.reindex(index=d.rebal, columns=d.close.columns).values
    for j in range(len(d.rebal)):
        u = d.univ.iloc[j].values
        zv, gv = zv_all[j], gv_all[j]
        ok = u & np.isfinite(zv)
        if ok.sum() < 30:
            continue
        idx = np.where(ok)[0]
        out.iloc[j, idx] = ops.group_demean(zv[idx], gv[idx])
    return out


def all_chars_alpha4(d: FactorData, ind: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """batch-4 全部 17 帧（16 截面因子 + raw salience 透明）。B4 因子级缩放器不在此。

    返回 {nm: (rebal×permno)}，nm ∈ ALL_ALPHA4_CHARS + ["salience"]。
    ind 可传入（与评估器共享，避免重复加载 as-of 行业映射）。
    """
    fund = fundamental_chars_alpha4(d)
    daily = crsp_daily_chars_alpha4(d)
    max_ret = daily.pop("_max_ret")
    sal_orth = salience_orthogonalize(d, daily["salience"], max_ret)
    if ind is None:
        ind = load_industry_map(d.close.columns, d.rebal)
    ind_shock = industry_chars_alpha4(d, ind, daily["to_zscore"])
    del max_ret
    gc.collect()
    chars = {**fund, **daily, "salience_orth": sal_orth, "ind_turn_shock": ind_shock}
    return {nm: chars[nm] for nm in ALL_ALPHA4_CHARS + ["salience"]}
