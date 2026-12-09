"""成本引擎：按 build_holdings 存下的逐月 dw（占部分资金比例）计费，任意资金规模可向量化计算。

主模型（本文采用，"价差 + 平方根冲击"）：单名单边成本
    c_i = hs_i + Y · σ_i · sqrt(Q_i / ADV_i)
  hs_i  半价差，按市值排名档 × 年代的假设表（见 HALF_SPREAD_BP），且不低于半个最小报价单位 0.005/价格；
        原想用 Abdi-Ranaldo 高低收盘价估计，但对大盘股给出 20–100bp 的明显错误值（波动污染），弃用。
  σ_i   过去 63 日日收益标准差；ADV_i 过去 21 日成交额中位数（与同学一致），Nasdaq 按 Gao-Ritter 修正重复计数。
  Y     平方根冲击系数，主口径 0.5，保守口径 1.0（文献量级：Tóth et al. 2011、Almgren et al. 2005、
        Kissell 2013，凭记忆，未核对原文）。
  Q_i   = 该部分资金 × |dw_i|，一天内完成（动量组合在收盘、小盘隔夜反转在开盘）。
  成本对 AUM 的形式：cost_t(A) = Σ|dw|·hs + Y·sqrt(A)·Σ|dw|^1.5·σ/sqrt(ADV)，逐月两项即可。

同学口径（FIM 两档）：c_i = MI_档 · sqrt(min(Q/ADV, 1)/1%)，MI 大盘 10.25bp / 小盘(排名>1000) 21bp，
  开盘执行另加 2bp。这里提供"同学原式（100% 参与率截断）"和"去掉截断"两种，作用在本文的 dw 上。

对冲期货：单边 FUT_BP（1bp）× |ΔH|，另每季度展期一次：2 × FUT_BP × |H|（平旧开新）。
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from common_cap import load_c

FIM_MI_BP = {"large": 10.25, "small": 21.0}
OPEN_PREMIUM_BP = 2.0
FUT_BP = 1.0
# 半价差（单边，bp），2008 年以后的基准值；按市值排名档
HALF_SPREAD_BP = [(500, 2.0), (1000, 4.0), (2000, 8.0), (3000, 15.0), (np.inf, 20.0)]


def era_mult(year: int) -> float:
    """十进制报价（2001）前后与 2008 年之后价差逐步收窄的粗略倍数（假设）。"""
    if year <= 2002:
        return 2.0
    if year <= 2007:
        return 1.25
    return 1.0


def half_spread(rank, prc, year):
    base = np.full(rank.shape, HALF_SPREAD_BP[-1][1])
    r = np.where(np.isfinite(rank), rank, 3500)
    for hi, v in reversed(HALF_SPREAD_BP[:-1]):
        base = np.where(r <= hi, v, base)
    hs = base * era_mult(year) * 1e-4
    tick = np.where(np.isfinite(prc) & (prc > 0), 0.005 / prc, 0.0)
    return np.maximum(hs, tick)


_A = None


def attrs():
    global _A
    if _A is None:
        _A = load_c("attrs")
    return _A


def month_arrays(comp_name: str):
    """逐月：|dw|、ADV、σ、半价差、排名、价格。缺失 ADV 用当月截面中位数（同学口径），缺失 σ 用当月中位数。"""
    A = attrs()
    C = load_c(f"comp_{comp_name}")
    rows = []
    for t, ix, dw in C["trades"]:
        k = A["index"].get_loc(t)
        adv = A["adv"][k, ix].astype(float)
        advrow = A["adv"][k]
        med = float(np.nanmedian(advrow[np.isfinite(advrow) & (advrow > 0)]))
        adv = np.where(np.isfinite(adv) & (adv > 0), adv, med)
        adv_raw = A["adv_raw"][k, ix].astype(float)
        mr = float(np.nanmedian(A["adv_raw"][k][np.isfinite(A["adv_raw"][k]) & (A["adv_raw"][k] > 0)]))
        adv_raw = np.where(np.isfinite(adv_raw) & (adv_raw > 0), adv_raw, mr)
        sg = A["sig63"][k, ix].astype(float)
        sg = np.where(np.isfinite(sg), sg, float(np.nanmedian(A["sig63"][k][np.isfinite(A["sig63"][k])])))
        rank = A["rank_u"][k, ix].astype(float)
        prc = A["prc"][k, ix].astype(float)
        rows.append(dict(t=t, adw=np.abs(dw), adv=adv, adv_raw=adv_raw, sig=sg, rank=rank, prc=prc,
                         hs=half_spread(rank, prc, t.year)))
    return C, rows


def sqrt_model_terms(rows, open_adv_frac=1.0, hs_mult=1.0):
    """主模型逐月两项：S0 = Σ|dw|·hs，S1 = Σ|dw|^1.5·σ/sqrt(ADV_eff)。"""
    S0, S1, T = {}, {}, {}
    for r in rows:
        S0[r["t"]] = float(r["adw"] @ r["hs"]) * hs_mult
        S1[r["t"]] = float((r["adw"] ** 1.5 * r["sig"] / np.sqrt(r["adv"] * open_adv_frac)).sum())
        T[r["t"]] = float(r["adw"].sum())
    return pd.Series(S0), pd.Series(S1), pd.Series(T)


def sqrt_cost(S0, S1, A_comp, Y=0.5):
    return S0 + Y * np.sqrt(A_comp) * S1


def fim_cost(rows, A_comp, cap=True, open_premium=False, use_raw_adv=True):
    out = {}
    for r in rows:
        adv = r["adv_raw"] if use_raw_adv else r["adv"]
        mi = np.where(r["rank"] > 1000, FIM_MI_BP["small"], FIM_MI_BP["large"])
        part = A_comp * r["adw"] / adv
        if cap:
            part = np.minimum(part, 1.0)
        c = float((r["adw"] * mi * np.sqrt(part / 0.01)).sum()) * 1e-4
        if open_premium:
            c += float(r["adw"].sum()) * OPEN_PREMIUM_BP * 1e-4
        out[r["t"]] = c
    return pd.Series(out)


def hedge_cost(C, fin_spread=0.0):
    """期货：调整 1bp×|ΔH| + 季度展期 2bp×|H| + 可选隐含融资利差（年化，按 |H| 计）。"""
    H = C["H"]
    if H["H"].abs().sum() == 0:
        return pd.Series(0.0, index=H.index)
    roll = pd.Series([(t.month % 3 == 2) for t in H.index], index=H.index).astype(float)  # 持有期内含 3/6/9/12 月展期
    return FUT_BP * 1e-4 * (H["dH"].abs() + 2 * roll * H["H"].abs()) + fin_spread / 12 * H["H"].abs()


def participation(rows, A_comp, use_adv="adv", frac=1.0):
    """按成交额计的参与率分布：参与率 >10% / >25% / >100% 的成交额占比，以及逐名参与率的 p50/p90。"""
    tot = 0.0; acc = {0.1: 0.0, 0.25: 0.0, 1.0: 0.0}; p50 = []; p90 = []
    for r in rows:
        p = A_comp * r["adw"] / (r[use_adv] * frac)
        w = r["adw"]
        tot += w.sum()
        for th in acc:
            acc[th] += w[p > th].sum()
        p50.append(np.median(p)); p90.append(np.quantile(p, 0.9))
    out = {f"成交额中参与率>{int(th * 100)}%占比": acc[th] / tot for th in acc}
    out["逐名参与率p50(月中位)"] = float(np.median(p50)); out["逐名参与率p90(月中位)"] = float(np.median(p90))
    return out


def adv_cap_aum(rows, share, x, q, frac=1.0):
    """'每只股票的交易额不超过其 ADV 的 x%'：每月求使"按成交额加权的参与率第 q 分位数"恰为 x 的总资金
    （即至少 q 比例的成交额满足参与率 ≤ x），取各月中位数。按成交额加权，避免大量很小的漂移再平衡单把分位数拉低。"""
    vals = []
    for r in rows:
        p_unit = share * r["adw"] / (r["adv"] * frac)        # 总资金 $1 时的参与率
        o = np.argsort(p_unit); cw = np.cumsum(r["adw"][o]) / r["adw"].sum()
        qq = p_unit[o][min(np.searchsorted(cw, q), len(o) - 1)]
        if qq > 0:
            vals.append(x / qq)
    return float(np.median(vals))
