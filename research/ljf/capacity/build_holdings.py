"""第 0 步：逐月持仓引擎 + 逐名交易属性，缓存到 cap_cache/。

对每个组成部分、每个月给出带符号的目标权重（占该部分资金的比例，动量组合已乘杠杆 lev_t）、
上月持仓按当月收益漂移后的权重，以及二者之差 dw（= 实际要交易的量，含换股、漂移再平衡、
杠杆变化）。对冲期货头寸 H_t = −beta_t·lev_t 单独记录。

组成部分（同一信号，只改选股/加权方式）：
  core_ew      动量组合原版：top3000 池内十分位等权，月内买入持有（= rerun_new_baseline）
  core_vw      市值加权（mvel1），十分位断点取池内 NYSE 股票（exchcd==1）
  core_top1000 仅市值前 1000，池内十分位等权
  sc_ew        小盘隔夜反转原版：市值排名 1000–3000，十分位等权，开盘到开盘
  sc_vw        同上，市值加权 + NYSE 断点
  wq40_ew      wq_alpha40（16% 占比，原版，用于整体策略的成本口径）

动量组合类：36 月滚动 beta 对冲 + 目标波动率 lev=min(12%/σ̂,1.5)，σ̂ 用逐日再平衡的日度多空收益
（与同学 dailyB 同口径；市值加权版用同一权重的逐日再平衡日收益）。

检查 1：等权版与 new_baseline_components.csv 的 core_gross_unhedged / core_lev / core_beta / core_net /
        smallcap_on_rev_net / wq40_net 逐月一致。
检查 2（在 capacity.py）：同学 cost_series 在 K=$1M 的逐月成本与本文件存下的名单逐月复现。
"""
from __future__ import annotations
import gc
import resource
import time
import numpy as np
import pandas as pd

from common_cap import COMPONENTS, C10, load_panel, load_d, save_c, OUTC, CAPC
from data_loader import load_crsp
from momentum_targetvol import realized_vol
from portfolio_multifactor import hedge_series
from factor_eval import _leg_to
from overnight_smallcap_leg import rank_band
import alpha_ops as ops

NQ = 10
T0 = time.time()


def log(msg):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:7.0f}s, 峰值RSS {rss:5.1f}GB] {msg}", flush=True)


def gao_ritter_divisor(t: pd.Timestamp) -> float:
    """Nasdaq 成交量重复计数的修正除数（Gao-Ritter 2010 / Anderson-Dyl 2005，凭记忆，未核对原文）。"""
    if t < pd.Timestamp("2001-02-01"):
        return 2.0
    if t < pd.Timestamp("2002-01-01"):
        return 1.8
    if t < pd.Timestamp("2004-01-01"):
        return 1.6
    return 1.0


# ------------------------------------------------------------------ 选股
def pick(s, idx, nyse_mask=None):
    """十分位：nyse_mask=None 时池内 rank(first)+qcut（同学口径）；否则用 NYSE 股票的 10/90 分位断点。"""
    if nyse_mask is None:
        q = pd.qcut(pd.Series(s[idx]).rank(method="first"), NQ, labels=False).values
        return idx[q == NQ - 1], idx[q == 0]
    ny = idx[nyse_mask[idx]]
    if len(ny) < 50:
        return None, None
    lo, hi = np.percentile(s[ny], [10, 90])
    return idx[s[idx] >= hi], idx[s[idx] <= lo]


def build_component(d, sig, mode, weight, nyse=None, mask=None, stock_monthly=None, fallback=None):
    """mode='close'：收盘建仓、买入持有日收益复利（core/wq40 用 fwd40 时见下）；
    mode='open'：月收益取 stock_monthly（开盘到开盘），缺失回退 fallback，再缺失记 0（同学 pit_selection 口径）。
    mode='fwd'：月收益取 stock_monthly（fwd40，收盘到收盘），缺失记 0（wq40 原版口径）。
    返回逐月记录列表与月度多空毛收益、逐日多空收益（仅 close 模式）。"""
    rv = d.ret.values
    cv = d.close.values
    mc_all = d.mcap.values
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    recs, daily_idx, daily_val = [], [], []
    for k in range(len(d.rebal) - 1):
        s = sig.iloc[k].values.astype(float)
        mc = mc_all[rpos[k]]
        if mode == "close":
            m = mask.iloc[k].values & np.isfinite(s)
        else:
            m = np.isfinite(s) & np.isfinite(mc) & (mc > 0)
            if mask is not None:
                m &= mask.iloc[k].values
        idx = np.where(m)[0]
        if len(idx) < NQ * 5:
            continue
        L, S = pick(s, idx, None if nyse is None else nyse[k])
        if L is None or len(L) == 0 or len(S) == 0:
            continue
        if weight == "ew":
            wL = np.full(len(L), 1.0 / len(L)); wS = np.full(len(S), 1.0 / len(S))
        else:
            wL = mc[L] / mc[L].sum(); wS = mc[S] / mc[S].sum()
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        if mode == "close":
            w = rv[a:b]
            RL = np.nanprod(1.0 + w[:, L], axis=0) - 1.0
            RS = np.nanprod(1.0 + w[:, S], axis=0) - 1.0
            aliveL = np.isfinite(cv[rpos[k + 1], L]); aliveS = np.isfinite(cv[rpos[k + 1], S])
            with np.errstate(invalid="ignore"):
                def dleg(ix, wt):
                    x = w[:, ix]; f = np.isfinite(x)
                    return np.where(f, x, 0.0) @ wt / (f.astype(float) @ wt)
                dl = dleg(L, wL) - dleg(S, wS)
            daily_idx.extend(d.ret.index[a:b]); daily_val.extend(dl)
        else:
            mr = stock_monthly.iloc[k].values.astype(float)
            ok = np.isfinite(mr)
            if fallback is not None:
                fb = fallback.iloc[k].values.astype(float)
                mr = np.where(ok, mr, np.where(np.isfinite(fb), fb, 0.0))
            else:
                mr = np.where(ok, mr, 0.0)
            RL, RS = mr[L], mr[S]
            if mode == "open":
                aliveL, aliveS = ok[L], ok[S]          # 出场开盘价存在 = 可在开盘再平衡
            else:
                aliveL = np.isfinite(cv[rpos[k + 1], L]); aliveS = np.isfinite(cv[rpos[k + 1], S])
        recs.append(dict(k=k, t=d.rebal[k], L=L.astype(np.int32), S=S.astype(np.int32), wL=wL, wS=wS,
                         RL=RL, RS=RS, aliveL=aliveL, aliveS=aliveS,
                         ls=float(wL @ RL - wS @ RS)))
    ls = pd.Series([r["ls"] for r in recs], index=pd.DatetimeIndex([r["t"] for r in recs]))
    daily = pd.Series(daily_val, index=pd.DatetimeIndex(daily_idx)).dropna() if daily_idx else None
    return recs, ls, daily


def overlay(d, ls, daily, hedge=True):
    if not hedge:
        one = pd.Series(1.0, index=ls.index)
        return one, pd.Series(0.0, index=ls.index), pd.Series(0.0, index=ls.index), ls.copy()
    mk, beta = hedge_series(ls, d, 36)
    sigma = realized_vol(daily, ls.index, 126)
    lev = (0.12 / sigma).clip(upper=1.5).where(sigma.notna(), 1.0)
    comp = (ls - beta * mk) * lev
    return lev, beta, mk, comp


def trades(recs, lev, beta, mk, comp):
    """逐月 dw（占部分资金比例）：目标 − 上月漂移后持仓；只在 comp 有值（策略运行）的月份。"""
    out, shorts, hedge = [], [], []
    prev = {}; prevH = 0.0; prev_k = None
    for r in recs:
        t = r["t"]
        if not np.isfinite(comp.get(t, np.nan)):
            continue
        if prev_k is not None and r["k"] != prev_k + 1:
            prev = {}; prevH = 0.0                     # 缺月：视为清仓后重建
        lv = float(lev[t]); bt = float(beta[t]); cg = float(comp[t])
        tgt = {}
        for ix, wt in ((r["L"], r["wL"] * lv), (r["S"], -r["wS"] * lv)):
            for i, w in zip(ix.tolist(), wt.tolist()):
                tgt[i] = tgt.get(i, 0.0) + w
        keys = np.fromiter(set(tgt) | set(prev), dtype=np.int64)
        dw = np.array([tgt.get(i, 0.0) - prev.get(i, 0.0) for i in keys.tolist()])
        nz = np.abs(dw) > 1e-12
        out.append((t, keys[nz].astype(np.int32), dw[nz].astype(np.float64)))
        shorts.append((t, r["S"], r["wS"] * lv))
        H = -bt * lv
        hedge.append((t, H, H - prevH))
        cap = 1.0 + cg
        prev = {}
        for ix, wt, R, al in ((r["L"], r["wL"] * lv, r["RL"], r["aliveL"]),
                              (r["S"], -r["wS"] * lv, r["RS"], r["aliveS"])):
            v = wt * (1.0 + R) / cap
            for i, x, a in zip(ix.tolist(), v.tolist(), al.tolist()):
                if a:
                    prev[i] = prev.get(i, 0.0) + x
        prevH = H * (1.0 + float(mk[t])) / cap if np.isfinite(mk.get(t, np.nan)) else H
        prev_k = r["k"]
    H = pd.DataFrame([(t, h, dh) for t, h, dh in hedge], columns=["t", "H", "dH"]).set_index("t")
    return out, shorts, H


def classmate_to(recs, first_zero):
    """同学口径换手：名单集合的 _leg_to 之和（core 首月记 0；ls_names2 首月 prev=空集）。"""
    out = {}; pL = pS = None
    for r in recs:
        nl, ns = set(r["L"].tolist()), set(r["S"].tolist())
        if pL is None:
            out[r["t"]] = 0.0 if first_zero else _leg_to(nl, set()) + _leg_to(ns, set())
        else:
            out[r["t"]] = _leg_to(nl, pL) + _leg_to(ns, pS)
        pL, pS = nl, ns
    return pd.Series(out)


def wq40_signal(d, ah, vol):
    """characteristics_alpha4 的 wq_alpha40：−corr(cs_rank(adjhigh), cs_rank(vol))，10 日，全截面秩。"""
    out = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    N = ah.shape[1]
    for j, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        cidx = np.where(d.univ.iloc[j].values)[0]
        if len(cidx) < 10 or i < 9:
            continue
        rh = np.empty((10, N)); rvol = np.empty((10, N))
        for dd, row in enumerate(range(i - 9, i + 1)):
            rh[dd] = ops.cs_rank(ah[row]); rvol[dd] = ops.cs_rank(vol[row])
        c40 = -ops.ts_corr(rh, rvol, min_obs=8)
        out.iloc[j, cidx] = c40[cidx]
    return out.where(d.univ)


def attributes(d, ah, al, exch_r):
    """调仓日 t 的逐名属性（只用 ≤t 的数据）。"""
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    T, N = len(d.rebal), d.close.shape[1]
    dv = d.dollarvol.values; rv = d.ret.values; cv = d.close.values
    # Abdi-Ranaldo (2017) 收盘-最高-最低价差估计（两日修正版）：s² = max(4(c_t−η_t)(c_t−η_{t+1}), 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lc = np.log(cv.astype(np.float64)).astype(np.float32)
        eta = (0.5 * (np.log(ah.astype(np.float64)) + np.log(al.astype(np.float64)))).astype(np.float32)
        s2 = np.full_like(lc, np.nan)
        s2[:-1] = np.maximum(4.0 * (lc[:-1] - eta[:-1]) * (lc[:-1] - eta[1:]), 0.0)
    del lc, eta; gc.collect()
    A = {k: np.full((T, N), np.nan, dtype=np.float32) for k in
         ["adv_raw", "adv", "sig63", "hs", "rank_u", "nyse_pct", "mcap"]}
    prc = load_panel("prc").values
    A["prc"] = np.abs(prc[rpos]).astype(np.float32)
    del prc
    A["exch"] = exch_r.astype(np.float32)
    for j, i in enumerate(rpos):
        with np.errstate(invalid="ignore"):
            blk = dv[max(i - 20, 0):i + 1]
            cnt = np.isfinite(blk).sum(0)
            med = np.nanmedian(np.where(blk > 0, blk, np.nan), axis=0)
            med[cnt < 10] = np.nan
            A["adv_raw"][j] = med
            div = np.where(exch_r[j] == 3, gao_ritter_divisor(d.rebal[j]), 1.0)
            A["adv"][j] = med / div
            rb = rv[max(i - 62, 0):i + 1]
            sd = np.nanstd(rb, axis=0, ddof=1)
            sd[np.isfinite(rb).sum(0) < 40] = np.nan
            A["sig63"][j] = sd
            sb = s2[max(i - 63, 0):i]                  # 配对 (t, t+1) 都 ≤ i
            ms = np.nanmean(sb, axis=0)
            ms[np.isfinite(sb).sum(0) < 20] = np.nan
            A["hs"][j] = 0.5 * np.sqrt(ms)
        u = d.univ.iloc[j].values
        m = d.mcap.values[i].astype(float)
        A["mcap"][j] = m
        rk = pd.Series(np.where(u, m, np.nan)).rank(ascending=False, method="first").values
        A["rank_u"][j] = rk
        ny = np.sort(m[u & (exch_r[j] == 1) & np.isfinite(m)])
        if len(ny):
            A["nyse_pct"][j] = np.where(u, np.searchsorted(ny, m) / len(ny), np.nan)
    A["index"] = d.rebal; A["columns"] = d.close.columns
    return A


def main():
    d = load_d()
    log(f"缓存面板载入：{d.close.shape}")
    px = load_crsp(columns=["permno", "date", "adjhigh", "adjlow", "vol", "exchcd"], float32=True)
    ah = px.pivot(index="date", columns="permno", values="adjhigh").reindex(index=d.close.index, columns=d.close.columns).values
    al = px.pivot(index="date", columns="permno", values="adjlow").reindex(index=d.close.index, columns=d.close.columns).values
    vol = px.pivot(index="date", columns="permno", values="vol").reindex(index=d.close.index, columns=d.close.columns).values
    pr = px[px["date"].isin(d.rebal)]
    exch_r = pr.pivot(index="date", columns="permno", values="exchcd").reindex(index=d.rebal, columns=d.close.columns).astype("float64").to_numpy(dtype=float, na_value=np.nan)
    del px, pr; gc.collect()
    log("最高/最低/成交量/交易所面板就绪")

    w40 = wq40_signal(d, ah, vol)
    del vol; gc.collect()
    log("wq40 信号就绪")
    A = attributes(d, ah, al, exch_r)
    del ah, al; gc.collect()
    save_c("attrs", A)
    log("逐名属性就绪")

    compB2 = load_panel("compB2"); sigS = load_panel("sigS"); band = load_panel("band")
    fwd_open = load_panel("fwd_open"); fwd40 = load_panel("fwd40")
    nyse = (exch_r == 1)
    top1000 = rank_band(d, d.rebal, 0, 1000, top=3000)

    specs = {
        "core_ew": dict(sig=compB2, mode="close", weight="ew", mask=d.univ, hedge=True),
        "core_vw": dict(sig=compB2, mode="close", weight="vw", mask=d.univ, nyse=nyse, hedge=True),
        "core_top1000": dict(sig=compB2.where(top1000), mode="close", weight="ew", mask=d.univ & top1000, hedge=True),
        "sc_ew": dict(sig=sigS, mode="open", weight="ew", stock_monthly=fwd_open, fallback=fwd40, hedge=False),
        "sc_vw": dict(sig=sigS, mode="open", weight="vw", nyse=nyse, stock_monthly=fwd_open, fallback=fwd40, hedge=False),
        "wq40_ew": dict(sig=w40, mode="fwd", weight="ew", stock_monthly=fwd40, fallback=None, hedge=False),
    }
    monthly = {}
    for nm, sp in specs.items():
        recs, ls, daily = build_component(d, sp["sig"], sp["mode"], sp["weight"], nyse=sp.get("nyse"),
                                          mask=sp.get("mask"), stock_monthly=sp.get("stock_monthly"),
                                          fallback=sp.get("fallback"))
        lev, beta, mk, comp = overlay(d, ls, daily, sp["hedge"])
        tr, sh, H = trades(recs, lev, beta, mk, comp)
        cto = classmate_to(recs, first_zero=(sp["mode"] == "close"))
        nL = pd.Series([len(r["L"]) for r in recs], index=ls.index)
        nS = pd.Series([len(r["S"]) for r in recs], index=ls.index)
        save_c(f"comp_{nm}", dict(trades=tr, shorts=sh, longs=[(r["t"], r["L"], r["wL"]) for r in recs],
                                  shorts_full=[(r["t"], r["S"], r["wS"]) for r in recs],
                                  H=H, ls=ls, lev=lev, beta=beta, mk=mk, comp=comp, cto=cto, nL=nL, nS=nS))
        for col, s in [("ls", ls), ("lev", lev), ("beta", beta), ("comp_gross", comp), ("cto", cto), ("nL", nL), ("nS", nS)]:
            monthly[f"{nm}__{col}"] = s
        sdw = pd.Series({t: float(np.abs(dw).sum()) for t, _, dw in tr})
        monthly[f"{nm}__sum_abs_dw"] = sdw
        monthly[f"{nm}__abs_dH"] = H["dH"].abs()
        monthly[f"{nm}__H"] = H["H"]
        log(f"{nm}: {len(recs)} 月，平均名数 L {nL.mean():.0f} / S {nS.mean():.0f}，"
            f"运行月 {len(tr)}，Σ|dw| 均值 {sdw.iloc[1:].mean():.3f}，同学口径换手均值 {cto.mean():.3f}")
        del recs; gc.collect()
    M = pd.DataFrame(monthly)
    M.to_csv(OUTC / "holdings_monthly.csv")

    # ---------------- 检查 1
    ref = pd.read_csv(COMPONENTS, index_col=0, parse_dates=True)
    core_net_cm = M["core_ew__comp_gross"] - 2 * C10 * M["core_ew__cto"] * M["core_ew__lev"]
    sc_net_cm = M["sc_ew__ls"] - 2 * C10 * M["sc_ew__cto"]
    wq_net_cm = M["wq40_ew__ls"] - 2 * C10 * M["wq40_ew__cto"]
    rows = []
    for mine, theirs in [(M["core_ew__ls"], "core_gross_unhedged"), (M["core_ew__lev"], "core_lev"),
                         (M["core_ew__beta"], "core_beta"), (M["core_ew__cto"], "core_turnover"),
                         (core_net_cm, "core_net"), (sc_net_cm, "smallcap_on_rev_net"), (wq_net_cm, "wq40_net")]:
        b = ref[theirs]; a = mine.reindex(b.index); ok = a.notna() & b.notna()
        rows.append(dict(参照列=theirs, 参照月数=int(b.notna().sum()), 共同月数=int(ok.sum()),
                         最大绝对误差=float((a - b)[ok].abs().max())))
    chk = pd.DataFrame(rows)
    chk.to_csv(OUTC / "check1_rebuild.csv", index=False)
    print(chk.to_string(index=False), flush=True)
    (CAPC / "BUILD_OK").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("完成")


if __name__ == "__main__":
    main()
