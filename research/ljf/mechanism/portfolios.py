"""与同学代码同一规则的选股，以及多空两端分开、日夜拆分所需的自写函数。

- core：buyhold_core_monthly 的选股（univ ∩ 有限信号，≥50 名，rank(first)+qcut 十分位），
  持有 (t, t+1] 的日收益 tot_ret，逐名复利（NaN 日按 0），名间等权。
- 小盘：ls_names2(stock_monthly=fwd_open, pit_selection=True, fallback=fwd40) 的选股与收益。
"""
from __future__ import annotations
import numpy as np
import pandas as pd

NQ = 10


def core_selection(d, sig):
    """逐月返回 (k, L 列号, S 列号, 池子列号)。与 buyhold_core_monthly 完全同口径。"""
    out = []
    for k in range(len(d.rebal) - 1):
        s = sig.iloc[k].values
        mask_k = d.univ.iloc[k].values & np.isfinite(s)
        idx = np.where(mask_k)[0]
        if len(idx) < NQ * 5:
            continue
        sv = pd.Series(s[idx], index=idx)
        q = pd.qcut(sv.rank(method="first"), NQ, labels=False).values
        out.append((k, idx[q == NQ - 1], idx[q == 0], idx))
    return out


def core_legs(d, sig):
    """做多端、做空端、池子等权（都为买入持有、毛收益），index = 建仓月 t。"""
    rv = d.ret.values
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    rows = {}
    for k, li, si, pool in core_selection(d, sig):
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        win = rv[a:b]
        def bh(ix):
            return float(np.nanmean(np.nanprod(1.0 + win[:, ix], axis=0) - 1.0))
        rows[d.rebal[k]] = (bh(li), bh(si), bh(pool))
    return pd.DataFrame(rows, index=["long", "short", "pool_ew"]).T


def smallcap_selection(d, sig, fwd_open, fwd40):
    """ls_names2(..., stock_monthly=fwd_open, pit_selection=True, fallback_monthly=fwd40) 的同口径选股。"""
    out = []
    for k in range(len(d.rebal) - 1):
        s = sig.iloc[k]
        mc = d.mcap.loc[d.rebal[k]].values
        mask_k = s.notna().values & pd.notna(mc) & (mc > 0)
        idx = np.where(mask_k)[0]
        if len(idx) < NQ * 5:
            continue
        sv = pd.Series(s.values[idx], index=idx)
        q = pd.qcut(sv.rank(method="first"), NQ, labels=False).values
        mr = fwd_open.iloc[k].values
        fb = fwd40.iloc[k].values
        mr = np.where(np.isfinite(mr), mr, np.where(np.isfinite(fb), fb, 0.0))
        out.append((k, idx[q == NQ - 1], idx[q == 0], idx, mr))
    return out


def smallcap_legs(d, sig, fwd_open, fwd40):
    rows = {}
    for k, li, si, pool, mr in smallcap_selection(d, sig, fwd_open, fwd40):
        rows[d.rebal[k]] = (float(np.nanmean(mr[li])), float(np.nanmean(mr[si])), float(np.nanmean(mr[pool])))
    return pd.DataFrame(rows, index=["long", "short", "pool_ew"]).T


# ---------------------------------------------------------------- 日夜拆分
def _split_close_hold(rv, on, intr, a, b, ix):
    """core 口径（收盘建仓、收盘平仓、tot_ret 逐名复利）的逐名精确加法拆分。

    名 i 的月收益 = Π(1+tr0) − 1 = Σ_d V_{d−1}·tr0_d（V 为累计净值，恒等式）。
    当天开盘价有效时：tr0 = on + (1+on)·id + 残差（残差≈当天股息/退市收益，adj 价格不含股息）；
    开盘价缺失（或 ≤0）时整天收益记入"无法拆分"。返回各桶在名间的等权均值。
    """
    tr = rv[a:b][:, ix].astype(float)
    o = on[a:b][:, ix].astype(float)
    it = intr[a:b][:, ix].astype(float)
    tr0 = np.where(np.isfinite(tr), tr, 0.0)
    valid = np.isfinite(o) & np.isfinite(it) & np.isfinite(tr)
    V = np.ones(len(ix))
    acc = {"overnight": 0.0, "intraday": 0.0, "resid_div": 0.0, "unsplit": 0.0}
    acc = {k_: np.zeros(len(ix)) for k_ in acc}
    nvalid = nall = 0
    for r in range(tr.shape[0]):
        ov = np.where(valid[r], o[r], 0.0)
        iv = np.where(valid[r], (1 + o[r]) * it[r], 0.0)
        acc["overnight"] += V * ov
        acc["intraday"] += V * iv
        acc["resid_div"] += V * np.where(valid[r], tr0[r] - ov - iv, 0.0)
        acc["unsplit"] += V * np.where(valid[r], 0.0, tr0[r])
        nvalid += int((valid[r] & np.isfinite(tr[r])).sum()); nall += int(np.isfinite(tr[r]).sum())
        V = V * (1 + tr0[r])
    res = {k_: float(np.mean(v)) for k_, v in acc.items()}
    res["total"] = float(np.mean(V - 1))
    res["share_valid_days"] = nvalid / max(nall, 1)
    return res


def _split_open_hold(clv, opv, a, b, ix, mr, ops=None):
    """小盘口径（t 后首日开盘建仓 → t+1 后首日开盘平仓，adj 价格、不含股息）的逐名精确拆分。

    路径：第 a 日日内(open_a→close_a)，a+1..b−1 日隔夜+日内，第 b 日隔夜(close_{b−1}→open_b)。
    开盘/收盘任一缺失的片段不计入隔夜/日内，名的总收益与已拆部分之差记入"无法拆分"；
    出场开盘价缺失而按规则回退为 tot_ret 或 0 的名，整月收益记入"无法拆分"。
    """
    if ops is None:
        ops = opv                                # 用于拆分的开盘价（稳健性检验可剔除可疑开盘价）
    n = len(ix)
    V = np.ones(n)
    ovn = np.zeros(n); itd = np.zeros(n)
    op_a = opv[a, ix].astype(float)
    op_a = np.where(op_a > 0, op_a, np.nan)
    os_a = ops[a, ix].astype(float); os_a = np.where(os_a > 0, os_a, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        # 第 a 日日内
        seg = clv[a, ix] / os_a - 1.0
        g = np.where(np.isfinite(seg), seg, 0.0); itd += V * g; V = V * (1 + g)
        for r in range(a + 1, b + 1):
            o_r = ops[r, ix].astype(float); o_r = np.where(o_r > 0, o_r, np.nan)
            seg = o_r / clv[r - 1, ix] - 1.0
            g = np.where(np.isfinite(seg), seg, 0.0); ovn += V * g; V = V * (1 + g)
            if r < b:
                seg = clv[r, ix] / o_r - 1.0
                g = np.where(np.isfinite(seg), seg, 0.0); itd += V * g; V = V * (1 + g)
    tot = mr[ix]
    opb = opv[b, ix].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        direct = np.where(opb > 0, opb, np.nan) / op_a - 1.0
    ok = np.isfinite(direct)                     # 正常开盘到开盘的名
    ovn = np.where(ok, ovn, 0.0); itd = np.where(ok, itd, 0.0)
    uns = tot - ovn - itd
    return {"overnight": float(np.mean(ovn)), "intraday": float(np.mean(itd)), "resid_div": 0.0,
            "unsplit": float(np.mean(uns)), "total": float(np.mean(tot)), "share_valid_days": float(ok.mean())}


def daynight_core(d, sig, on, intr):
    rv = d.ret.values
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    rows = []
    for k, li, si, pool in core_selection(d, sig):
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        for leg, ix in [("long", li), ("short", si)]:
            r = _split_close_hold(rv, on, intr, a, b, ix); r.update(t=d.rebal[k], leg=leg); rows.append(r)
    return pd.DataFrame(rows)


def daynight_smallcap(d, sig, fwd_open, fwd40, opv, clv, ops=None):
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    rows = []
    for k, li, si, pool, mr in smallcap_selection(d, sig, fwd_open, fwd40):
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        if b >= opv.shape[0]:
            continue
        for leg, ix in [("long", li), ("short", si)]:
            r = _split_open_hold(clv, opv, a, b, ix, mr, ops); r.update(t=d.rebal[k], leg=leg); rows.append(r)
    return pd.DataFrame(rows)
