"""路1+2：2016–2020 弱段归因 + WQ40 慢调仓子时段稳健性（负责人授权研究方向）。

路1 弱段归因：旗舰/各腿 net 按子时段(2000-07/2008-15/2016-20/2021-25)分解；
  最差10月+腿贡献；2009崩溃反弹期旗舰vs方向A；旗舰 beta 暴露分段。
路2 WQ40：月调/季末/相错季度 net 按子时段，验证慢调仓增益是否稳定（尤其弱段）。
flat10bp 统一口径。用法：py rerun_weaksegment.py
"""
from __future__ import annotations
import gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import forward_returns, _leg_to
from characteristics_alpha import _monthly_from_daily
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4
from momentum_targetvol import build_ls
from portfolio_multifactor import zscore_frame, hedge_series
from portfolio_multifactor_strategy import build_intra_mom
from overnight_smallcap_leg import rank_band
from sota_additions import iv3_weights
from execution_capacity import ls_names2, core_overlay

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010
NQ = 10
SEGS = [("2000-07", "2000-01-01", "2007-12-31"), ("2008-15", "2008-01-01", "2015-12-31"),
        ("2016-20", "2016-01-01", "2020-12-31"), ("2021-25", "2021-01-01", "2025-12-31")]


def sh(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(12)) if len(x) > 2 and x.std() > 0 else float("nan")


def seg_sh(x, a, b):
    return sh(pd.Series(x).loc[a:b])


def holding_window(s, start, end):
    period = s.index.to_period("M") + 1
    return s[(period >= pd.Period(start, "M")) & (period <= pd.Period(end, "M"))]


def main():
    print("[1/3] 数据 + 信号 ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    args = SimpleNamespace(window=126, cap=1.5, target=0.12, beta_win=36)
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    fos = pd.read_csv(R / "flagship_opt_series_u3000.csv", index_col=0, parse_dates=True)
    wm_iv = fos["wm_iv"]; del fos; gc.collect()
    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    del g3; gc.collect()
    _, ls_m, _ = build_ls(d, zm); _, ls_i, _ = build_ls(d, zi); _, ls_h, _ = build_ls(d, zh52)
    w3 = iv3_weights({"m": ls_m, "i": ls_i, "h": ls_h}, 36, 0.6)
    compB2 = zm.mul(w3["m"], axis=0) + zi.fillna(0).mul(w3["i"], axis=0) + zh52.fillna(0).mul(w3["h"], axis=0)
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
    sigS = (-on_mom).where(band)
    rpos = [d.close.index.get_loc(t) for t in d.rebal]; opv = op.values
    fo_arr = np.full((len(d.rebal), opv.shape[1]), np.nan, dtype=np.float32)
    for k in range(len(d.rebal) - 1):
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        if b >= opv.shape[0]:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            fo_arr[k] = opv[b] / opv[a] - 1.0
    fwd_open = pd.DataFrame(fo_arr, index=d.rebal, columns=d.close.columns)
    g4 = all_chars_alpha4(d); w40 = g4["wq_alpha40"].where(d.univ)
    fwd40 = forward_returns(d)
    del g4, on, on_m, on_mom, onv, opv, fo_arr, ls_m, ls_i, ls_h, w3; gc.collect()

    monthlyM, changedM, dailyM = ls_names2(d, zm, with_daily=True)
    coreM, levM = core_overlay(dailyM, monthlyM, d, args)
    monthlyB, changedB, dailyB = ls_names2(d, compB2, with_daily=True)
    coreB2, levB = core_overlay(dailyB, monthlyB, d, args)
    toM = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in changedM], index=monthlyM.index)
    toB = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in changedB], index=monthlyB.index)
    resS = ls_names2(d, sigS, stock_monthly=fwd_open)
    resW = ls_names2(d, w40, stock_monthly=fwd40)
    def leg(res):
        g = res[0]
        t = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in res[1]], index=g.index)
        return (g - 2 * C10 * t)
    gS_n, gW_n = leg(resS), leg(resW)
    idx = coreB2.dropna().index
    def al(x):
        return pd.Series(x).reindex(idx).fillna(0)
    coreM_net = coreM.reindex(idx) - 2 * C10 * al(toM) * al(levM).replace(0, 1)
    coreB2_net = coreB2 - 2 * C10 * al(toB) * al(levB).replace(0, 1)
    gS_n = gS_n.reindex(idx); gW_n = gW_n.reindex(idx)
    flag = 0.56 * coreB2_net + 0.24 * gS_n + 0.20 * gW_n
    strat = {"方向A": coreM_net, "B2核心": coreB2_net, "小盘腿": gS_n, "WQ40腿": gW_n, "旗舰": flag}

    print("[2/3] 路1 弱段归因 ...", flush=True)
    rows = []
    for nm, s in strat.items():
        row = dict(策略=nm, 全样本=sh(s))
        for lab, a, b in SEGS:
            row[lab] = sh(holding_window(s, a, b))
        rows.append(row)
    seg_tbl = pd.DataFrame(rows)
    seg_tbl.to_csv(R / "weaksegment_by_leg.csv", index=False)
    print(seg_tbl.round(3).to_string(index=False), flush=True)
    # 最差10月 + 腿贡献
    mk = (1 + d.ff["mktrf"]).groupby(d.ff.index.to_period("M")).prod(min_count=1) - 1
    mk = pd.Series(mk.reindex(idx.to_period("M") + 1).to_numpy(), index=idx)
    worst = flag.nsmallest(10)
    wrows = []
    for t, v in worst.items():
        wrows.append(dict(建仓日=str(t.date()), 持有月份=str(t.to_period("M") + 1), 旗舰=float(v), B2核心=float(coreB2_net.get(t, np.nan)),
                          小盘=float(gS_n.get(t, np.nan)), WQ40=float(gW_n.get(t, np.nan)),
                          mktrf=float(mk.loc[t])))
    pd.DataFrame(wrows).to_csv(R / "weaksegment_worst10.csv", index=False)
    print("\n旗舰最差10月+腿贡献：", flush=True)
    print(pd.DataFrame(wrows).round(4).to_string(index=False), flush=True)
    # 2009崩溃反弹期
    reb = holding_window(flag, "2009-01", "2010-12")
    print(f"\n2009-10反弹期：旗舰净夏普 {sh(reb):.3f} vs 方向A {sh(holding_window(coreM_net, '2009-01', '2010-12')):.3f}", flush=True)
    # 旗舰 beta 分段（对 mktrf 回归）
    # mk is aligned to the return earned after formation.
    betas = {}
    for lab, a, b in SEGS:
        ss = holding_window(flag, a, b); mm = mk.reindex(ss.index)
        common = ss.dropna().index.intersection(mm.dropna().index)
        if len(common) > 12:
            X = np.column_stack([np.ones(len(common)), mm.loc[common].values])
            beta = np.linalg.lstsq(X, ss.loc[common].values, rcond=None)[0][1]
            betas[lab] = float(beta)
    print("旗舰市场beta分段:", {k: round(v, 3) for k, v in betas.items()}, flush=True)

    print("[3/3] 路2 WQ40 慢调仓子时段 ...", flush=True)
    # 复用 rerun_experiments_v2 的 WQ40 衰减逻辑（月调/季末/相错）
    rebal = d.rebal; months = rebal.month
    mc = d.mcap
    namesL, namesS = [], []
    H = np.full((len(rebal), 3), np.nan)
    for k in range(len(rebal) - 3):
        mask_k = d.univ.iloc[k].values & np.isfinite(w40.iloc[k].values)
        idxk = np.where(mask_k)[0]
        if len(idxk) < NQ * 5:
            namesL.append(None); namesS.append(None); continue
        sv = pd.Series(w40.iloc[k].values[idxk], index=idxk)
        q = pd.qcut(sv.rank(method="first"), NQ, labels=False).values
        L = set(d.close.columns.values[idxk[q == NQ - 1]]); S = set(d.close.columns.values[idxk[q == 0]])
        namesL.append(L); namesS.append(S)
        li = d.close.columns.get_indexer(list(L)); si = d.close.columns.get_indexer(list(S))
        for h in range(3):
            mr = fwd40.iloc[k + h].values
            H[k, h] = np.nanmean(mr[li]) - np.nanmean(mr[si])
    to_month = []; prevL = prevS = None
    for k in range(len(rebal)):
        L = namesL[k] if k < len(namesL) else None; S = namesS[k] if k < len(namesS) else None
        if L is None or prevL is None:
            to_month.append(0.0 if L is None else np.nan)
        else:
            to_month.append(_leg_to(L, prevL) + _leg_to(S, prevS))
        if L is not None:
            prevL, prevS = L, S
    gross_month = pd.Series(H[:, 0], index=rebal); to_month = pd.Series(to_month, index=rebal)
    qend = [k for k in range(len(rebal) - 3) if months[k] % 3 == 0 and namesL[k] is not None]
    gross_q = pd.Series(np.nan, index=rebal); to_q = pd.Series(0.0, index=rebal)
    prevL = prevS = None
    for k in qend:
        L, S = namesL[k], namesS[k]
        tq = (_leg_to(L, prevL) + _leg_to(S, prevS)) if prevL is not None else 0.0
        for h in range(3):
            if k + h < len(rebal):
                gross_q.iloc[k + h] = H[k, h]; to_q.iloc[k + h] = tq / 3.0
        prevL, prevS = L, S
    gross_stag = pd.Series(np.nan, index=rebal)
    for m in range(2, len(rebal)):
        vals = [H[m, 0], H[m - 1, 1], H[m - 2, 2]]
        if all(np.isfinite(v) for v in vals):
            gross_stag.iloc[m] = np.mean(vals)
    to_stag = to_month / 3.0
    wrows = []
    for nm, g, t in [("月调", gross_month, to_month), ("季末", gross_q, to_q), ("相错季度", gross_stag, to_stag)]:
        n = (g - 2 * C10 * t).reindex(idx)
        row = dict(变体=nm, 全样本=sh(n))
        for lab, a, b in SEGS:
            row[lab] = sh(holding_window(n, a, b))
        wrows.append(row)
    wq_seg = pd.DataFrame(wrows)
    wq_seg.to_csv(R / "wq40_slowrebal_subperiod.csv", index=False)
    print(wq_seg.round(3).to_string(index=False), flush=True)
    print("已存 results/weaksegment_by_leg.csv / weaksegment_worst10.csv / wq40_slowrebal_subperiod.csv", flush=True)


if __name__ == "__main__":
    main()
