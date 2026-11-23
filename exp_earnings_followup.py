"""路2 跟进：财报日动量——最近vs较早公告拆分 + ann精炼动量组合增量（任务书 H2 深化）。

① 把 ann 拆为「最近一次公告窗口」vs「较早公告窗口」，检验较早公告是否仍有增量
   （任务书警告：若主贡献来自最近 PEAD，查较早公告增量或简化 B2 事件特征）。
② ann 精炼动量 = total_logret + ann_logret（双重计财报分量），对照总动量 IC/LS；
   并构造精炼核心（target-vol+对冲）对比 B2，看组合增量。
用法：py exp_earnings_followup.py
"""
from __future__ import annotations
import gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

from data_loader import load_comp, load_comp_link, load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import forward_returns, evaluate, _leg_to
from momentum_targetvol import build_ls, realized_vol
from portfolio_multifactor import zscore_frame, hedge_series
from portfolio_multifactor_strategy import build_intra_mom
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from sota_additions import iv3_weights
from execution_capacity import ls_names2, core_overlay

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010
FORM, SKIP = 252, 21


def ic_t(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 3 and x.std() > 0 else float("nan")


def sh(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(12)) if len(x) > 2 and x.std() > 0 else float("nan")


def main():
    print("[1/3] 数据 + 公告掩码（最近vs较早）...", flush=True)
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act], d.ff, d.rebal, d.univ[act])
    fwd = forward_returns(d)
    dates = d.ret.index; dvals = dates.values; cols = d.close.columns
    colpos = {c: i for i, c in enumerate(cols)}
    link = load_comp_link()[["gvkey", "permno"]].dropna().drop_duplicates("gvkey")
    link["permno"] = link["permno"].astype(int)
    fq = load_comp("q", columns=["gvkey", "rdq"]).dropna(subset=["rdq"])
    fq["rdq"] = pd.to_datetime(fq["rdq"], errors="coerce")
    fq = fq.dropna(subset=["rdq"]).merge(link, on="gvkey", how="inner")
    fq = fq[fq["permno"].isin(cols)]
    # 每 permno 的公告日位置（排序）
    ann_pos = {}
    for row in fq.itertuples(index=False):
        ci = colpos.get(row.permno)
        if ci is None:
            continue
        pos = np.searchsorted(dvals, np.datetime64(row.rdq), side="left")
        if pos < len(dates):
            ann_pos.setdefault(ci, []).append(pos)
    for ci in ann_pos:
        ann_pos[ci] = sorted(ann_pos[ci])
    logret = np.log1p(d.ret.values)
    rpos = [dates.get_loc(t) for t in d.rebal]
    # 对每个形成窗，分最近一次公告 vs 较早公告
    ann_latest = pd.DataFrame(np.nan, index=d.rebal, columns=cols)
    ann_earlier = pd.DataFrame(np.nan, index=d.rebal, columns=cols)
    tot = pd.DataFrame(np.nan, index=d.rebal, columns=cols)
    for k in range(len(d.rebal)):
        i = rpos[k]; a, b = i - FORM + 1, i - SKIP + 1
        if a < 0:
            continue
        seg = logret[a:b]
        cnt = (~np.isnan(seg)).sum(0)
        tl = np.nansum(seg, axis=0); tl[cnt < 120] = np.nan
        tot.iloc[k] = tl
        al = np.zeros(len(cols)); ae = np.zeros(len(cols))
        for ci, plist in ann_pos.items():
            inwin = [p for p in plist if a <= p < b]
            if not inwin:
                continue
            latest = inwin[-1]
            for p in inwin:
                days = [p - a, p - a + 1]
                vals = [seg[dd, ci] for dd in days if 0 <= dd < seg.shape[0] and np.isfinite(seg[dd, ci])]
                s = sum(vals)
                if p == latest:
                    al[ci] += s
                else:
                    ae[ci] += s
        al[cnt < 120] = np.nan; ae[cnt < 120] = np.nan
        ann_latest.iloc[k] = al; ann_earlier.iloc[k] = ae
    ann_latest = ann_latest.where(d.univ); ann_earlier = ann_earlier.where(d.univ); tot = tot.where(d.univ)
    ann_all = ann_latest + ann_earlier

    print("[2/3] 最近vs较早公告 IC ...", flush=True)
    rows = []
    for nm, sig in [("总动量", tot), ("ann全部", ann_all), ("ann最近一次", ann_latest), ("ann较早", ann_earlier)]:
        r = evaluate(sig, d, fwd, nm)
        rows.append(dict(信号=nm, IC=r["ic"]["mean"], IC_t=r["ic"]["tstat"], 净夏普=r["net_sharpe"]))
    # 较早公告控制最近后的增量
    inc = []
    for t in d.rebal:
        ae = ann_earlier.loc[t]; al = ann_latest.loc[t]; ff = fwd.loc[t]
        ok = ae.notna() & al.notna() & ff.notna()
        if ok.sum() < 50:
            continue
        X = np.column_stack([np.ones(ok.sum()), al[ok].values])
        res = ae[ok].values - X @ np.linalg.lstsq(X, ae[ok].values, rcond=None)[0]
        inc.append(pd.Series(res, index=ae[ok].index).corr(ff[ok], method="spearman"))
    inc = pd.Series(inc)
    print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)
    print(f"较早公告控制最近后增量IC={inc.mean():.4f}, t={ic_t(inc):.2f}", flush=True)

    print("[3/3] ann精炼动量核心 vs B2 ...", flush=True)
    args = SimpleNamespace(window=126, cap=1.5, target=0.12, beta_win=36)
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    fos = pd.read_csv(R / "flagship_opt_series_u3000.csv", index_col=0, parse_dates=True)
    wm_iv = fos["wm_iv"]; del fos; gc.collect()
    zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    del g3; gc.collect()
    zm_base = zscore_frame(raw_momentum(d), d.univ)
    zm_ref = zscore_frame(tot + ann_all, d.univ)   # 精炼：双重计财报分量
    _, ls_m, _ = build_ls(d, zm_base); _, ls_i, _ = build_ls(d, zi); _, ls_h, _ = build_ls(d, zh52)
    w3 = iv3_weights({"m": ls_m, "i": ls_i, "h": ls_h}, 36, 0.6)
    def core_of(zm):
        comp = zm.mul(w3["m"], axis=0) + zi.fillna(0).mul(w3["i"], axis=0) + zh52.fillna(0).mul(w3["h"], axis=0)
        mo, ch, da = ls_names2(d, comp, with_daily=True)
        g, lev = core_overlay(da, mo, d, args)
        to = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in ch], index=mo.index)
        return g - 2 * C10 * to.reindex(g.index).fillna(0) * lev.reindex(g.index).fillna(1)
    core_base = core_of(zm_base); core_ref = core_of(zm_ref)
    idx = core_base.dropna().index.intersection(core_ref.dropna().index)
    cb = core_base.reindex(idx); cr = core_ref.reindex(idx)
    print(f"B2核心(原动量) 净夏普 {sh(cb):.4f} → ann精炼核心 {sh(cr):.4f} (Δ{sh(cr)-sh(cb):+.4f})", flush=True)
    print(f"精炼核心2016-20 {sh(cr.loc['2016-01-01':'2020-12-31']):.3f} vs 原 {sh(cb.loc['2016-01-01':'2020-12-31']):.3f}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(R / "exp_earnings_followup.csv", index=False)
    pd.Series(dict(较早控制最近增量IC=float(inc.mean()), 增量t=ic_t(inc),
                   B2原核心夏普=sh(cb), ann精炼核心夏普=sh(cr), Δ=sh(cr)-sh(cb))).to_csv(R / "exp_earnings_core_refine.csv")
    print("已存 results/exp_earnings_followup.csv / exp_earnings_core_refine.csv", flush=True)


if __name__ == "__main__":
    main()