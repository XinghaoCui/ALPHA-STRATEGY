"""旗舰候选增量重试（负责人「没有能改善的因子了吗」）：

① 净股权融资(net_equity_iss)作旗舰腿重试——近年2021+净夏普1.588极强，全样本「稀释」结论需近年重估。
   变体：旗舰+neiss 10/20%（替代WQ40或等比稀释核心），共同月配对CI。
② 财报日精炼核心（total+ann）入旗舰，旗舰级增量+子时段。
修正版旗舰口径（pit+买入持有），flat10bp，共同月。用法：py rerun_flagship_candidates.py
"""
from __future__ import annotations
import gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

from data_loader import load_comp, load_comp_link, load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import forward_returns, _leg_to
from characteristics_alpha import _monthly_from_daily
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4
from momentum_targetvol import build_ls, realized_vol
from portfolio_multifactor import zscore_frame, hedge_series
from portfolio_multifactor_strategy import build_intra_mom
from overnight_smallcap_leg import rank_band
from sota_additions import iv3_weights
from execution_capacity import ls_names2, core_overlay
from rerun_fix2_shortside import buyhold_core_monthly

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010
FORM, SKIP = 252, 21


def sh(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(12)) if len(x) > 2 and x.std() > 0 else float("nan")


def boot_diff(a, b, block=6, B=1000, seed=7):
    a = pd.Series(a).dropna(); b = pd.Series(b).dropna()
    idx = a.index.intersection(b.index); a, b = a.loc[idx].values, b.loc[idx].values
    n = len(a)
    if n < block * 2:
        return (np.nan,) * 3
    rng = np.random.default_rng(seed); diffs = []; nb = int(np.ceil(n / block))
    for _ in range(B):
        st = rng.integers(0, n - block + 1, nb)
        ia = np.concatenate([np.arange(s, s + block) for s in st])[:n]
        sa = a[ia].mean() / a[ia].std() * np.sqrt(12) if a[ia].std() > 0 else 0
        sb = b[ia].mean() / b[ia].std() * np.sqrt(12) if b[ia].std() > 0 else 0
        diffs.append(sa - sb)
    return tuple(np.percentile(diffs, [2.5, 50, 97.5]))


def main():
    print("[1/3] 数据 + 组件 ...", flush=True)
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
    neiss_raw = ES3["net_equity_iss"] * g3["net_equity_iss"].where(d.univ)
    neiss = zscore_frame(neiss_raw, d.univ)
    del g3; gc.collect()
    _, ls_m, _ = build_ls(d, zm); _, ls_i, _ = build_ls(d, zi); _, ls_h, _ = build_ls(d, zh52)
    w3 = iv3_weights({"m": ls_m, "i": ls_i, "h": ls_h}, 36, 0.6)
    compB2 = zm.mul(w3["m"], axis=0) + zi.fillna(0).mul(w3["i"], axis=0) + zh52.fillna(0).mul(w3["h"], axis=0)
    # 小盘/WQ40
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
    del g4, on, on_m, on_mom, onv, opv, fo_arr, ls_m, ls_i, ls_h; gc.collect()
    # 核心（买入持有）
    bh_monthly, bh_to = buyhold_core_monthly(d, compB2)
    mk, beta = hedge_series(bh_monthly, d, args.beta_win)
    # 用 dailyB 的 lev 口径：重建 daily
    _, _, dailyB = ls_names2(d, compB2, with_daily=True)
    sigma = realized_vol(dailyB, bh_monthly.index, args.window)
    lev = (args.target / sigma).clip(upper=args.cap).where(sigma.notna(), 1.0)
    core_bh = (bh_monthly - beta * mk) * lev
    core_bh_net = core_bh - 2 * C10 * bh_to.reindex(core_bh.index).fillna(0) * lev
    def leg_net(sig, fwdm, pit=True):
        res = ls_names2(d, sig, stock_monthly=fwdm, pit_selection=pit, fallback_monthly=fwd40)
        g = res[0]
        t = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in res[1]], index=g.index)
        return g - 2 * C10 * t
    gS = leg_net(sigS, fwd_open); gW = leg_net(w40, fwd40)
    gNE = leg_net(neiss, fwd40)   # 净股权融资腿（close→close）
    idx = core_bh_net.dropna().index
    def al(x):
        return pd.Series(x).reindex(idx)
    cb = al(core_bh_net); gS = al(gS); gW = al(gW); gNE = al(gNE)
    base = 0.56 * cb + 0.24 * gS + 0.20 * gW

    print("[2/3] 净股权融资腿重试 ...", flush=True)
    print(f"neiss腿单独 净夏普 {sh(gNE):.3f}（2021+ {sh(gNE.loc['2021-01-01':]):.3f}）", flush=True)
    rows = []
    variants = {
        "旗舰基线56/24/20": base,
        "+neiss10%(替WQ40半)": 0.56 * cb + 0.24 * gS + 0.10 * gW + 0.10 * gNE,
        "+neiss20%(替WQ40)": 0.56 * cb + 0.24 * gS + 0.20 * gNE,
        "+neiss10%(等比稀释)": 0.90 * base + 0.10 * gNE,
        "+neiss20%(等比稀释)": 0.80 * base + 0.20 * gNE,
    }
    for nm, s in variants.items():
        lo, med, hi = boot_diff(s, base)
        rows.append(dict(变体=nm, 净夏普=sh(s), Δvs基线=sh(s) - sh(base),
                         CI_lo=lo, CI_hi=hi, 弱段16_20=sh(s.loc["2016-01-01":"2020-12-31"]),
                         近年21_25=sh(s.loc["2021-01-01":])))
    ne_tbl = pd.DataFrame(rows)
    ne_tbl.to_csv(R / "cand_neiss_flagship.csv", index=False)
    print(ne_tbl.round(4).to_string(index=False), flush=True)

    print("[3/3] 财报日精炼核心旗舰级 ...", flush=True)
    # ann 信号（公告窗口对数收益分量）
    link = load_comp_link()[["gvkey", "permno"]].dropna().drop_duplicates("gvkey")
    link["permno"] = link["permno"].astype(int)
    fq = load_comp("q", columns=["gvkey", "rdq"]).dropna(subset=["rdq"])
    fq["rdq"] = pd.to_datetime(fq["rdq"], errors="coerce")
    fq = fq.dropna(subset=["rdq"]).merge(link, on="gvkey", how="inner")
    fq = fq[fq["permno"].isin(d.close.columns)]
    dates = d.ret.index; dvals = dates.values; cols = d.close.columns
    colpos = {c: i for i, c in enumerate(cols)}
    ann_mask = np.zeros((len(dates), len(cols)), dtype=bool)
    for row in fq.itertuples(index=False):
        ci = colpos.get(row.permno)
        if ci is None:
            continue
        pos = np.searchsorted(dvals, np.datetime64(row.rdq), side="left")
        if pos < len(dates):
            ann_mask[pos, ci] = True
            if pos + 1 < len(dates):
                ann_mask[pos + 1, ci] = True
    logret = np.log1p(d.ret.values)
    ann = pd.DataFrame(np.nan, index=d.rebal, columns=cols)
    tot = pd.DataFrame(np.nan, index=d.rebal, columns=cols)
    for k in range(len(d.rebal)):
        i = rpos[k]; a, b = i - FORM + 1, i - SKIP + 1
        if a < 0:
            continue
        seg = logret[a:b]; mseg = ann_mask[a:b]
        cnt = (~np.isnan(seg)).sum(0)
        tl = np.nansum(seg, axis=0); al2 = np.nansum(np.where(mseg, seg, 0.0), axis=0)
        tl[cnt < 120] = np.nan; al2[cnt < 120] = np.nan
        tot.iloc[k] = tl; ann.iloc[k] = al2
    zm_ref = zscore_frame((tot + ann).where(d.univ), d.univ)
    comp_ref = zm_ref.mul(w3["m"], axis=0) + zi.fillna(0).mul(w3["i"], axis=0) + zh52.fillna(0).mul(w3["h"], axis=0)
    bh_ref, bh_to_ref = buyhold_core_monthly(d, comp_ref)
    mk_r, beta_r = hedge_series(bh_ref, d, args.beta_win)
    core_ref = (bh_ref - beta_r * mk_r) * lev.reindex(bh_ref.index).fillna(1.0)
    core_ref_net = core_ref - 2 * C10 * bh_to_ref.reindex(core_ref.index).fillna(0) * lev.reindex(bh_ref.index).fillna(1.0)
    cr = al(core_ref_net)
    flag_ref = 0.56 * cr + 0.24 * gS + 0.20 * gW
    lo, med, hi = boot_diff(flag_ref, base)
    ref_rows = [dict(变体="旗舰基线", 净夏普=sh(base), 弱段=sh(base.loc["2016-01-01":"2020-12-31"]), 近年=sh(base.loc["2021-01-01":])),
                dict(变体="财报日精炼核心旗舰", 净夏普=sh(flag_ref), 弱段=sh(flag_ref.loc["2016-01-01":"2020-12-31"]), 近年=sh(flag_ref.loc["2021-01-01":]))]
    ref_tbl = pd.DataFrame(ref_rows)
    ref_tbl.to_csv(R / "cand_earnings_flagship.csv", index=False)
    print(ref_tbl.round(4).to_string(index=False), flush=True)
    print(f"精炼旗舰 vs 基线 Δ{sh(flag_ref)-sh(base):+.4f}, CI[{lo:.3f},{hi:.3f}]", flush=True)
    print("已存 results/cand_neiss_flagship.csv / cand_earnings_flagship.csv", flush=True)


if __name__ == "__main__":
    main()