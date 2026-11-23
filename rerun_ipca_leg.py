"""IPCA 作旗舰分散腿重试（负责人「IPCA夏普不是很高吗」）。

IPCA K* 预测R²全负（非选股alpha），但近15年净夏普1.58/MDD−2%极低波——
作低相关分散腿能否像小盘腿一样改善旗舰风险调整收益？组合增量检验。
用 ipca_full_returns_20100101.csv IPCA_K10（2010+ OOS，191月），flat10成本。
变体：旗舰+IPCA 10/20/30%（替WQ40或等比稀释）；相关/增量CI/子时段。
用法：py rerun_ipca_leg.py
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
from momentum_targetvol import build_ls, realized_vol
from portfolio_multifactor import zscore_frame, hedge_series
from portfolio_multifactor_strategy import build_intra_mom
from overnight_smallcap_leg import rank_band
from sota_additions import iv3_weights
from execution_capacity import ls_names2
from rerun_fix2_shortside import buyhold_core_monthly

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010


def sh(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(12)) if len(x) > 2 and x.std() > 0 else float("nan")


def boot_diff(a, b, block=6, B=1000, seed=11):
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
    print("[1/2] 旗舰组件 ...", flush=True)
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
    bh_monthly, bh_to = buyhold_core_monthly(d, compB2)
    mk, beta = hedge_series(bh_monthly, d, args.beta_win)
    _, _, dailyB = ls_names2(d, compB2, with_daily=True)
    sigma = realized_vol(dailyB, bh_monthly.index, args.window)
    lev = (args.target / sigma).clip(upper=args.cap).where(sigma.notna(), 1.0)
    core_bh = (bh_monthly - beta * mk) * lev
    core_net = core_bh - 2 * C10 * bh_to.reindex(core_bh.index).fillna(0) * lev
    def leg_net(sig, fwdm):
        res = ls_names2(d, sig, stock_monthly=fwdm, pit_selection=True, fallback_monthly=fwd40)
        g = res[0]
        t = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in res[1]], index=g.index)
        return g - 2 * C10 * t
    gS = leg_net(sigS, fwd_open); gW = leg_net(w40, fwd40)
    # IPCA K10 净（2010+ OOS）：gross − 2c·to（to 用 choice 表 IPCA_K10 换手）
    ipca_g = pd.read_csv(R / "ipca_full_returns_20100101.csv", index_col=0, parse_dates=True)["IPCA_K10"]
    ch = pd.read_csv(R / "ipca_full_choice_20100101.csv", index_col=0)
    ipca_to = float(ch.loc["IPCA_K10", "换手"])
    ipca_net = ipca_g - 2 * C10 * ipca_to
    idx = core_net.dropna().index
    def al(x):
        return pd.Series(x).reindex(idx)
    cb = al(core_net); gS = al(gS); gW = al(gW); ip = al(ipca_net)
    base = 0.56 * cb + 0.24 * gS + 0.20 * gW
    common = base.dropna().index.intersection(ip.dropna().index)
    corr_ip = float(base.loc[common].corr(ip.loc[common]))

    print("[2/2] IPCA 入旗舰组合增量 ...", flush=True)
    print(f"IPCA_K10 净夏普 {sh(ip):.3f}（2021+ {sh(ip.loc['2021-01-01':]):.3f}），与旗舰相关 {corr_ip:.3f}，换手 {ipca_to:.3f}", flush=True)
    rows = []
    variants = {
        "旗舰基线": base,
        "+IPCA10%(替WQ40半)": 0.56 * cb + 0.24 * gS + 0.10 * gW + 0.10 * ip,
        "+IPCA20%(替WQ40)": 0.56 * cb + 0.24 * gS + 0.20 * ip,
        "+IPCA10%(等比稀释)": 0.90 * base + 0.10 * ip,
        "+IPCA20%(等比稀释)": 0.80 * base + 0.20 * ip,
        "+IPCA30%(等比稀释)": 0.70 * base + 0.30 * ip,
    }
    for nm, s in variants.items():
        lo, med, hi = boot_diff(s, base)
        rows.append(dict(变体=nm, 净夏普=sh(s), Δ=sh(s) - sh(base), CI_lo=lo, CI_hi=hi,
                         MDD=float(((1 + s.dropna()).cumprod() / (1 + s.dropna()).cumprod().cummax() - 1).min()),
                         弱段16_20=sh(s.loc["2016-01-01":"2020-12-31"]), 近年21_25=sh(s.loc["2021-01-01":])))
    tbl = pd.DataFrame(rows)
    tbl.to_csv(R / "cand_ipca_flagship.csv", index=False)
    print(tbl.round(4).to_string(index=False), flush=True)
    print("已存 results/cand_ipca_flagship.csv", flush=True)


if __name__ == "__main__":
    main()