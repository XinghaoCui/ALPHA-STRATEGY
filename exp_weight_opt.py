"""最优配比搜索（负责人「各因子最优配比组合出棒棒的策略」）。

各腿按已验证最优频次：B2核心M(overlay) + 小盘隔夜M + WQ40 Q + 净股权融资 Q + OLS+IPCA M。
Q腿月等效收益ffill对齐月历。网格搜资本权重，净夏普排序+子时段+配对CI vs 新基线。
预登记：主指标净夏普(全样本+近年+弱段三段都报)，放弃条件=弱段恶化或CI含0。
用法：py exp_weight_opt.py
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
from exp_factor_freq import leg_from_signal
from exp_rebalance_freq import freq_dates, sh

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010


def boot_diff(a, b, block=6, B=800, seed=3):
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
    print("[1/3] 数据 + 各腿最优频次 ...", flush=True)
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
    neiss = (ES3["net_equity_iss"] * g3["net_equity_iss"]).where(d.univ)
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
    g4 = all_chars_alpha4(d); w40 = g4["wq_alpha40"].where(d.univ)
    del g4, on, on_m, onv; gc.collect()
    # 核心 M（overlay）
    bh_monthly, bh_to = buyhold_core_monthly(d, compB2)
    mk, beta = hedge_series(bh_monthly, d, args.beta_win)
    _, _, dailyB = ls_names2(d, compB2, with_daily=True)
    sigma = realized_vol(dailyB, bh_monthly.index, args.window)
    lev = (args.target / sigma).clip(upper=args.cap).where(sigma.notna(), 1.0)
    coreM = (bh_monthly - beta * mk) * lev - 2 * C10 * bh_to.reindex(bh_monthly.index).fillna(0) * lev
    me = d.rebal
    qr = me[me.month % 3 == 0]
    sigS_ff = sigS.reindex(d.close.index).ffill()
    w40_ff = w40.reindex(d.close.index).ffill()
    neiss_ff = neiss.reindex(d.close.index).ffill()
    smallM = leg_from_signal(d, lambda t, i: sigS_ff.loc[t].values if t in sigS_ff.index else None, me)
    w40Q = leg_from_signal(d, lambda t, i: w40_ff.loc[t].values if t in w40_ff.index else None, qr)
    neissQ = leg_from_signal(d, lambda t, i: neiss_ff.loc[t].values if t in neiss_ff.index else None, qr)
    r10 = pd.read_csv(R / "ipca_full_returns_20100101.csv", index_col=0, parse_dates=True)
    ch10 = pd.read_csv(R / "ipca_full_choice_20100101.csv", index_col=0)
    ipcaM = r10["OLS期望+IPCA协方差"] - 2 * C10 * float(ch10.loc["OLS期望+IPCA协方差", "换手"])
    # 对齐月历（Q腿月等效ffill）
    idx = coreM.dropna().index
    def al_m(x):
        return pd.Series(x).reindex(idx)
    def al_q(x):
        s = pd.Series(x)
        return s.reindex(s.index.union(idx)).ffill().reindex(idx)
    cb = al_m(coreM); sm = al_m(smallM); wq = al_q(w40Q); ne = al_q(neissQ); ip = al_m(ipcaM)
    legs = {"core": cb, "small": sm, "wq40Q": wq, "neissQ": ne, "ipca": ip}
    # 新基线（旗舰×0.8+IPCA×0.2，全M）作对照
    base = 0.8 * (0.56 * cb + 0.24 * sm + 0.20 * al_m(leg_from_signal(d, lambda t, i: w40_ff.loc[t].values if t in w40_ff.index else None, me))) + 0.2 * ip

    print("[2/3] 网格搜配比 ...", flush=True)
    rows = []
    # 网格：core 0.4-0.65, small 0.1-0.3, wq40Q 0-0.25, neissQ 0-0.15, ipca 0.1-0.3
    for wc in [0.45, 0.55, 0.65]:
        for ws in [0.15, 0.25]:
            for ww in [0.0, 0.15, 0.25]:
                for wn in [0.0, 0.10]:
                    for wi in [0.15, 0.25]:
                        tot = wc + ws + ww + wn + wi
                        if abs(tot - 1.0) > 1e-6:
                            continue
                        s = wc * cb + ws * sm + ww * wq + wn * ne + wi * ip
                        rows.append(dict(core=wc, small=ws, wq40Q=ww, neissQ=wn, ipca=wi,
                                         全样本=sh(s), 近年=sh(s.loc["2021-01-01":]), 弱段=sh(s.loc["2016-01-01":"2020-12-31"])))
    grid = pd.DataFrame(rows).sort_values("全样本", ascending=False)
    grid.to_csv(R / "exp_weight_grid.csv", index=False)
    print("Top10 全样本：", flush=True)
    print(grid.head(10).round(4).to_string(index=False), flush=True)

    print("[3/3] 最优 vs 新基线 CI ...", flush=True)
    best = grid.iloc[0]
    s_best = best["core"] * cb + best["small"] * sm + best["wq40Q"] * wq + best["neissQ"] * ne + best["ipca"] * ip
    lo, med, hi = boot_diff(s_best, base)
    print(f"最优配比 {best[['core','small','wq40Q','neissQ','ipca']].to_dict()}", flush=True)
    print(f"全样本 {sh(s_best):.4f} vs 新基线 {sh(base):.4f}，ΔCI[{lo:.3f},{hi:.3f}]", flush=True)
    print(f"近年 {sh(s_best.loc['2021-01-01':]):.4f} / 弱段 {sh(s_best.loc['2016-01-01':'2020-12-31']):.4f}", flush=True)
    pd.Series(dict(全样本=sh(s_best), 基线=sh(base), CI_lo=lo, CI_hi=hi,
                   近年=sh(s_best.loc["2021-01-01":]), 弱段=sh(s_best.loc["2016-01-01":"2020-12-31"]))).to_csv(R / "exp_weight_best.csv")
    print("已存 results/exp_weight_grid.csv / exp_weight_best.csv", flush=True)


if __name__ == "__main__":
    main()