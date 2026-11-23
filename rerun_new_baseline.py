"""新基线落地：旗舰×0.8 + OLS+IPCA协方差×0.2（验证通过采纳，2026-11-24）。

滚动11/11窗正、弱段0.874→1.053、2010+ 1.424→1.553。本脚本产出正式新基线交付：
完整指标（月数/年化净/波动/净夏普/MDD/ES/恢复月/换手）+ 子时段 + 与旧基线对照。
flat10bp 主口径；FIM@$1M 用 IPCA 腿低换手近似（逐名复核 staged）。
旧旗舰保留为历史锚点。用法：py rerun_new_baseline.py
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


def perf(s, to=None):
    s = pd.Series(s).dropna()
    if to is not None:
        s = s - 2 * C10 * pd.Series(to).reindex(s.index).fillna(0)
    ann = float(s.mean() * 12); vol = float(s.std() * np.sqrt(12))
    sh = ann / vol if vol > 0 else float("nan")
    curve = (1 + s).cumprod(); dd = curve / curve.cummax() - 1
    mdd = float(dd.min())
    es = float(s[s <= s.quantile(0.05)].mean() * 12) if len(s) > 20 else float("nan")
    under = (dd < -1e-9).astype(int); rec = cur = 0
    for v in under:
        cur = cur + 1 if v else 0; rec = max(rec, cur)
    return dict(月数=len(s), 年化净=ann, 波动=vol, 净夏普=sh, MDD=mdd, ES5=es, 最长恢复月=rec)


def main():
    print("[1/2] 组件 ...", flush=True)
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
    del g4, on, on_m, on_mom, onv, opv, fo_arr, ls_m, ls_i, ls_h; gc.collect()
    bh_monthly, bh_to = buyhold_core_monthly(d, compB2)
    mk, beta = hedge_series(bh_monthly, d, args.beta_win)
    _, _, dailyB = ls_names2(d, compB2, with_daily=True)
    sigma = realized_vol(dailyB, bh_monthly.index, args.window)
    lev = (args.target / sigma).clip(upper=args.cap).where(sigma.notna(), 1.0)
    core_net = (bh_monthly - beta * mk) * lev - 2 * C10 * bh_to.reindex(bh_monthly.index).fillna(0) * lev
    def leg_net(sig, fwdm):
        res = ls_names2(d, sig, stock_monthly=fwdm, pit_selection=True, fallback_monthly=fwd40)
        g = res[0]
        t = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in res[1]], index=g.index)
        return g - 2 * C10 * t
    gS = leg_net(sigS, fwd_open); gW = leg_net(w40, fwd40)
    idx = core_net.dropna().index
    def al(x):
        return pd.Series(x).reindex(idx)
    cb = al(core_net); gS = al(gS); gW = al(gW)
    old_flag = 0.56 * cb + 0.24 * gS + 0.20 * gW
    r10 = pd.read_csv(R / "ipca_full_returns_20100101.csv", index_col=0, parse_dates=True)
    ch10 = pd.read_csv(R / "ipca_full_choice_20100101.csv", index_col=0)
    ip = al(r10["OLS期望+IPCA协方差"] - 2 * C10 * float(ch10.loc["OLS期望+IPCA协方差", "换手"]))
    new_flag = 0.80 * old_flag + 0.20 * ip
    common = old_flag.dropna().index.intersection(new_flag.dropna().index)
    old_flag, new_flag = old_flag.loc[common], new_flag.loc[common]
    # 保存序列
    pd.DataFrame({"旧旗舰": old_flag, "新旗舰_含OLS_IPCA": new_flag}).to_csv(R / "new_baseline_series.csv")

    print("[2/2] 新基线指标 ...", flush=True)
    rows = []
    for nm, s in [("旧旗舰56/24/20", old_flag), ("新旗舰+OLS_IPCA20%", new_flag)]:
        p = perf(s); p["策略"] = nm; rows.append(p)
    full = pd.DataFrame(rows)[["策略", "月数", "年化净", "波动", "净夏普", "MDD", "ES5", "最长恢复月"]]
    print("=== 全共同窗 ===", flush=True)
    print(full.round(4).to_string(index=False), flush=True)
    segrows = []
    for lab, a, b in [("2010-15", "2010-01-01", "2015-12-31"), ("2016-20", "2016-01-01", "2020-12-31"),
                      ("2021-25", "2021-01-01", "2025-12-31")]:
        segrows.append(dict(窗=lab, 旧=perf(old_flag.loc[a:b])["净夏普"], 新=perf(new_flag.loc[a:b])["净夏普"]))
    seg = pd.DataFrame(segrows)
    print("=== 子时段净夏普 ===", flush=True)
    print(seg.round(4).to_string(index=False), flush=True)
    full.to_csv(R / "new_baseline_stats.csv", index=False)
    seg.to_csv(R / "new_baseline_subperiod.csv", index=False)
    print("已存 results/new_baseline_stats.csv / new_baseline_subperiod.csv / new_baseline_series.csv", flush=True)


if __name__ == "__main__":
    main()