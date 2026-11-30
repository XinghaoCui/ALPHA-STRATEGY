"""Phase 6 同口径对照表（提示词 Section 五）：月数/年化净/波动/净夏普/MDD/恢复期/换手。

flat10bp 统一口径，共同月份。rung：12-1动量/方向A/B2/B2+小盘/B2+WQ40/旗舰旧/旗舰双修。
另：WQ40 月调/季调。输出 results/phase6_comparison.csv。
用法：py phase6_table.py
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
from portfolio_multifactor import zscore_frame
from portfolio_multifactor_strategy import build_intra_mom
from overnight_smallcap_leg import rank_band
from sota_additions import iv3_weights
from execution_capacity import ls_names2, core_overlay
from rerun_fix2_shortside import buyhold_core_monthly

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010


def perf(s, to=None):
    s = pd.Series(s).dropna()
    if to is not None:
        s = s - 2 * C10 * pd.Series(to).reindex(s.index).fillna(0)
    n = len(s)
    ann = float(s.mean() * 12)
    vol = float(s.std() * np.sqrt(12))
    sh = ann / vol if vol > 0 else float("nan")
    curve = (1 + s).cumprod()
    dd = curve / curve.cummax().clip(lower=1.0) - 1
    mdd = float(dd.min())
    # 恢复期：最长未创新高月数
    under = (dd < -1e-9).astype(int)
    rec, cur = 0, 0
    for v in under:
        cur = cur + 1 if v else 0
        rec = max(rec, cur)
    return dict(月数=n, 年化净=ann, 波动=vol, 净夏普=sh, 最大回撤=mdd, 最长恢复月=rec)


def main():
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
    bh_monthly, bh_to = buyhold_core_monthly(d, compB2)
    from portfolio_multifactor import hedge_series
    mk, beta_bh = hedge_series(bh_monthly, d, args.beta_win)
    coreB2_bh = (bh_monthly - beta_bh * mk) * levB.reindex(bh_monthly.index).fillna(1.0)
    toM = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in changedM], index=monthlyM.index)
    toB = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in changedB], index=monthlyB.index)
    resS_o = ls_names2(d, sigS, stock_monthly=fwd_open)
    resW_o = ls_names2(d, w40, stock_monthly=fwd40)
    resS_p = ls_names2(d, sigS, stock_monthly=fwd_open, pit_selection=True, fallback_monthly=fwd40)
    resW_p = ls_names2(d, w40, stock_monthly=fwd40, pit_selection=True, fallback_monthly=fwd40)
    def leg(res):
        g = res[0]
        t = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in res[1]], index=g.index)
        return g, t
    gS_o, tS_o = leg(resS_o); gW_o, tW_o = leg(resW_o)
    gS_p, tS_p = leg(resS_p); gW_p, tW_p = leg(resW_p)
    idx = coreB2.dropna().index
    def al(x):
        return pd.Series(x).reindex(idx).fillna(0)
    coreM_net = coreM.reindex(idx) - 2 * C10 * al(toM) * al(levM).replace(0, 1)
    coreB2_net = coreB2 - 2 * C10 * al(toB) * al(levB).replace(0, 1)
    coreB2_bh_net = coreB2_bh.reindex(idx) - 2 * C10 * al(bh_to) * al(levB).replace(0, 1)
    mom_net = monthlyM.reindex(idx) - 2 * C10 * al(toM)
    gS_o_n = (gS_o - 2 * C10 * tS_o).reindex(idx); gW_o_n = (gW_o - 2 * C10 * tW_o).reindex(idx)
    gS_p_n = (gS_p - 2 * C10 * tS_p).reindex(idx); gW_p_n = (gW_p - 2 * C10 * tW_p).reindex(idx)
    rows = []
    def add(nm, s):
        p = perf(s); p["策略"] = nm; rows.append(p)
    add("12-1动量多空", mom_net)
    add("方向A(动量+波动对冲)", coreM_net)
    add("B2核心", coreB2_net)
    add("B2+小盘24%", 0.76 * coreB2_net + 0.24 * gS_o_n)
    add("B2+WQ40_20%", 0.80 * coreB2_net + 0.20 * gW_o_n)
    add("旗舰56/24/20(旧)", 0.56 * coreB2_net + 0.24 * gS_o_n + 0.20 * gW_o_n)
    add("旗舰(pit选股+买入持有)", 0.56 * coreB2_bh_net + 0.24 * gS_p_n + 0.20 * gW_p_n)
    out = pd.DataFrame(rows)[["策略", "月数", "年化净", "波动", "净夏普", "最大回撤", "最长恢复月"]]
    out.to_csv(R / "phase6_comparison.csv", index=False)
    print(out.round(4).to_string(index=False), flush=True)
    print("已存 results/phase6_comparison.csv", flush=True)


if __name__ == "__main__":
    main()
