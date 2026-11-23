"""路1 风险对冲诊断（任务书 Section 二，预登记 H1：净市场暴露漂移）。

修正版旗舰（pit选股+买入持有核心）。对照：
  ① 现有核心对冲（旗舰as-is） ② 全组合滚动beta对冲（≤t 36月beta） ③ 同比例降仓（风险匹配） ④ 无对冲。
风险预算匹配（同 target-vol 12%）后比净夏普/残余beta/最差月/ES/MDD恢复/换手/对冲损益。
回答：全组合对冲在哪类月省钱、正常月付多少；若同比例降仓达同效→复杂对冲无增量。
mktrf 代理（注明基差假设）。用法：py rerun_risk_hedge.py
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
from execution_capacity import ls_names2, core_overlay
from rerun_fix2_shortside import buyhold_core_monthly

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010


def perf(s):
    s = pd.Series(s).dropna()
    ann = float(s.mean() * 12); vol = float(s.std() * np.sqrt(12))
    sh = ann / vol if vol > 0 else float("nan")
    curve = (1 + s).cumprod(); dd = curve / curve.cummax() - 1
    mdd = float(dd.min())
    es = float(s[s <= s.quantile(0.05)].mean() * 12) if len(s) > 20 else float("nan")
    under = (dd < -1e-9).astype(int); rec = cur = 0
    for v in under:
        cur = cur + 1 if v else 0; rec = max(rec, cur)
    return dict(净夏普=sh, 年化净=ann, 波动=vol, MDD=mdd, ES5=es, 最长恢复月=rec)


def roll_beta(y, x, win=36):
    y = pd.Series(y); x = pd.Series(x).reindex(y.index)
    out = pd.Series(np.nan, index=y.index)
    for i in range(win, len(y)):
        yy = y.iloc[i - win:i].values; xx = x.iloc[i - win:i].values
        ok = np.isfinite(yy) & np.isfinite(xx)
        if ok.sum() >= 24:
            X = np.column_stack([np.ones(ok.sum()), xx[ok]])
            out.iloc[i] = np.linalg.lstsq(X, yy[ok], rcond=None)[0][1]
    return out


def main():
    print("[1/3] 数据 + 修正版旗舰组件 ...", flush=True)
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

    monthlyB, changedB, dailyB = ls_names2(d, compB2, with_daily=True)
    core_hedged, levB = core_overlay(dailyB, monthlyB, d, args)   # 核心对冲后
    mk, beta_core = hedge_series(monthlyB, d, args.beta_win)
    bh_monthly, bh_to = buyhold_core_monthly(d, compB2)
    mk_bh, beta_bh = hedge_series(bh_monthly, d, args.beta_win)
    core_bh_hedged = (bh_monthly - beta_bh * mk_bh) * levB.reindex(bh_monthly.index).fillna(1.0)
    core_bh_unhedged = bh_monthly * levB.reindex(bh_monthly.index).fillna(1.0)
    toB = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in changedB], index=monthlyB.index)
    resS = ls_names2(d, sigS, stock_monthly=fwd_open, pit_selection=True, fallback_monthly=fwd40)
    resW = ls_names2(d, w40, stock_monthly=fwd40, pit_selection=True, fallback_monthly=fwd40)
    def leg(res):
        g = res[0]
        t = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in res[1]], index=g.index)
        return g, t
    gS, tS = leg(resS); gW, tW = leg(resW)
    idx = core_bh_hedged.dropna().index
    def al(x):
        return pd.Series(x).reindex(idx)
    gS = al(gS); gW = al(gW); tS = al(tS).fillna(0); tW = al(tW).fillna(0)
    core_bh_h = al(core_bh_hedged); core_bh_u = al(core_bh_unhedged)
    toB_a = al(bh_to).fillna(0); lev_a = al(levB).fillna(1)
    mk_a = al(mk_bh).fillna(0)
    # 腿净
    gS_n = gS - 2 * C10 * tS; gW_n = gW - 2 * C10 * tW
    core_bh_net = core_bh_h - 2 * C10 * toB_a * lev_a
    # ① 现有核心对冲旗舰（修正版）
    flag_core = 0.56 * core_bh_net + 0.24 * gS_n + 0.20 * gW_n
    # ② 全组合滚动beta对冲：先构造未对冲旗舰gross，再滚beta对冲
    flag_unhedged = 0.56 * core_bh_u + 0.24 * gS + 0.20 * gW
    beta_full = roll_beta(flag_unhedged, mk_a, 36).shift(1)   # ≤t
    hedge_full = beta_full * mk_a
    flag_fullh_g = flag_unhedged - hedge_full
    # 全组合对冲成本：核心/腿换手 + 期货对冲单腿10bp×|Δbeta|
    to_full = 0.56 * toB_a * lev_a + 0.24 * tS + 0.20 * tW
    hedge_to = beta_full.diff().abs().fillna(0)
    flag_fullh_net = flag_fullh_g - 2 * C10 * to_full - C10 * hedge_to
    # ④ 无对冲
    flag_noh_g = flag_unhedged
    flag_noh_net = flag_noh_g - 2 * C10 * to_full
    # ③ 同比例降仓（风险匹配到核心对冲旗舰的波动）
    target_vol = float(flag_core.std() * np.sqrt(12))
    scale_noh = target_vol / (flag_noh_g.std() * np.sqrt(12))
    flag_derisk = flag_noh_g * scale_noh - 2 * C10 * to_full * scale_noh

    print("[2/3] 风险匹配对照 ...", flush=True)
    variants = {"①现有核心对冲": flag_core, "②全组合滚动beta对冲": flag_fullh_net,
                "③同比例降仓(风险匹配)": flag_derisk, "④无对冲": flag_noh_net}
    rows = []
    for nm, s in variants.items():
        p = perf(s)
        bb = roll_beta(s, mk_a, 36)
        p["策略"] = nm; p["残余beta均值"] = float(bb.mean())
        p["最差月"] = float(s.min())
        rows.append(p)
    tbl = pd.DataFrame(rows)[["策略", "净夏普", "年化净", "波动", "残余beta均值", "MDD", "ES5", "最长恢复月", "最差月"]]
    tbl.to_csv(R / "risk_hedge_comparison.csv", index=False)
    print(tbl.round(4).to_string(index=False), flush=True)

    print("[3/3] 对冲损益分月类型 ...", flush=True)
    # ②vs① 对冲增量，按市场上涨/下跌月分组
    diff = flag_fullh_net - flag_core
    mk_up = mk_a > 0
    save_up = float(diff[mk_up.reindex(diff.index).fillna(False)].mean() * 12)
    save_dn = float(diff[~mk_up.reindex(diff.index).fillna(False)].mean() * 12)
    # 2016-20 弱段
    weak = diff.loc["2016-01-01":"2020-12-31"]
    print(f"全组合对冲 vs 核心对冲：市场上涨月年化增量 {save_up:+.4f}，下跌月 {save_dn:+.4f}", flush=True)
    print(f"2016-20弱段年化增量 {float(weak.mean()*12):+.4f}（弱段净夏普 ①{perf(flag_core.loc['2016-01-01':'2020-12-31'])['净夏普']:.3f} ②{perf(flag_fullh_net.loc['2016-01-01':'2020-12-31'])['净夏普']:.3f}）", flush=True)
    print(f"对冲期货换手均值 {float(hedge_to.mean()):.4f}/月，成本 {float((C10*hedge_to).mean()*12):.4f}/年", flush=True)
    print("已存 results/risk_hedge_comparison.csv", flush=True)


if __name__ == "__main__":
    main()