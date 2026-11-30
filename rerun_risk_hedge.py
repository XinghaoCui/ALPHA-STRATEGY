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
    curve = (1 + s).cumprod(); dd = curve / curve.cummax().clip(lower=1.0) - 1
    mdd = float(dd.min())
    es = float(s[s <= s.quantile(0.05)].mean()) if len(s) > 20 else float("nan")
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
    g4 = all_chars_alpha4(d); w40 = g4["wq_alpha40"].where(d.univ)
    del g4, on, on_m, on_mom, onv, opv, fo_arr, ls_m, ls_i, ls_h, w3; gc.collect()

    from holdings_ledger import Month, monthly_book, book_series, scaled_core, combined_net
    book = monthly_book(d, lambda t, _: compB2.loc[t], d.rebal, cost=C10)
    small = monthly_book(d, lambda t, _: sigS.loc[t], d.rebal, cost=C10, open_prices=op)
    wq40 = monthly_book(d, lambda t, _: w40.loc[t], d.rebal, cost=C10)
    core = book_series(book)["gross"]
    market, core_beta = hedge_series(core, d, args.beta_win)
    _, _, daily = ls_names2(d, compB2, with_daily=True)
    vol = realized_vol(daily, core.index, args.window)
    lev = (args.target / vol.where(vol > 0)).clip(upper=args.cap)
    elig = core_beta.dropna().index.intersection(lev.dropna().index)
    covered = scaled_core(book, lev, core_beta.reindex(elig), market)
    bare = scaled_core(book, lev, core_beta.reindex(elig) * 0.0, market)
    idx = pd.DatetimeIndex(sorted(set(covered) & set(bare) & set(small) & set(wq40)))
    mk_a = market.reindex(idx)
    weights = pd.DataFrame({"core": 0.56, "small": 0.24, "wq40": 0.20}, index=idx)
    sleeves = {"core": bare, "small": small, "wq40": wq40}
    unhedged = sum(weights[name] * pd.Series({t: leg[t].gross for t in idx}) for name, leg in sleeves.items())
    covered_gross = unhedged - 0.56 * core_beta.reindex(idx) * lev.reindex(idx) * mk_a
    beta_full = roll_beta(unhedged, mk_a, 36)
    risk_u = unhedged.rolling(36, min_periods=24).std().shift(1)
    risk_h = covered_gross.rolling(36, min_periods=24).std().shift(1)
    scale = (risk_h / risk_u.where(risk_u > 0)).clip(0, 1)
    scale = scale.where(scale > 0)
    common = idx[beta_full.notna() & scale.notna() & mk_a.notna()]
    weights = weights.loc[common]
    flag_core = combined_net(dict(sleeves, core=covered), weights, C10)
    flag_noh_net = combined_net(sleeves, weights, C10)
    flag_derisk = combined_net(sleeves, weights.mul(scale.loc[common], axis=0), C10)
    hedges = {}
    for t in common:
        position = pd.Series({"index_future": -beta_full[t]})
        hedges[t] = Month(-beta_full[t] * mk_a[t], position, position * (1 + mk_a[t]))
    full_weights = weights.assign(market_hedge=1.0)
    flag_fullh_net = combined_net(dict(sleeves, market_hedge=hedges), full_weights, C10)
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
    print(f"共同评价月数 {len(common)}，股票与期货订单统一按单边 {C10*1e4:.0f}bp 计费", flush=True)
    print("已存 results/risk_hedge_comparison.csv", flush=True)


if __name__ == "__main__":
    main()
