"""路B：空头精确归因（负责人授权研究方向）。

① 波动匹配对照：多空核心 vs 多头+指数对冲，两者都 target-vol 缩放到同一事前波动（12%），可比。
② 空头逐名集中度：空头腿 P&L 按名聚合，top10% 名贡献占比 + 小盘/低价/高波（hard-to-borrow 代理）分组。
③ 对冲代理误差：mktrf 作指数代理，beta×{0.8,1.0,1.2} 敏感性 + 无对冲对照（代理误差量级）。
flat10bp。用法：py rerun_shortside_precise.py
"""
from __future__ import annotations
import gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import _leg_to
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from momentum_targetvol import build_ls, realized_vol
from portfolio_multifactor import zscore_frame, hedge_series
from portfolio_multifactor_strategy import build_intra_mom
from sota_additions import iv3_weights
from execution_capacity import ls_names2

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010
NQ = 10


def sh(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(12)) if len(x) > 2 and x.std() > 0 else float("nan")


def compare_core_books(book, d, args):
    from holdings_ledger import Month, book_series, scaled_core
    stock = book_series(book)["gross"]
    longs = {}
    for t, month in book.items():
        names = month.target.index[month.target > 0]
        start, end = month.target.loc[names], month.end_value.reindex(names).fillna(0)
        longs[t] = Month(float((end - start).sum()), start, end)
    long_gross = book_series(longs)["gross"]
    rows, monthly = [], {}
    cases = [("多空核心(target-vol)", stock, book, 1.0),
             ("多头+指数对冲(波动匹配)", long_gross, longs, 1.0)]
    cases += [(f"多空核心 beta×{b}", stock, book, b) for b in [0.8, 1.0, 1.2]]
    cases.append(("多空核心 无对冲", stock, book, 0.0))
    risks = {}
    for name, gross, source, multiplier in cases:
        market, beta = hedge_series(gross, d, args.beta_win)
        exposure = multiplier * beta
        hedged = gross - exposure * market
        risk = hedged.rolling(12, min_periods=6).std().shift(1) * np.sqrt(12)
        lev = (args.target / risk.where(risk > 0)).clip(upper=args.cap).dropna()
        timed = scaled_core(source, lev, exposure.reindex(lev.index), market)
        monthly[name] = book_series(timed, C10)["net"]
        risks[name] = risk * lev
    common = pd.DataFrame(monthly).dropna()
    for name in common:
        rows.append(dict(变体=name, 净夏普=sh(common[name]), 净年化=float(common[name].mean()*12),
                         事前波动=float(risks[name].reindex(common.index).mean()), 月数=len(common)))
    return pd.DataFrame(rows)


def main():
    print("[1/3] 数据 + B2 核心 ...", flush=True)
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
    del ls_m, ls_i, ls_h, w3; gc.collect()
    from holdings_ledger import monthly_book
    book = monthly_book(d, lambda t, _: compB2.loc[t], d.rebal, cost=C10)
    comp = compare_core_books(book, d, args)
    comp.to_csv(R / "shortside_precise.csv", index=False)
    print(comp.round(4).to_string(index=False), flush=True)

    print("[3/3] ② 空头逐名集中度 ...", flush=True)
    # 空头腿逐名 P&L：每个空头名在持有月的收益（做空→−ret）
    short_pnl = {}
    small_pnl = 0.0
    for t, month in book.items():
        shorts = month.target[month.target < 0]
        change = month.end_value.reindex(shorts.index).fillna(0) - shorts
        for nm, value in change.items():
            short_pnl[nm] = short_pnl.get(nm, 0.0) + value
        caps = d.mcap.loc[t].reindex(shorts.index)
        small_pnl += float(change[caps <= caps.quantile(0.25)].sum())
    sp = pd.Series(short_pnl, dtype=float)
    profits = sp.clip(lower=0).sort_values(ascending=False)
    denom = profits.sum()
    conc = dict(空头名数=len(sp), 空头总贡献=float(sp.sum()), 小盘25pct净贡献=float(small_pnl))
    for fraction in [0.1, 0.01]:
        n = max(1, int(len(sp) * fraction))
        conc[f"盈利贡献前{fraction:.0%}证券占毛盈利"] = profits.head(n).sum() / denom if denom > 0 else np.nan
    pd.Series(conc).to_csv(R / "shortside_concentration.csv")
    print("空头逐名集中度:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in conc.items()}, flush=True)
    print("已存 results/shortside_precise.csv / shortside_concentration.csv", flush=True)


if __name__ == "__main__":
    main()
