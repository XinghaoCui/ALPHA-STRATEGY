# -*- coding: utf-8 -*-
"""最终免借券候选：盈利族复合（精确账本λ1.0＋跨期）。
稳健核心(cfo_at+pm+gp+accr+roa) vs 全盈利(+rd_at近年增强)。分离稳健锚与近年增强。
负责人放宽闸门：rd_at regime依赖但近年强→保留作增强，不否决。
用法：py -3.14 -B results/market_outperformance_20261127/profit_composite.py
"""
from __future__ import annotations
import sys
import gc
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from factors import prepare
from factor_eval import forward_returns
from characteristics import fundamental_chars, fundamental_chars_ext
from factor_fundamentals_ext import load_industry_map
from benchmark import long_only_ledger, ff_monthly, cagr, sharpe_excess, mdd, COST, WIN_A, WIN_B
from index_enhance import within_group_z, tilt_weights


def main():
    print("[1/3] 建面板+盈利族信号 ...", flush=True)
    d = prepare(None, None, top_univ=100000, min_price=5.0)
    rebal = d.rebal; univ = d.univ
    ind = load_industry_map(d.close.columns, rebal)
    mc = d.mcap.loc[rebal].where(univ)
    b = mc.div(mc.sum(axis=1), axis=0)
    fund = fundamental_chars(d); fext = fundamental_chars_ext(d)
    gp = fund["gp"].where(univ); accr = -fund["accr"].where(univ)   # accr高=弱→取负
    cfo = fext["cfo_at"].where(univ); pm = fext["pm"].where(univ)
    roa = fext["roa"].where(univ); rd = fext["rd_at"].where(univ)
    del fund, fext; gc.collect()
    ret = d.ret; del d; gc.collect()
    print("    组内标准化 ...", flush=True)
    z = {nm: within_group_z(s, ind, mc, univ) for nm, s in
         [("cfo", cfo), ("pm", pm), ("gp", gp), ("accr", accr), ("roa", roa), ("rd", rd)]}
    core = (z["cfo"].fillna(0) + z["pm"].fillna(0) + z["gp"].fillna(0) + z["accr"].fillna(0) + z["roa"].fillna(0)) / 5
    full = (core * 5 + z["rd"].fillna(0)) / 6
    mkt, rf = ff_monthly()

    def to_real(s):
        out = s.copy(); out.index = out.index.to_period("M") + 1
        out.index = out.index.to_timestamp(how="end"); return out

    print("[2/3] 精确账本λ1.0 ...", flush=True)
    rows = []
    store = {}
    for nm, comp in [("稳健核心5因子", core), ("全盈利6因子含rd", full)]:
        w = tilt_weights(b, comp, 1.0)
        book = long_only_ledger(w, ret, rebal, COST)
        net = to_real(book["net"]); store[nm] = net
        turn_real = to_real(book["turnover"])   # 形成月→实现月，窗口内取均值（审查P2修复）
        for lab, a, bb in [("早段00-14", "2000-01-01", "2014-12-31"),
                           ("开发15-25", WIN_A, WIN_B), ("全样本", "2000-01-01", "2025-12-31")]:
            ww = pd.concat([net.rename("s"), mkt, rf], axis=1).loc[a:bb].dropna(subset=["mkt", "rf", "s"])
            if len(ww) < 24:
                continue
            rows.append(dict(组合=nm, 窗=lab, 月数=len(ww), CAGR=cagr(ww["s"]),
                             CAGR差vs市场=cagr(ww["s"]) - cagr(ww["mkt"]),
                             超额夏普=sharpe_excess(ww["s"], ww["rf"]),
                             夏普差vs市场=sharpe_excess(ww["s"], ww["rf"]) - sharpe_excess(ww["mkt"], ww["rf"]),
                             MDD=mdd(ww["s"]), 月均换手=float(turn_real.reindex(ww.index).mean())))
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "profit_composite_stats.csv", index=False)
    pd.DataFrame(store).to_csv(HERE / "profit_composite_monthly.csv")
    print("[3/3] === 盈利族复合（精确账本λ1.0）===", flush=True)
    print(stats.round(4).to_string(index=False), flush=True)
    print("已存 profit_composite_stats/monthly.csv", flush=True)


if __name__ == "__main__":
    main()