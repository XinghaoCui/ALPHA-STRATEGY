# -*- coding: utf-8 -*-
"""顶因子精确复核+组合：从大筛+跨期选稳健顶因子，精确长仓账本复核+不相关复合。
读 factor_screen_stats.csv + factor_crossperiod.csv 选跨期一致正且夏普差高的因子。
精确账本（long_only_ledger，漂移感知成本）复核 λ0.5/1.0；顶因子等权z复合tilt。
用法：py -3.14 -B results/market_outperformance_20261127/factor_exact_top.py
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
from factors import prepare, raw_momentum
from factor_eval import forward_returns
from characteristics import fundamental_chars, fundamental_chars_ext
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4, EXPECT_SIGN as ES4
from factor_fundamentals_ext import load_industry_map, industry_neutralize
from benchmark import long_only_ledger, ff_monthly, cagr, sharpe_excess, mdd, COST, WIN_A, WIN_B
from index_enhance import within_group_z, tilt_weights
from factor_screen import FUND_SIGN


def select_top(n=8):
    cp = pd.read_csv(HERE / "factor_crossperiod.csv")
    fs = pd.read_csv(HERE / "factor_screen_stats.csv").set_index("因子")
    robust = cp[cp["跨期一致正"] == True].copy()
    robust = robust.sort_values("开发15-25_夏普差", ascending=False)
    return list(robust["因子"].head(n))


def build_signals():
    d = prepare(None, None, top_univ=100000, min_price=5.0)
    rebal = d.rebal
    fwd = forward_returns(d)
    ind = load_industry_map(d.close.columns, rebal)
    mc = d.mcap.loc[rebal].where(d.univ)
    b = mc.div(mc.sum(axis=1), axis=0)
    univ = d.univ
    sig = {}
    fund = fundamental_chars(d)
    for nm, sgn in FUND_SIGN.items():
        if nm in fund:
            sig[f"fund_{nm}"] = sgn * fund[nm].where(univ)
    del fund; gc.collect()
    fext = fundamental_chars_ext(d)
    for nm, sgn in FUND_SIGN.items():
        if nm in fext:
            sig[f"ext_{nm}"] = sgn * fext[nm].where(univ)
    del fext; gc.collect()
    g3 = all_chars_alpha3(d)
    for nm in g3:
        sig[f"a3_{nm}"] = ES3.get(nm, 1) * g3[nm].where(univ)
    del g3; gc.collect()
    g4 = all_chars_alpha4(d)
    for nm in g4:
        sig[f"a4_{nm}"] = ES4.get(nm, 1) * g4[nm].where(univ)
    del g4; gc.collect()
    mom = raw_momentum(d).where(univ)
    sig["price_mom"] = mom
    sig["price_mom_res"] = industry_neutralize(mom, ind)
    del mom; gc.collect()
    ret = d.ret
    del d; gc.collect()
    return sig, b, ind, mc, univ, fwd, rebal, ret


def main():
    top = select_top(8)
    print(f"[1/3] 跨期稳健顶因子: {top}", flush=True)
    sig, b, ind, mc, univ, fwd, rebal, ret = build_signals()
    mkt, rf = ff_monthly()

    def metrics(net, to):
        net_real = net.copy(); net_real.index = net_real.index.to_period("M") + 1
        net_real.index = net_real.index.to_timestamp(how="end")
        out = {}
        for lab, a, bb in [("开发15-25", WIN_A, WIN_B), ("早段00-14", "2000-01-01", "2014-12-31"), ("全样本", "2000-01-01", "2025-12-31")]:
            w = pd.concat([net_real.rename("s"), mkt, rf], axis=1).loc[a:bb].dropna(subset=["mkt", "rf", "s"])
            if len(w) < 24:
                continue
            out[f"{lab}_CAGR差"] = cagr(w["s"]) - cagr(w["mkt"])
            out[f"{lab}_夏普差"] = sharpe_excess(w["s"], w["rf"]) - sharpe_excess(w["mkt"], w["rf"])
        out["月均换手"] = float(to.mean())
        return out

    print("[2/3] 精确账本复核顶因子 ...", flush=True)
    rows = []
    zstore = {}
    for nm in top:
        if nm not in sig:
            continue
        z = within_group_z(sig[nm], ind, mc, univ)
        zstore[nm] = z
        for lam in [0.5, 1.0]:
            w = tilt_weights(b, z, lam)
            book = long_only_ledger(w, ret, rebal, COST)   # 精确漂移感知账本
            rows.append(dict(因子=nm, λ=lam, **metrics(book["net"], book["turnover"])))
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "factor_exact_top_stats.csv", index=False)
    print(stats.round(4).to_string(index=False), flush=True)

    print("[3/3] 顶因子等权z复合（精确gross）...", flush=True)
    zs = [zstore[nm].fillna(0) for nm in top if nm in zstore]
    comp = sum(zs) / len(zs)
    for lam in [0.5, 1.0]:
        w = tilt_weights(b, comp, lam)
        book = long_only_ledger(w, ret, rebal, COST)
        r = dict(因子=f"TOP{len(zs)}复合", λ=lam, **metrics(book["net"], book["turnover"]))
        pd.DataFrame([r]).to_csv(HERE / f"factor_top_composite_lam{lam}.csv", index=False)
        print(r, flush=True)
    print("已存 factor_exact_top_stats.csv / factor_top_composite_*.csv", flush=True)


if __name__ == "__main__":
    main()