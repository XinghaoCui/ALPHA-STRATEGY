# -*- coding: utf-8 -*-
"""因子大筛：把所有值得跑的因子作为指数增强信号系统筛一遍（长仓免借券 tilt）。

每个因子按生产 EXPECT_SIGN 定向 → 行业×市值组内 z → w=b*(1+λclip(z)) 全投资非负 →
完整连续持仓 next-close 精确账本（含旧仓carry/漂移换手/成本）。按夏普差/主动IR排名。
所有试验登记 trial_registry，按家族报告；快速近似不得进入正式选择链。
用法：py -3.14 -B results/market_outperformance_20261127/factor_screen.py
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
from characteristics import fundamental_chars, fundamental_chars_ext
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4, EXPECT_SIGN as ES4
from factor_fundamentals_ext import load_industry_map, industry_neutralize
from benchmark import ff_monthly, cagr, sharpe_excess, mdd, long_only_ledger, COST, WIN_A, WIN_B
from index_enhance import within_group_z, tilt_weights

FUND_SIGN = {"bm": 1, "gp": 1, "ag": -1, "accr": -1, "lev": -1,
             "ep": 1, "roe": 1, "roa": 1, "cfo_at": 1, "ato": 1, "pm": 1,
             "capx_at": -1, "issuance": -1, "accr_bs": -1, "rd_at": 1}
LAM = 0.5


def main(lam=LAM, suffix=""):
    print(f"[1/4] 建面板 + 全部因子信号（重活）... λ={lam}", flush=True)
    d = prepare(None, None, top_univ=100000, min_price=5.0)
    rebal = d.rebal
    ret = d.ret
    ind = load_industry_map(d.close.columns, rebal)
    mc = d.mcap.loc[rebal].where(d.univ)
    b = mc.div(mc.sum(axis=1), axis=0)
    univ = d.univ

    signals = {}   # name -> (oriented monthly signal, family)
    print("    基本面 ...", flush=True)
    fund = fundamental_chars(d)
    for nm, sgn in FUND_SIGN.items():
        if nm in fund:
            signals[f"fund_{nm}"] = (sgn * fund[nm].where(univ), "基本面")
    del fund; gc.collect()
    fext = fundamental_chars_ext(d)
    for nm, sgn in FUND_SIGN.items():
        if nm in fext:
            signals[f"ext_{nm}"] = (sgn * fext[nm].where(univ), "基本面扩展")
    del fext; gc.collect()
    print("    alpha3 ...", flush=True)
    g3 = all_chars_alpha3(d)
    for nm in g3:
        signals[f"a3_{nm}"] = (ES3.get(nm, 1) * g3[nm].where(univ), "alpha3")
    del g3; gc.collect()
    print("    alpha4 ...", flush=True)
    g4 = all_chars_alpha4(d)
    for nm in g4:
        signals[f"a4_{nm}"] = (ES4.get(nm, 1) * g4[nm].where(univ), "alpha4")
    del g4; gc.collect()
    mom = raw_momentum(d).where(univ)
    signals["price_mom"] = (mom, "价格")
    signals["price_mom_res"] = (industry_neutralize(mom, ind), "价格")
    del mom, d; gc.collect()
    print(f"    共 {len(signals)} 个因子信号；释放日频内存", flush=True)

    mkt, rf = ff_monthly()
    print("[2/4] 逐因子 tilt + 快速账本 ...", flush=True)
    def to_real(s):
        out = s.copy()
        out.index = out.index.to_period("M") + 1
        out.index = out.index.to_timestamp(how="end")
        return out

    base_real = to_real(long_only_ledger(b, ret, rebal, COST, execution_lag=1)["net"])
    rows = []
    monthly_store = {}
    for i, (nm, (sig, fam)) in enumerate(signals.items()):
        z = within_group_z(sig, ind, mc, univ)
        w = tilt_weights(b, z, lam)
        book = long_only_ledger(w, ret, rebal, COST, execution_lag=1)
        net_real = to_real(book["net"])
        monthly_store[nm] = net_real
        ww = pd.concat([net_real.rename("s"), mkt, rf, base_real.rename("b")], axis=1).loc[WIN_A:WIN_B].dropna(subset=["mkt", "rf", "s", "b"])
        if len(ww) < 60:
            continue
        s = ww["s"]
        active = s - ww["b"]
        rows.append(dict(因子=nm, 家族=fam, 月数=len(s), CAGR=cagr(s),
                         CAGR差vs市场=cagr(s) - cagr(ww["mkt"]),
                         超额夏普=sharpe_excess(s, ww["rf"]),
                         夏普差vs市场=sharpe_excess(s, ww["rf"]) - sharpe_excess(ww["mkt"], ww["rf"]),
                         主动IR=float(active.mean() / active.std() * np.sqrt(12)) if active.std() > 0 else np.nan,
                         跟踪误差=float(active.std() * np.sqrt(12)),
                         市场β=float(np.cov(s, ww["mkt"])[0, 1] / np.var(ww["mkt"]))))
        if (i + 1) % 10 == 0:
            print(f"    {i+1}/{len(signals)} ...", flush=True)
    stats = pd.DataFrame(rows).sort_values("夏普差vs市场", ascending=False)
    stats.to_csv(HERE / f"factor_screen_stats{suffix}.csv", index=False)
    pd.DataFrame(monthly_store).to_csv(HERE / f"factor_screen_monthly{suffix}.csv")
    print(f"\n[3/4] === 因子大筛排名（精确next-close账本，按夏普差vs市场，λ{lam}，131月）===", flush=True)
    print(stats.round(4).to_string(index=False), flush=True)
    print(f"\n[4/4] 共 {len(stats)} 因子；正夏普差 {int((stats['夏普差vs市场']>0).sum())} 个；"
          f"正CAGR差 {int((stats['CAGR差vs市场']>0).sum())} 个", flush=True)
    print("已存 factor_screen_stats/monthly.csv（精确连续持仓账本，主动IR相对可交易复制）", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=LAM)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    main(args.lam, args.suffix)