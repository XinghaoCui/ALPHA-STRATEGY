# -*- coding: utf-8 -*-
"""任务2：盈利侧经济改进＋调仓缓冲。分离"改善选股"与"节省成本"。
假设：高毛利中CFO跟得上利润+无持续稀释→超配；利润现金流背离+持续增发→低配。
质量信号 quality = z_cfo - z_accr - z_iss。改进信号 = z_gp + 0.5*quality（盈利由现金流确认）。
行业中性tilt（逐行业归一保持b_ind，消除任务1行业偏离）。缓冲：权重变化<band不交易。
4对照分离来源：旧信号无缓冲(基线) / 新信号无缓冲(选股改善) / 旧信号+缓冲(成本节省) / 新+缓冲(两者)。
用法：py -3.14 -B results/market_outperformance_20261127/task2_quality.py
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
from characteristics import fundamental_chars, fundamental_chars_ext
from factor_fundamentals_ext import load_industry_map
from benchmark import ff_monthly, cagr, sharpe_excess, mdd, COST, WIN_A, WIN_B
from index_enhance import within_group_z
from path_b import within_ind_z
from next_day import ledger_lag


def industry_neutral_tilt(b, z, ind, lam):
    """逐行业 w_i=b_i*(1+lam*z_i) 归一到 b_ind → 行业权重精确＝基准（消除行业偏离）。"""
    w = b.copy().astype("float64")
    for t in b.index:
        gt = ind.loc[t]; bt = b.loc[t]; zt = z.loc[t]
        for g in gt.dropna().unique():
            mem = gt.index[gt == g]
            bm = bt.reindex(mem); zm = zt.reindex(mem).fillna(0.0)
            raw = bm * (1.0 + lam * zm.clip(-2, 2))
            raw = raw.clip(lower=0.0)
            b_ind = bm.sum()
            w.loc[t, mem] = raw * b_ind / raw.sum() if raw.sum() > 0 else bm
    return w


def main():
    print("[1/3] 建面板+信号 ...", flush=True)
    d = prepare(None, None, top_univ=100000, min_price=5.0)
    rebal = d.rebal; univ = d.univ
    ind = load_industry_map(d.close.columns, rebal)
    mc = d.mcap.loc[rebal].where(univ)
    b = mc.div(mc.sum(axis=1), axis=0)
    fund = fundamental_chars(d); fext = fundamental_chars_ext(d)
    gp = fund["gp"].where(univ)
    cfo = fext["cfo_at"].where(univ); accr = fext["accr_bs"].where(univ); iss = fext["issuance"].where(univ)
    del fund, fext; gc.collect()
    ret = d.ret; del d; gc.collect()
    z_gp = within_group_z(gp, ind, mc, univ)
    z_cfo = within_ind_z(cfo, ind, univ); z_accr = within_ind_z(accr, ind, univ); z_iss = within_ind_z(iss, ind, univ)
    quality = z_cfo.fillna(0) - z_accr.fillna(0) - z_iss.fillna(0)
    old_sig = z_gp                                   # 旧：只用毛利
    new_sig = (z_gp.fillna(0) + 0.5 * quality).where(z_gp.notna())   # 新：毛利+质量确认
    mkt, rf = ff_monthly()

    def to_real(s):
        out = s.copy(); out.index = out.index.to_period("M") + 1
        out.index = out.index.to_timestamp(how="end"); return out

    print("[2/3] 2对照（行业中性，次日成交；失效权重带已移除）...", flush=True)
    w_old = industry_neutral_tilt(b, old_sig, ind, 1.0)
    w_new = industry_neutral_tilt(b, new_sig, ind, 1.0)
    bench_net = to_real(ledger_lag(b, ret, rebal, COST, lag=1)["net"])
    variants = {
        "旧毛利无缓冲": ledger_lag(w_old, ret, rebal, COST, lag=1),
        "新质量无缓冲": ledger_lag(w_new, ret, rebal, COST, lag=1),
    }
    rows = []
    for nm, book in variants.items():
        net = to_real(book["net"])
        w = pd.concat([net.rename("s"), mkt, rf, bench_net.rename("bn")], axis=1).loc[WIN_A:WIN_B].dropna(subset=["mkt", "rf", "s"])
        active = w["s"] - w["bn"]
        rows.append(dict(变体=nm, CAGR=cagr(w["s"]), CAGR差vs市场=cagr(w["s"]) - cagr(w["mkt"]),
                         超额夏普=sharpe_excess(w["s"], w["rf"]),
                         夏普差vs市场=sharpe_excess(w["s"], w["rf"]) - sharpe_excess(w["mkt"], w["rf"]),
                         主动年化=float(active.mean() * 12), 月均换手=float(book["turnover"].mean()), MDD=mdd(w["s"])))
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "task2_quality_stats.csv", index=False)
    print(stats.round(4).to_string(index=False), flush=True)
    print("[3/3] 选股改善=新无缓冲-旧无缓冲（权重带历史实验已证失效，移除）", flush=True)
    print("已存 task2_quality_stats.csv", flush=True)


if __name__ == "__main__":
    main()