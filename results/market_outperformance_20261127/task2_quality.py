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
from factor_eval import forward_returns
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


def buffered_ledger(weights, daily, rebal, ind, b, cost=COST, lag=1, band=0.005):
    """连续持仓+调仓缓冲：目标权重与漂移后持仓差<band的名字不交易（持有），其余调至目标。
    逐行业归一保持行业权重。lag1次日成交。"""
    days = daily.index; cols = daily.columns
    recs = []; prev = None
    for k in range(len(rebal) - 1):
        t = rebal[k]; nxt = rebal[k + 1]
        i0 = days.get_loc(t); i1 = days.get_loc(nxt)
        exec_i = min(i0 + lag, i1)
        target = weights.loc[t].reindex(cols).fillna(0.0).clip(lower=0.0)
        if prev is None:
            old_drift = np.zeros(len(cols)); nav_exec = 1.0
        else:
            win1 = daily.iloc[i0 + 1:exec_i + 1].reindex(columns=cols).fillna(0.0).values
            old_drift = prev.values * np.prod(1.0 + win1, axis=0)
            nav_exec = float(old_drift.sum())
        old_norm = old_drift / nav_exec if nav_exec > 0 else old_drift
        # 缓冲：差异<band持有旧仓（漂移后），否则用目标；全局归一（输入已行业中性，不再逐行业重归一以免创造交易）
        diff = np.abs(target.values - old_norm)
        eff = np.where(diff > band, target.values, old_norm)
        eff = eff / eff.sum() if eff.sum() > 0 else eff
        trade = float(np.abs(eff - old_norm).sum()) if prev is not None else float(eff.sum())
        nav_after = nav_exec * (1.0 - cost * trade)
        new_pos = eff * nav_after
        win2 = daily.iloc[exec_i + 1:i1 + 1].reindex(columns=cols).fillna(0.0).values
        end = new_pos * np.prod(1.0 + win2, axis=0)
        end_nav = float(end.sum())
        recs.append((t, end_nav - 1.0, trade / 2.0))
        prev = pd.Series(end / end_nav, index=cols) if end_nav > 0 else pd.Series(eff, index=cols)
    return pd.DataFrame(recs, columns=["date", "net", "turnover"]).set_index("date")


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

    print("[2/3] 4对照（行业中性，次日成交）...", flush=True)
    w_old = industry_neutral_tilt(b, old_sig, ind, 1.0)
    w_new = industry_neutral_tilt(b, new_sig, ind, 1.0)
    bench_net = to_real(ledger_lag(b, ret, rebal, COST, lag=1)["net"])
    variants = {
        "旧毛利无缓冲": ledger_lag(w_old, ret, rebal, COST, lag=1),
        "新质量无缓冲": ledger_lag(w_new, ret, rebal, COST, lag=1),
        "旧毛利+缓冲": buffered_ledger(w_old, ret, rebal, ind, b, COST, lag=1, band=0.005),
        "新质量+缓冲": buffered_ledger(w_new, ret, rebal, ind, b, COST, lag=1, band=0.005),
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
    print("[3/3] 选股改善=新无缓冲-旧无缓冲；成本节省=旧缓冲-旧无缓冲", flush=True)
    print("已存 task2_quality_stats.csv", flush=True)


if __name__ == "__main__":
    main()