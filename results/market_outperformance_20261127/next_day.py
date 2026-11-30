# -*- coding: utf-8 -*-
"""隔日成交稳健性：带执行延迟的长仓账本（lag0当日收盘 vs lag1次日收盘）。
信号仍在形成月 t（≤t信息），执行延迟 lag 个交易日，持有期相应缩短。
对免借券领先（毛利+负面复合λ1.0）与基准报告延迟后变化。提示词要求。
用法：py -3.14 -B results/market_outperformance_20261127/next_day.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from benchmark import ff_monthly, cagr, sharpe_excess, mdd, COST, WIN_A, WIN_B
from research_panel import build
from index_enhance import within_group_z, tilt_weights
from path_b import within_ind_z


def ledger_lag(weights, daily, rebal, cost=COST, lag=0):
    """连续持仓账本（审查P1修复）：旧持仓先按实际收益漂移到成交日(exec_i)收盘，
    再相对漂移后库存调仓扣费，持有新仓至月末。成交日损益归旧持仓，不漏。
    lag0=形成日收盘成交；lag1=次日收盘成交。月初净值归一为1。"""
    days = daily.index; cols = daily.columns
    recs = []; prev = None   # prev=上月末归一化持仓权重
    for k in range(len(rebal) - 1):
        t = rebal[k]; nxt = rebal[k + 1]
        i0 = days.get_loc(t); i1 = days.get_loc(nxt)
        exec_i = min(i0 + lag, i1)
        target = weights.loc[t].reindex(cols).fillna(0.0).clip(lower=0.0)
        ts = float(target.sum())
        if ts <= 0:
            continue
        target = target / ts
        # 阶段1：旧持仓漂移到成交日收盘（含成交日当日收益）
        if prev is None:
            old_drift = np.zeros(len(cols)); nav_exec = 1.0   # 首月现金
        else:
            win1 = daily.iloc[i0 + 1:exec_i + 1].reindex(columns=cols).fillna(0.0).values
            cum1 = np.prod(1.0 + win1, axis=0)
            old_drift = prev.values * cum1
            nav_exec = float(old_drift.sum())
        # 阶段2：成交日收盘相对漂移库存调仓
        old_norm = old_drift / nav_exec if nav_exec > 0 else old_drift
        trade = float(np.abs(target.values - old_norm).sum()) if prev is not None else float(target.values.sum())
        nav_after = nav_exec * (1.0 - cost * trade)
        new_pos = target.values * nav_after
        # 阶段3：新仓持有至月末
        win2 = daily.iloc[exec_i + 1:i1 + 1].reindex(columns=cols).fillna(0.0).values
        cum2 = np.prod(1.0 + win2, axis=0)
        end = new_pos * cum2
        end_nav = float(end.sum())
        net = end_nav - 1.0
        gross = end_nav / (1.0 - cost * trade) - 1.0 if (1.0 - cost * trade) > 0 else net
        recs.append((t, gross, net, trade / 2.0))
        prev = pd.Series(end / end_nav, index=cols) if end_nav > 0 else target
    return pd.DataFrame(recs, columns=["date", "gross", "net", "turnover"]).set_index("date")


def run(panel):
    rebal = panel.rebal; univ = panel.univ; ind = panel.ind
    mc = panel.mcap.loc[rebal].where(univ)
    b = mc.div(mc.sum(axis=1), axis=0)
    z_gp = within_group_z(panel.gp, ind, panel.mcap, univ)
    z_iss = within_ind_z(panel.issuance, ind, univ)
    z_accr = within_ind_z(panel.accr_bs, ind, univ)
    z_cfo = within_ind_z(panel.cfo_at, ind, univ)
    bad = z_iss.fillna(0) + (z_accr.fillna(0) - z_cfo.fillna(0))
    composite = (0.5 * z_gp.fillna(0) - 0.5 * bad).where(z_gp.notna() | z_iss.notna() | z_accr.notna())
    w_cand = tilt_weights(b, composite, 1.0)
    mkt, rf = ff_monthly()

    def to_real(s):
        out = s.copy(); out.index = out.index.to_period("M") + 1
        out.index = out.index.to_timestamp(how="end"); return out

    rows = []
    for nm, w in [("基准", b), ("毛利+负面λ1.0", w_cand)]:
        for lag in [0, 1, 2]:
            book = ledger_lag(w, panel.ret, rebal, COST, lag)
            net = to_real(book["net"])
            ww = pd.concat([net.rename("s"), mkt, rf], axis=1).loc[WIN_A:WIN_B].dropna(subset=["mkt", "rf", "s"])
            s = ww["s"]
            rows.append(dict(组合=nm, 执行延迟=f"lag{lag}", CAGR=cagr(s), CAGR差vs市场=cagr(s) - cagr(ww["mkt"]),
                             超额夏普=sharpe_excess(s, ww["rf"]),
                             夏普差vs市场=sharpe_excess(s, ww["rf"]) - sharpe_excess(ww["mkt"], ww["rf"]),
                             月均换手=float(book["turnover"].mean())))
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "next_day_stats.csv", index=False)
    print(stats.round(4).to_string(index=False), flush=True)
    print("已存 next_day_stats.csv（隔日成交稳健性）", flush=True)
    return stats


if __name__ == "__main__":
    run(build())