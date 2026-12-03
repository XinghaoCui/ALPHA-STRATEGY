# -*- coding: utf-8 -*-
"""隔日成交稳健性：带执行延迟的长仓账本（lag0当日收盘 vs lag1次日收盘）。
信号仍在形成月 t（≤t信息），执行延迟 lag 个交易日，持有期相应缩短。
对免借券领先（毛利+负面复合λ1.0）与基准报告延迟后变化。提示词要求。
用法：py -3.14 -B results/market_outperformance_20261127/next_day.py
"""
from __future__ import annotations
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from benchmark import ff_monthly, cagr, sharpe_excess, mdd, long_only_ledger, COST, WIN_A, WIN_B
from research_panel import build
from index_enhance import within_group_z, tilt_weights
from path_b import within_ind_z


def ledger_lag(weights, daily, rebal, cost=COST, lag=1):
    """兼容入口：委托 benchmark.long_only_ledger 的连续持仓实现。

    lag1=次日收盘成交（正式默认）；lag0=形成日收盘成交（仅显式历史诊断）。
    """
    return long_only_ledger(weights, daily, rebal, cost=cost, execution_lag=lag)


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