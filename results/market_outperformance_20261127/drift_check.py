# -*- coding: utf-8 -*-
"""执行拖累缓解验证：①买入持有漂移基准(不月调)vs FF市场；②季调主动tilt的lag稳健性。
假设：月调月末成交错过turn-of-month溢价→买入持有漂移(无交易)无此拖累；低频调仓减少拖累。
用法：py -3.14 -B results/market_outperformance_20261127/drift_check.py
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
from benchmark import ff_monthly, cagr, sharpe_excess, COST, WIN_A, WIN_B
from factor_eval import forward_returns
from research_panel import build
from index_enhance import within_group_z, tilt_weights
from path_b import within_ind_z
from next_day import ledger_lag
from types import SimpleNamespace


def buyhold_drift(b, fwd):
    """买入持有漂移基准：初始b[0]，权重随收益漂移，不调仓→无换手无执行拖累。"""
    rets = []; w = b.iloc[0].copy()
    idx = b.index
    for k in range(len(idx) - 1):
        t = idx[k]
        f = fwd.loc[t].reindex(w.index).fillna(0.0)
        r = float((w * f).sum())
        rets.append((t, r))
        w = w * (1 + f) / (1 + r)
    return pd.Series(dict(rets), dtype=float)


def run(panel):
    rebal = panel.rebal; univ = panel.univ; ind = panel.ind
    mc = panel.mcap.loc[rebal].where(univ)
    b = mc.div(mc.sum(axis=1), axis=0)
    # 买入持有不调仓：必须用连续 t→下月末标签（lag0），不能用next-close新仓窗。
    fwd_cont = forward_returns(SimpleNamespace(rebal=rebal, ret=panel.ret))
    mkt, rf = ff_monthly()

    def to_real(s):
        out = s.copy(); out.index = out.index.to_period("M") + 1
        out.index = out.index.to_timestamp(how="end"); return out

    # ① 买入持有漂移基准
    bh = to_real(buyhold_drift(b, fwd_cont))
    w = pd.concat([bh.rename("bh"), mkt], axis=1).loc[WIN_A:WIN_B].dropna()
    print("=== ① 买入持有漂移基准 vs FF市场（主窗）===", flush=True)
    print(f"漂移基准CAGR={cagr(w['bh'])*100:.2f}% 市场={cagr(w['mkt'])*100:.2f}% 差={(cagr(w['bh'])-cagr(w['mkt']))*100:+.2f}pp 相关={w['bh'].corr(w['mkt']):.5f}", flush=True)

    # ② 毛利+负面复合 月调 vs 季调，lag0/1
    z_gp = within_group_z(panel.gp, ind, panel.mcap, univ)
    z_iss = within_ind_z(panel.issuance, ind, univ)
    z_accr = within_ind_z(panel.accr_bs, ind, univ)
    z_cfo = within_ind_z(panel.cfo_at, ind, univ)
    bad = z_iss.fillna(0) + (z_accr.fillna(0) - z_cfo.fillna(0))
    comp = (0.5 * z_gp.fillna(0) - 0.5 * bad).where(z_gp.notna() | z_iss.notna() | z_accr.notna())
    w_cand = tilt_weights(b, comp, 1.0)
    rows = []
    # 买入持有主动组合：初始tilt后漂移、零换手、无执行拖累（tilt随时间衰减）
    bh_active = to_real(buyhold_drift(w_cand, fwd_cont))
    sw = pd.concat([bh_active.rename("s"), mkt, rf], axis=1).loc[WIN_A:WIN_B].dropna(subset=["mkt", "rf", "s"])
    rows.append(dict(策略="买入持有主动(零换手)", CAGR=cagr(sw["s"]), CAGR差vs市场=cagr(sw["s"]) - cagr(sw["mkt"]),
                     超额夏普=sharpe_excess(sw["s"], sw["rf"]), 月均换手=0.0))
    # 对照：月调lag0（显式历史诊断）与lag1（正式next-close）
    for lag, label in [(0, "月调lag0(当日收盘,诊断)"), (1, "月调lag1(次日收盘,正式)")]:
        book = ledger_lag(w_cand, panel.ret, rebal, COST, lag)
        net = to_real(book["net"])
        sw = pd.concat([net.rename("s"), mkt, rf], axis=1).loc[WIN_A:WIN_B].dropna(subset=["mkt", "rf", "s"])
        rows.append(dict(策略=label, CAGR=cagr(sw["s"]), CAGR差vs市场=cagr(sw["s"]) - cagr(sw["mkt"]),
                         超额夏普=sharpe_excess(sw["s"], sw["rf"]), 月均换手=float(book["turnover"].mean())))
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "drift_check_stats.csv", index=False)
    print("\n=== ② 买入持有主动(零换手) vs 月调lag0诊断/lag1正式 ===", flush=True)
    print(stats.round(4).to_string(index=False), flush=True)
    print("已存 drift_check_stats.csv", flush=True)


if __name__ == "__main__":
    run(build())