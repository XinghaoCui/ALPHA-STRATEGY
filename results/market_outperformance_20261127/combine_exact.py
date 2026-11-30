# -*- coding: utf-8 -*-
"""免借券精确账本组合：毛利+负面应计 统一复合倾斜（真实长仓账本，非线性近似）。
两个免借券alpha源（A毛利盈利 / B负面稀释+应计）合成单一行业内复合信号，温和倾斜，
全投资非负，走 long_only_ledger 精确计成本。对照纯A毛利/纯B双向/市场。
用法：py -3.14 -B results/market_outperformance_20261127/combine_exact.py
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
from benchmark import long_only_ledger, ff_monthly, cagr, sharpe_excess, mdd, COST, WIN_A, WIN_B
from research_panel import build
from index_enhance import within_group_z, tilt_weights
from path_b import within_ind_z


def run(panel):
    rebal = panel.rebal; univ = panel.univ; ind = panel.ind
    mc = panel.mcap.loc[rebal].where(univ)
    b = mc.div(mc.sum(axis=1), axis=0)
    z_gp = within_group_z(panel.gp, ind, panel.mcap, univ)
    z_iss = within_ind_z(panel.issuance, ind, univ)
    z_accr = within_ind_z(panel.accr_bs, ind, univ)
    z_cfo = within_ind_z(panel.cfo_at, ind, univ)
    bad = z_iss.fillna(0) + (z_accr.fillna(0) - z_cfo.fillna(0))   # 高=弱
    # 复合：毛利强(+)+负面弱(-bad)，各半
    composite = 0.5 * z_gp.fillna(0) - 0.5 * bad
    valid = z_gp.notna() | (z_iss.notna() | z_accr.notna())
    composite = composite.where(valid)

    mkt, rf = ff_monthly()
    variants = {"基准a0": b,
                "毛利+负面复合λ0.5": tilt_weights(b, composite, 0.5),
                "毛利+负面复合λ1.0": tilt_weights(b, composite, 1.0)}
    res = {}
    for nm, w in variants.items():
        book = long_only_ledger(w, panel.ret, rebal, COST)
        net = book["net"].copy(); net.index = net.index.to_period("M") + 1
        net.index = net.index.to_timestamp(how="end")
        res[nm] = (net, book["turnover"])
        print(f"    [精确组合] {nm} 完成", flush=True)
    base = res["基准a0"][0]
    rows = []
    for nm, (net, to) in res.items():
        w = pd.concat([net.rename("s"), mkt, rf, base.rename("bb")], axis=1).loc[WIN_A:WIN_B].dropna(subset=["mkt", "rf", "s"])
        s = w["s"]; active = s - w["bb"].reindex(s.index)
        rows.append(dict(变体=nm, 月数=len(s), CAGR=cagr(s), CAGR差vs市场=cagr(s) - cagr(w["mkt"]),
                         超额夏普=sharpe_excess(s, w["rf"]),
                         夏普差vs市场=sharpe_excess(s, w["rf"]) - sharpe_excess(w["mkt"], w["rf"]),
                         主动IR=float(active.mean() / active.std() * np.sqrt(12)) if active.std() > 0 else np.nan,
                         跟踪误差=float(active.std() * np.sqrt(12)),
                         市场β=float(np.cov(s, w["mkt"])[0, 1] / np.var(w["mkt"])), MDD=mdd(s), 月均换手=float(to.mean())))
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "combine_exact_stats.csv", index=False)
    print(stats.round(4).to_string(index=False), flush=True)
    pd.DataFrame({nm: v[0] for nm, v in res.items()}).to_csv(HERE / "combine_exact_monthly.csv")
    print("已存 combine_exact_stats/monthly.csv（精确账本，免借券）", flush=True)
    return stats


if __name__ == "__main__":
    run(build())