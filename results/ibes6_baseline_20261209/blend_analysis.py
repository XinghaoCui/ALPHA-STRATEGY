# -*- coding: utf-8 -*-
"""A：新基线 ibes6 + 市场混合（资本闭合）全分析。PREREG_extensions.md §A。

从落盘 adoption_monthly_ibes6.csv 复算（不重跑回测）。w∈{0,.1,.2,.3}。
指标+bootstrap vs w0+分段+FF6+危机压力（市场最差月/同跌月）。
用法：PYTHONIOENCODING=utf-8 py -B results/ibes6_baseline_20261209/blend_analysis.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "results" / "sharpe_offensive_20261202"))
sys.path.insert(0, str(ROOT / "results" / "core_window_20261203"))
from ff6_fiveleg_exposure import ff6_monthly, regress_ff6
from core_window_experiment import block_bootstrap

SEED, NBOOT, BLOCK = 20261209, 2000, 12
WS = [0.0, 0.10, 0.20, 0.30]


def sh(e):
    e = np.asarray(e, dtype=float)
    if e.ndim != 1 or e.size < 2 or not np.isfinite(e).all():
        raise ValueError("Sharpe requires at least two finite monthly excess returns")
    sd = e.std(ddof=1)
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Sharpe requires positive finite sample volatility")
    return float(np.sqrt(12) * e.mean() / sd)
def cagr(r): return float(np.prod(1 + r) ** (12 / len(r)) - 1)
def mdd(r):
    nav = np.concatenate([[1.0], np.cumprod(1 + r)]); return float((nav / np.maximum.accumulate(nav) - 1).min())
def cvar(r, q=.05):
    thr = np.quantile(r, q); return float(r[r <= thr].mean())


def main():
    g = pd.read_csv(HERE / "adoption_monthly_ibes6.csv", parse_dates=["realized_month"]).sort_values("realized_month").reset_index(drop=True)
    per = g["realized_month"].dt.to_period("M")
    if not pd.PeriodIndex(per.values).equals(pd.period_range("2015-02", "2025-11", freq="M")):
        raise RuntimeError("blend input window != 2015-02..2025-11 (130)")
    net, mkt, rf = g["net"].values, g["mkt"].values, g["rf"].values
    if not np.isfinite(np.column_stack([net, mkt, rf])).all():
        raise RuntimeError("blend input contains non-finite net/mkt/rf values")
    mkt_excess = mkt - rf
    idx = per.dt.to_timestamp(how="end")
    ff = ff6_monthly()

    rows, boot_rows, seg_rows, ff_rows, crisis_rows = [], [], [], [], []
    blends = {}
    for w in WS:
        p = (1 - w) * net + w * mkt
        blends[w] = p
        e = p - rf
        beta = float(np.cov(e, mkt_excess)[0, 1] / np.var(mkt_excess, ddof=1))
        te = float((p - mkt).std(ddof=1) * np.sqrt(12))
        rows.append(dict(w_mkt=w, n=len(p), cagr=cagr(p), sharpe=sh(e), vol=float(p.std(ddof=1) * np.sqrt(12)),
                         mdd=mdd(p), cvar95=cvar(p), beta=beta, te=te, cagr_gap_mkt=cagr(p) - cagr(mkt)))
        if w > 0:
            bt = block_bootstrap(e, net - rf, p, net, nboot=NBOOT, block=BLOCK, seed=SEED)
            boot_rows.append(dict(w_mkt=w, **bt))
        # 分段
        for nm, (a, b) in {"早H8": ("2015-02", "2020-01"), "晚H8": ("2020-02", "2025-11"),
                           "P1": ("2015-02", "2019-12"), "P2": ("2020-01", "2022-12"),
                           "P3": ("2023-01", "2025-11")}.items():
            m = (per >= pd.Period(a, "M")) & (per <= pd.Period(b, "M"))
            seg_rows.append(dict(w_mkt=w, seg=nm, n=int(m.sum()), sharpe=sh(e[m.values]), cagr=cagr(p[m.values])))
        for y, pos in g.groupby(g["realized_month"].dt.year).groups.items():
            mm = np.asarray(pos, dtype=int)
            seg_rows.append(dict(w_mkt=w, seg=f"year_{y}", n=len(mm), sharpe=sh(e[mm]), cagr=cagr(p[mm])))
        # FF6
        y = pd.Series(e, index=idx)
        for r in regress_ff6(y, ff, lags=(3, 4, 5), expected_n=len(p)):
            ff_rows.append(dict(w_mkt=w, **r))
    # 危机压力：市场最差5月 + 同跌月
    worst_mkt = np.argsort(mkt)[:5]
    joint = (net < 0) & (mkt < 0)
    for i in worst_mkt:
        crisis_rows.append(dict(type="market_worst", month=str(per.iloc[i]), mkt=mkt[i], pure=net[i],
                                **{f"blend{w:.2f}": blends[w][i] for w in WS}))
    jm = np.flatnonzero(joint)
    crisis_rows.append(dict(type="joint_neg_count", month=f"n={len(jm)}", mkt=np.nan, pure=np.nan,
                            **{f"blend{w:.2f}": np.nan for w in WS}))
    for w in WS:
        crisis_rows.append(dict(type="joint_neg_mean", month=f"w={w}", mkt=float(mkt[joint].mean()),
                                pure=float(net[joint].mean()), blend_own=float(blends[w][joint].mean())))

    pd.DataFrame(rows).to_csv(HERE / "blend_summary.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(HERE / "blend_bootstrap.csv", index=False)
    pd.DataFrame(seg_rows).to_csv(HERE / "blend_segments.csv", index=False)
    pd.DataFrame(ff_rows).to_csv(HERE / "blend_ff6.csv", index=False)
    pd.DataFrame(crisis_rows).to_csv(HERE / "blend_crisis.csv", index=False)

    pd.set_option("display.width", 250)
    print("=== 混合主表 ==="); print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("=== bootstrap vs 纯策略 ==="); print(pd.DataFrame(boot_rows)[["w_mkt", "d_sharpe", "d_sharpe_ci_lo", "d_sharpe_ci_hi"]].round(4).to_string(index=False))
    print("=== 危机：市场最差5月 ==="); print(pd.DataFrame(crisis_rows).query("type=='market_worst'").round(4).to_string(index=False))
    print("=== 同跌月均值 ==="); print(pd.DataFrame(crisis_rows).query("type=='joint_neg_mean'").round(4).to_string(index=False))
    print("=== FF6 NW5 alpha ==="); print(pd.DataFrame(ff_rows).query("lag==5")[["w_mkt", "alpha_annual_arith", "alpha_t"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
