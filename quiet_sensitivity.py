"""安静动量 quiet_mom 分位阈值敏感性（负责人 2026-11-18 问「0.4 怎么来的」）。

0.4 是 batch-4 构造时的**先验设计参数**（非收益网格挑出）：安静日＝换手低于该股
自己形成窗内 40% 分位的日子（105 天里约 42 天，≥20 天门槛之上稳得住）；与 vclv 的
低<q0.4/高>q0.6 对称分割同惯例（中间 20% 缓冲带避阈值噪声）。本脚本补**描述性
稳健性核验**：q∈{0.2,0.3,0.4,0.5,0.6} 同口径重算 IC/NW-t/净夏普/换手——
**不用于重选参数**（0.4 维持先验），只回答「结论是否刀锋依赖」。

sanity：q=0.4 须复现**同批重跑**的 alpha4_summary.csv quiet_mom 锚点（IC/NW-t/净夏普/换手；
审计 P1-I 修复：旧版硬编码 batch-4 旧口径数字 0.031546/6.709984/0.775269，universe/成本口径
修复后必然失配——锚点改读同批 CSV，单一事实来源）。构造逐字复制 characteristics_alpha4 D1。
结果 -> results/quiet_sensitivity.csv。用法：PYTHONIOENCODING=utf-8 py quiet_sensitivity.py
"""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import load_crsp
from factors import FactorData, prepare
from factor_eval import forward_returns, evaluate
from factor_fundamentals import nw_t
from alpha_ops import ts_quantile

RESULTS = Path(__file__).resolve().parent / "results"
QGRID = [0.2, 0.3, 0.4, 0.5, 0.6]


def quiet_signal(d, to: pd.DataFrame, q: float) -> pd.DataFrame:
    """逐字复制 characteristics_alpha4 D1：formation (i-126, i-21] 105 日，
    安静日 = TO < 窗内 q 分位（past-only），收益求和；min_obs 60 / nquiet>=20。"""
    rv, tv = d.ret.values, to.values
    out = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        if i < 126:
            continue
        cidx = np.where(d.univ.iloc[j].values)[0]
        if len(cidx) < 10:
            continue
        sff = slice(i - 125, i - 20)
        rff = rv[sff][:, cidx].astype(float)
        toff = tv[sff][:, cidx].astype(float)
        thr = ts_quantile(toff, q, min_obs=60)
        vto_f, vr_f = ~np.isnan(toff), ~np.isnan(rff)
        quiet = vto_f & vr_f & (toff < thr[None, :])
        nquiet = quiet.sum(0)
        cnt = vto_f.sum(0)
        qm = np.where(quiet, rff, 0.0).sum(0)
        qm[(cnt < 60) | (nquiet < 20) | (thr <= 0)] = np.nan
        out.iloc[j, cidx] = qm
    return out


def main():
    d = prepare(None, None, top_univ=3000)
    active = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active],
                   d.dollarvol[active], d.ff, d.rebal, d.univ[active])
    px = load_crsp(columns=["permno", "date", "turnover"], float32=True)
    to = px.pivot(index="date", columns="permno", values="turnover").sort_index()
    del px; gc.collect()
    to = to.reindex(index=d.close.index, columns=d.close.columns)
    fwd = forward_returns(d)
    rows = []
    for q in QGRID:
        sig = quiet_signal(d, to, q)
        r = evaluate(sig, d, fwd, f"quiet_q{q:.1f}")   # quiet 先验 +1，raw 即定向后
        ic = r["ic_series"]
        net15 = r["ls_series"] - 2 * 0.0015 * r["turnover"]
        sh15 = net15.mean() / net15.std() * np.sqrt(12)
        rows.append(dict(分位=q, IC=r["ic"]["mean"], IC_t_NW=nw_t(ic.values),
                         净夏普10bp=r["net_sharpe"], 净夏普15bp参照=sh15,
                         净年化=r["net_ann"], 换手=r["turnover"], n月=r["n_months"]))
        print(f"    q={q:.1f}: IC={r['ic']['mean']:+.4f} NW-t={nw_t(ic.values):.2f} "
              f"净夏普@10bp={r['net_sharpe']:.3f} @15bp={sh15:.3f} 换手={r['turnover']:.3f}",
              flush=True)
        del sig, r, ic, net15; gc.collect()
    df = pd.DataFrame(rows).set_index("分位")
    anchor = df.loc[0.4]
    # 锚点＝同批重跑的 alpha4_summary quiet_mom（单一事实来源，不硬编码旧口径数字）
    a4 = pd.read_csv(RESULTS / "alpha4_summary.csv", index_col=0).loc["quiet_mom"]
    print(f"\n[sanity] q0.4 IC={anchor['IC']:.6f}(a4 {a4['IC']:.6f}) "
          f"NW-t={anchor['IC_t_NW']:.4f}(a4 {a4['IC_t_NW']:.4f}) "
          f"净夏普@10bp={anchor['净夏普10bp']:.6f}(a4 {a4['net_sharpe']:.6f})",
          flush=True)
    assert abs(anchor["IC"] - a4["IC"]) < 1e-4
    assert abs(anchor["IC_t_NW"] - a4["IC_t_NW"]) < 0.02
    assert abs(anchor["净夏普10bp"] - a4["net_sharpe"]) < 0.002
    assert abs(anchor["换手"] - a4["turnover"]) < 1e-3
    df.to_csv(RESULTS / "quiet_sensitivity.csv")
    print(f"已存 {RESULTS / 'quiet_sensitivity.csv'}（描述性稳健性，0.4 维持先验不重选）",
          flush=True)
    del d, to, fwd; gc.collect()


if __name__ == "__main__":
    main()