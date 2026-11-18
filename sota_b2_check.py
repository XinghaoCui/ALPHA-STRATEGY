"""B2 三信号逆波动核心（mom/intra/high52w）采纳级核验（batch-7 补充，任务 #99）。

sota_additions.py 发现 B2 是唯一诚实 OOS 正增强（SOTA 换核心 1.8639 Δ+0.0780）。
本脚本补两项采纳级证据：
  1. 子时段 Δ（2010–2015 / 2016–2020 / 2021+ / 全OOS）——读已保存序列，不重算；
  2. @15bp 部分成本敏感性：B2 核心升 15bp（重算 core_net），小盘腿/wq40 腿保持 10bp
     （batch-6 部分敏感性口径）；sanity B2@10bp 须复现 1.4300。
  3. B2 核心 vs A4 核心相关（族内精炼诊断）+ B2 核心同窗 standalone。
严格无前视同 sota_additions（IV 权重 shift(1)、信号 PIT、tot_ret 含退市）。
结果 -> results/sota_b2_check.csv。用法：PYTHONIOENCODING=utf-8 py sota_b2_check.py
"""
from __future__ import annotations

import gc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import COST
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from momentum_targetvol import build_ls, perf
from portfolio_multifactor import zscore_frame
from portfolio_multifactor_strategy import build_intra_mom, core_net
from sota_additions import iv3_weights, static_blend

RESULTS = Path(__file__).resolve().parent / "results"
COST_REF = 0.0015


def main():
    tag = "u3000"
    ov_args = SimpleNamespace(window=126, cap=1.5, target=0.12, beta_win=36)
    ss = pd.read_csv(RESULTS / f"sota_additions_series_{tag}.csv",
                     index_col=0, parse_dates=True)
    sota = ss["SOTA基线(56/24/20)"].dropna()
    b2mix = ss["SOTA换核心 B2三信号IV(mom/intra/high52w)"].dropna()
    fo = pd.read_csv(RESULTS / f"flagship_opt_series_{tag}.csv",
                     index_col=0, parse_dates=True)
    coreA4 = fo["sig_A4信号逆波动36月"].dropna()
    sleeve10 = fo["sleeve10"].dropna()
    del fo; gc.collect()
    fr = pd.read_csv(RESULTS / f"flagship_revisit_series_{tag}.csv",
                     index_col=0, parse_dates=True)
    legL3 = fr["leg_L3wq40学习定向"].dropna()
    del fr; gc.collect()
    rows = []
    idx = b2mix.index
    for nm, sl in [("全OOS(2010+)", slice(None)),
                   ("2010-2015", slice("2010-01-01", "2015-12-31")),
                   ("2016-2020", slice("2016-01-01", "2020-12-31")),
                   ("2021+", slice("2021-01-01", None))]:
        a, b = b2mix.loc[sl], sota.reindex(b2mix.loc[sl].index)
        pa, pb = perf(a), perf(b)
        rows.append(dict(检验="子时段", 对象=nm, 净夏普=pa["sharpe"],
                         同窗SOTA夏普=pb["sharpe"], Δ=pa["sharpe"] - pb["sharpe"],
                         净年化=pa["ann"], 净MDD=pa["mdd"], n月=len(a)))
        print(f"    {nm}: B2混合={pa['sharpe']:.4f} SOTA={pb['sharpe']:.4f} "
              f"Δ={pa['sharpe']-pb['sharpe']:+.4f} ({len(a)}月)", flush=True)

    print("[2/3] 重建 B2 核心 @10bp/15bp（sanity + 部分成本敏感性）...", flush=True)
    d = prepare(None, None, top_univ=3000)
    active = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active],
                   d.dollarvol[active], d.ff, d.rebal, d.univ[active])
    px = load_crsp(columns=["permno", "date", "adjopen", "adjclose"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    cl = px.pivot(index="date", columns="permno", values="adjclose").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    cl = cl.reindex(index=d.close.index, columns=d.close.columns)
    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, cl), d.univ)
    del op, cl; gc.collect()
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    del g3; gc.collect()
    _, ls_m, _ = build_ls(d, zm)
    _, ls_i, _ = build_ls(d, zi)
    _, ls_h, _ = build_ls(d, zh52)
    w = iv3_weights({"m": ls_m, "i": ls_i, "h": ls_h}, 36, 0.6)
    comp = zm.mul(w["m"], axis=0) + zi.fillna(0.0).mul(w["i"], axis=0) \
        + zh52.fillna(0.0).mul(w["h"], axis=0)
    del ls_m, ls_i, ls_h; gc.collect()
    core10 = core_net(d, comp, ov_args, COST)
    core15 = core_net(d, comp, ov_args, COST_REF)
    sh10 = perf(core10)["sharpe"]
    _sas = pd.read_csv(RESULTS / f"sota_additions_stats_{tag}.csv", index_col=0)
    print(f"    [sanity] B2核心@10bp={sh10:.4f}(sota_additions {_sas.loc['核心:B2三信号IV(mom/intra/high52w)','净_sharpe']:.4f})", flush=True)
    assert abs(sh10 - _sas.loc["核心:B2三信号IV(mom/intra/high52w)", "净_sharpe"]) < 0.002, "sanity 失败：B2 核心不对齐"
    corr_a4 = float(core10.reindex(coreA4.index).corr(coreA4))
    same = core10.reindex(idx)
    rows.append(dict(检验="核心诊断", 对象="B2 vs A4 核心相关", 净夏普=corr_a4, n月=len(same)))
    rows.append(dict(检验="核心诊断", 对象="B2核心同窗standalone", 净夏普=perf(same)["sharpe"],
                     净年化=perf(same)["ann"], 净MDD=perf(same)["mdd"], n月=len(same)))
    mix15 = static_blend(static_blend(core15, sleeve10, 0.3), legL3, 0.2)
    mix15 = mix15.reindex(idx)
    p15, p10 = perf(mix15), perf(b2mix)
    rows.append(dict(检验="成本敏感性", 对象="B2核心15bp+其余10bp", 净夏普=p15["sharpe"],
                     同窗SOTA夏普=perf(sota)["sharpe"], Δ=p15["sharpe"] - perf(sota)["sharpe"],
                     净年化=p15["ann"], 净MDD=p15["mdd"], n月=len(idx)))
    rows.append(dict(检验="成本敏感性", 对象="B2全10bp(参照)", 净夏普=p10["sharpe"],
                     同窗SOTA夏普=perf(sota)["sharpe"], Δ=p10["sharpe"] - perf(sota)["sharpe"],
                     净年化=p10["ann"], 净MDD=p10["mdd"], n月=len(idx)))
    print(f"    B2核心 vs A4 相关={corr_a4:+.3f}；B2核心同窗={perf(same)['sharpe']:.4f}",
          flush=True)
    print(f"    部分15bp: B2混合={p15['sharpe']:.4f}（全10bp {p10['sharpe']:.4f}，"
          f"Δ成本={p15['sharpe']-p10['sharpe']:+.4f}）", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "sota_b2_check.csv", index=False)
    print(f"已存 {RESULTS / 'sota_b2_check.csv'}", flush=True)
    del d, zm, zi, zh52, comp, core10, core15, w, ss, sota, b2mix, coreA4, sleeve10, legL3
    gc.collect()


if __name__ == "__main__":
    main()