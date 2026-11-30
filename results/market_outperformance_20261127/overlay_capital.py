# -*- coding: utf-8 -*-
"""第二条线：旗舰覆盖层合并资金账本。核实A+D 17.56%在realistic融资下成立否。
合并基准(市值加权长仓)+旗舰(5腿滚动iv市场中性LS)逐证券持仓：
  净敞口=Σw（应≈1），毛敞口=Σ|w|，空头名义=Σ|w| for w<0。
借券费按市值档（小盘贵）逐月计；融资拖累=借券费×空头名义。
对比线性假设(固定200bp)与真实逐月借券。报告净CAGR/夏普vs市场+融资敏感性。
用法：py -3.14 -B results/market_outperformance_20261127/overlay_capital.py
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
from benchmark import ff_monthly, cagr, sharpe_excess, mdd, WIN_A, WIN_B
from exp_combo_methods import build_legs, rolling_alloc, LEGS

# 借券费年化（按市值档，文献/券商经验：大盘易借~50bp，小盘难借200-500bp）
BORROW = {"large": 0.005, "mid": 0.015, "small": 0.035}


def main():
    print("[1/4] 建旗舰books+滚动iv权重 ...", flush=True)
    legs, cand, books = build_legs(books=True)
    legs = legs.loc["2010-01-01":]
    l5 = legs[LEGS].dropna()
    Wiv = rolling_alloc(l5, "iv", warmup=60, reest=6)
    # 基准市值权重（从build_legs的面板重建）
    from factors import prepare
    d = prepare(None, None, top_univ=100000, min_price=5.0)
    rebal = d.rebal
    mc = d.mcap.loc[rebal].where(d.univ)
    b = mc.div(mc.sum(axis=1), axis=0)
    mcap_rank = d.mcap.loc[rebal].rank(axis=1, ascending=False, pct=True)
    del d; gc.collect()
    mkt, rf = ff_monthly()

    print("[2/4] 逐月合并持仓+敞口+借券 ...", flush=True)
    # 旗舰合并目标权重 = Σ iv_weight[leg] * leg_target
    common = Wiv.dropna().index
    rows = []
    for lam in [0.5, 1.0]:
        gross_exp = []; short_notional = []; borrow_drag = []; merged_rets = []
        for t in common:
            if t not in b.index:
                continue
            # 旗舰各腿目标权重合并
            fw = pd.Series(0.0, index=b.columns)
            for leg in LEGS:
                if leg in books and t in books[leg]:
                    m = books[leg][t]
                    fw = fw.add(m.target * Wiv.loc[t, leg], fill_value=0.0)
            bw = b.loc[t].reindex(fw.index).fillna(0.0)
            merged = bw + lam * fw
            net_exp = float(merged.sum())
            gross = float(merged.abs().sum())
            short = float(-merged[merged < 0].sum())
            # 借券费按市值档
            rk = mcap_rank.loc[t].reindex(merged.index)
            short_names = merged[merged < 0].index
            drag = 0.0
            for nm in short_names:
                r = rk.get(nm, 1.0)
                tier = "large" if r <= 0.2 else ("mid" if r <= 0.5 else "small")
                drag += abs(merged[nm]) * BORROW[tier] / 12
            gross_exp.append(gross); short_notional.append(short); borrow_drag.append(drag)
        ge = np.mean(gross_exp); sn = np.mean(short_notional); bd = np.mean(borrow_drag)
        rows.append(dict(λ=lam, 平均毛敞口=ge, 平均空头名义=sn, 月均借券拖累=bd, 年化借券拖累=bd * 12))
    expo = pd.DataFrame(rows)
    print(expo.round(4).to_string(index=False), flush=True)
    expo.to_csv(HERE / "overlay_capital_exposure.csv", index=False)

    print("[3/4] 融资敏感性（线性近似：基准净+λ旗舰净−借券）...", flush=True)
    flag = pd.read_csv(ROOT / "results/riskparity_baseline_series.csv", index_col=0, parse_dates=True)["风险平价iv"]
    flag.index = flag.index.to_period("M") + 1; flag.index = flag.index.to_timestamp(how="end")
    bm = pd.read_csv(HERE / "benchmark_monthly.csv", index_col=0, parse_dates=True)
    bench = bm["复制净"]
    # 用逐月真实借券拖累（λ1）
    bd_series = pd.Series(borrow_drag, index=common[:len(borrow_drag)])
    bd_series.index = bd_series.index.to_period("M") + 1; bd_series.index = bd_series.index.to_timestamp(how="end")
    rows2 = []
    for lam in [0.5, 1.0]:
        for borrow_label, drag in [("线性200bp", 0.02 / 12), ("真实逐月借券", bd_series * lam)]:
            blend = bench + lam * flag.reindex(bench.index) - drag
            w = pd.concat([blend.rename("s"), mkt, rf], axis=1).loc[WIN_A:WIN_B].dropna(subset=["mkt", "rf", "s"])
            rows2.append(dict(λ=lam, 融资=borrow_label, CAGR=cagr(w["s"]), CAGR差vs市场=cagr(w["s"]) - cagr(w["mkt"]),
                              超额夏普=sharpe_excess(w["s"], w["rf"]), MDD=mdd(w["s"])))
    fin = pd.DataFrame(rows2)
    print(fin.round(4).to_string(index=False), flush=True)
    fin.to_csv(HERE / "overlay_capital_financing.csv", index=False)
    print("[4/4] 已存 overlay_capital_exposure/financing.csv", flush=True)
    print("注：此为简化资金账本（毛/空敞口+借券），完整保证金/现金利息/净额成交待逐证券账本。", flush=True)


if __name__ == "__main__":
    main()