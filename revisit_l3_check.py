"""L3 wq40 学习定向腿拼旗舰的诚实稳健性补检（任务 #96 收尾）。

flagship_revisit.py 发现：训练窗(2000-2009) IC 均值 +0.0254 → 学到符号 +1（先验 −1 错），
2010+ OOS standalone 净夏普 0.846、与 base(A4+30%) 相关仅 0.167；静态 wx=0.2 → 1.786。
但静态 wx 网格=描述性（事后挑权重）。本脚本补三件事：
  ① 两资产滚动逆波动（base+L3，36/60月，shift(1)，帽0.5，换仓成本 2c|Δw|）＝
     完全 OOS 的动态配比，与固定 wx=0.2 同窗对比（热身期满后）。
  ② 固定 wx=0.2 混合的子时段稳定性（2010-2015 / 2016-2020 / 2021+）+ 成分相关。
  ③ 成本敏感性：L3 腿单独按 15bp 重定价（标量换手→常数平移；base 仍 10bp＝部分敏感性）。
多重检验记账：符号学习=2 试验；wx 网格 3 值×4 腿=12 试验（描述性）；
本脚本逆波动窗 2 值=2 试验。采纳前须负责人拍板 + 纸面交易。
输入：results/flagship_revisit_series_u3000.csv（已存序列，不重算因子）。
输出：results/revisit_l3_check.csv。中文标签。
用法：PYTHONIOENCODING=utf-8 py revisit_l3_check.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from factor_eval import COST
from momentum_targetvol import perf
from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
SQRT12 = np.sqrt(12.0)


def main():
    s = pd.read_csv(RESULTS / "flagship_revisit_series_u3000.csv",
                    index_col=0, parse_dates=True)
    fs = pd.read_csv(RESULTS / "flagship_opt_series_u3000.csv",
                     index_col=0, parse_dates=True)
    base = s["基线_A4+30%"]
    l3 = s["leg_L3wq40学习定向"]
    core = fs["sig_A4信号逆波动36月"]
    sleeve = fs["sleeve10"]
    rows = []

    # 成分相关（L3 vs base/核心/小盘）
    for nm, x in [("base(A4+30%)", base), ("A4核心", core), ("小盘隔夜", sleeve)]:
        if x is None:
            continue
        idx = l3.index.intersection(x.index)
        rows.append(dict(检验="相关", 对象=f"L3 vs {nm}",
                         值=float(l3.reindex(idx).corr(x.reindex(idx)))))

    # 固定 wx=0.2 子时段
    idx = base.index.intersection(l3.index)
    mix = (0.8 * base.reindex(idx) + 0.2 * l3.reindex(idx)).dropna()
    for lab, a, b in [("2010-2015", "2010-01-01", "2015-12-31"),
                      ("2016-2020", "2016-01-01", "2020-12-31"),
                      ("2021+", "2021-01-01", "2025-12-31"),
                      ("全OOS(2010+)", None, None)]:
        seg = mix.loc[a:b] if a else mix
        p = perf(seg)
        pb = perf(base.reindex(seg.index))
        rows.append(dict(检验="固定wx0.2子时段", 对象=lab,
                         值=p["sharpe"], 净年化=p["ann"], 净MDD=p["mdd"],
                         同窗base夏普=pb["sharpe"], Δ=p["sharpe"] - pb["sharpe"],
                         n月=len(seg)))

    # 两资产滚动逆波动（OOS）
    two = pd.DataFrame({"base": base, "L3": l3}).reindex(idx)
    for win in (36, 60):
        sd = two.rolling(win, min_periods=24).std().shift(1)
        w_l3 = (sd["base"] / (sd["base"] + sd["L3"])).clip(0.0, 0.5)
        # L3 存在前（<2010）→ w=0（只有 base）；σ 缺失热身 → 沿用可得估计
        w_l3 = w_l3.where(two["L3"].notna(), 0.0)
        w_l3 = w_l3.fillna(0.0)
        comb = (1 - w_l3) * two["base"] + w_l3 * two["L3"]
        comb = comb - 2 * COST * w_l3.diff().abs().fillna(0.0)
        oos = comb.loc["2013-01-01":].dropna()     # 2010+36月热身
        fixed_oos = mix.loc["2013-01-01":]
        p, pf = perf(oos), perf(fixed_oos)
        rows.append(dict(检验=f"两资产逆波动{win}月(OOS2013+)", 对象="动态w_L3",
                         值=p["sharpe"], 净年化=p["ann"], 净MDD=p["mdd"],
                         同窗固定夏普=pf["sharpe"], Δ=p["sharpe"] - pf["sharpe"],
                         平均w=float(w_l3.loc["2013-01-01":].mean()),
                         w最大=float(w_l3.max()), n月=len(oos)))
        print(f"逆波动{win}月 OOS(2013+) 净夏普={p['sharpe']:.4f} "
              f"vs 固定0.2 {pf['sharpe']:.4f} Δ={p['sharpe']-pf['sharpe']:+.4f} "
              f"平均w_L3={w_l3.loc['2013-01-01':].mean():.3f}", flush=True)

    # 成本敏感性：L3 腿单独按 15bp 重定价（base 仍 @10bp＝部分敏感性，非全组合 15bp）。
    # 标量换手 → net15 = net10 − 2·(0.0015−COST)·to（逐月常数平移，std 不变）。
    st = pd.read_csv(RESULTS / "flagship_revisit_stats_u3000.csv", index_col=0)
    to40 = float(st.loc["L3wq40学习定向", "换手"])
    l3_15 = l3 - 2 * (0.0015 - COST) * to40
    p15 = perf(l3_15.dropna())
    rows.append(dict(检验="成本敏感性", 对象="L3 standalone @15bp(2010+)",
                     值=p15["sharpe"], 净年化=p15["ann"], 净MDD=p15["mdd"], n月=len(l3.dropna())))
    mix15 = (0.8 * base.reindex(idx) + 0.2 * l3_15.reindex(idx)).dropna()
    pm15, pm10 = perf(mix15), perf(mix.reindex(mix15.index))
    rows.append(dict(检验="成本敏感性", 对象="wx0.2混合 L3腿@15bp(base仍10bp,2010+)",
                     值=pm15["sharpe"], 净年化=pm15["ann"], 净MDD=pm15["mdd"],
                     同窗base夏普=pm10["sharpe"], Δ=pm15["sharpe"] - pm10["sharpe"],
                     n月=len(mix15)))
    print(f"L3 @15bp standalone={p15['sharpe']:.4f} | wx0.2混合(L3腿15bp)={pm15['sharpe']:.4f} "
          f"Δvs同窗10bp混合={pm15['sharpe']-pm10['sharpe']:+.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "revisit_l3_check.csv", index=False)
    print(zh(df).round(4).to_string(index=False))
    print("\n已存 results/revisit_l3_check.csv")


if __name__ == "__main__":
    main()