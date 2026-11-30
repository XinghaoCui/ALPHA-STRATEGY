# -*- coding: utf-8 -*-
"""路径E（可行部分）：风险模型缩放是否改善指数增强。

固定信号（路径A毛利/三票倾斜）+ 固定成交，比较风险预算方式：
  ① 固定倾斜（路径A原样）
  ② TE目标化：按滞后主动收益波动缩放主动部分到目标TE（2%/4%），PIT shift(1)。
    主动收益线性缩放近似（忽略成本随缩放变化，单列此近似）。
完整预测器/风险模型替换（IPCA协方差/AP-tree/岭/浅CART）需重活，列后续；
项目 prior：IPCA 为协方差引擎非alpha、AP-tree 被简单排序压制（AGENT.md §16）。
用法：py -3.14 -B results/market_outperformance_20261127/path_e.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import cagr, sharpe_excess, mdd, WIN_A, WIN_B


def main():
    bm = pd.read_csv(HERE / "benchmark_monthly.csv", index_col=0, parse_dates=True)
    ae = pd.read_csv(HERE / "index_enhance_monthly.csv", index_col=0, parse_dates=True)
    df = pd.concat([bm[["mkt", "rf", "复制净"]], ae[["毛利", "三票等权"]]], axis=1).dropna(subset=["mkt", "rf", "复制净"])
    bench = df["复制净"]; mkt = df["mkt"]; rf = df["rf"]
    mkt_cagr = cagr(mkt.loc[WIN_A:WIN_B]); mkt_sr = sharpe_excess(mkt.loc[WIN_A:WIN_B], rf.loc[WIN_A:WIN_B])

    def rep(name, s):
        w = df.loc[WIN_A:WIN_B].copy(); w["s"] = s.reindex(w.index)
        w = w.dropna(subset=["s"])
        return dict(变体=name, CAGR=cagr(w["s"]), CAGR差vs市场=cagr(w["s"]) - mkt_cagr,
                    超额夏普=sharpe_excess(w["s"], w["rf"]), 夏普差vs市场=sharpe_excess(w["s"], w["rf"]) - mkt_sr,
                    跟踪误差=float((w["s"] - w["复制净"]).std() * np.sqrt(12)), MDD=mdd(w["s"]))

    rows = [rep("固定毛利倾斜(A)", df["毛利"]), rep("固定三票倾斜(A)", df["三票等权"])]
    for sig in ["毛利", "三票等权"]:
        active = df[sig] - bench
        for target in [0.02, 0.04]:
            # 滞后12月主动波动（PIT shift1）→ 缩放因子
            vol = active.rolling(12, min_periods=6).std().shift(1) * np.sqrt(12)
            scale = (target / vol.where(vol > 0)).clip(upper=3.0).fillna(1.0)
            scaled = bench + active * scale
            rows.append(rep(f"{sig}+TE目标{target*100:.0f}%(缩放)", scaled))
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "path_e_stats.csv", index=False)
    print(stats.round(4).to_string(index=False), flush=True)
    print("注：主动收益线性缩放为近似（成本随缩放变化未计）；完整模型替换待重活。", flush=True)
    print("已存 path_e_stats.csv", flush=True)


if __name__ == "__main__":
    main()