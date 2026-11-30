# -*- coding: utf-8 -*-
"""路径D稳健性（提示词：第一个正结果后做成本翻倍/同β对照/敏感性）。

基准+100%旗舰覆盖层（结构②）的压力测试：
  ① alpha 衰减（未来旗舰alpha×0.7/0.5）——样本外退化情景
  ② 交易成本翻倍（旗舰10bp→20bp，额外拖累≈2·C10·月换手·12，月换手≈0.30→+72bp/年）
  ③ 融资成本上行情景（200/300/400bp）
  ④ 组合压力（alpha×0.7 + 融资300bp + 成本翻倍）
同β对照已在 market_overlay.py（β≈1）。另读空头集中度评估借券可得性（结论成败关键）。
用法：py -3.14 -B results/market_outperformance_20261127/path_d_robustness.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from benchmark import cagr, sharpe_excess, mdd, WIN_A, WIN_B

EXTRA_TRADE_DRAG = 2 * 0.001 * 0.30 * 12   # 成本翻倍额外年化拖累≈72bp（月换手0.30近似）


def main():
    df = pd.read_csv(HERE / "benchmark_monthly.csv", index_col=0, parse_dates=True)
    w = df.loc[WIN_A:WIN_B].dropna(subset=["mkt", "rf", "复制净", "旗舰"])
    bench = w["复制净"]; flag = w["旗舰"]; mkt = w["mkt"]; rf = w["rf"]
    mkt_cagr = cagr(mkt); mkt_sr = sharpe_excess(mkt, rf)

    def report(name, s):
        s = pd.Series(s).dropna()
        ww = w.loc[s.index]
        return dict(情景=name, CAGR=cagr(s), CAGR差vs市场=cagr(s) - mkt_cagr,
                    超额夏普=sharpe_excess(s, ww["rf"]), 夏普差vs市场=sharpe_excess(s, ww["rf"]) - mkt_sr,
                    MDD=mdd(s), 市场β=float(np.cov(s, ww["mkt"])[0, 1] / np.var(ww["mkt"])))

    rows = [report("市场基准", mkt)]
    for haircut in [1.0, 0.7, 0.5]:
        for fin in [0.02, 0.03, 0.04]:
            blend = bench + haircut * flag - fin / 12
            rows.append(report(f"alpha×{haircut}+融资{fin*1e4:.0f}bp", blend))
    # 成本翻倍
    flag_2x = flag - EXTRA_TRADE_DRAG / 12
    rows.append(report("成本翻倍+融资200bp", bench + flag_2x - 0.02 / 12))
    # 组合压力
    rows.append(report("压力:alpha×0.7+融资300bp+成本翻倍", bench + 0.7 * flag_2x - 0.03 / 12))
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "path_d_robustness.csv", index=False)
    print(stats.round(4).to_string(index=False), flush=True)

    # 借券可得性：空头集中度
    sc = ROOT / "results/shortside_concentration.csv"
    if sc.exists():
        conc = pd.read_csv(sc, index_col=0)
        print("\n[借券风险] 旗舰空头集中度（rerun_shortside_precise）：", flush=True)
        print(conc.to_string(), flush=True)
    print(f"\n[结论边界] 成本翻倍额外拖累≈{EXTRA_TRADE_DRAG*1e4:.0f}bp/年；融资盈亏平衡≈488bp/年。"
          f"小盘空头借券费若>~400bp或不可得，覆盖层结论失效。需实测借券数据。", flush=True)
    print("已存 path_d_robustness.csv", flush=True)


if __name__ == "__main__":
    main()