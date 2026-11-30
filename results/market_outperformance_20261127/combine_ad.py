# -*- coding: utf-8 -*-
"""A+D 叠加：指数增强基准（路径A毛利倾斜）+ 旗舰市场中性覆盖层（路径D结构②）。
两个不相关 alpha 源叠加：行业内选股（长仓、免借券）+ 旗舰纯alpha（保证金覆盖层）。
对照纯D（原始基准+覆盖层）。融资200bp主口径。轻量（用已有月收益CSV）。
用法：py -3.14 -B results/market_outperformance_20261127/combine_ad.py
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
    w = bm.loc[WIN_A:WIN_B].dropna(subset=["mkt", "rf", "复制净", "旗舰"])
    mkt = w["mkt"]; rf = w["rf"]; flag = w["旗舰"]
    bench = w["复制净"]
    enh = ae["毛利"].reindex(w.index)        # 路径A毛利增强基准
    enh3 = ae["三票等权"].reindex(w.index)
    mkt_cagr = cagr(mkt); mkt_sr = sharpe_excess(mkt, rf)

    def rep(name, s):
        s = pd.Series(s).dropna(); ww = w.loc[s.index]
        return dict(组合=name, CAGR=cagr(s), CAGR差vs市场=cagr(s) - mkt_cagr,
                    超额夏普=sharpe_excess(s, ww["rf"]), 夏普差vs市场=sharpe_excess(s, ww["rf"]) - mkt_sr,
                    MDD=mdd(s), 市场β=float(np.cov(s, ww["mkt"])[0, 1] / np.var(ww["mkt"])))

    rows = [rep("市场", mkt),
            rep("纯D:基准+100%旗舰(200bp)", bench + flag - 0.02 / 12),
            rep("A毛利增强基准", enh),
            rep("A+D:毛利增强+100%旗舰(200bp)", enh + flag - 0.02 / 12),
            rep("A+D:三票增强+100%旗舰(200bp)", enh3 + flag - 0.02 / 12),
            rep("A+D:毛利增强+50%旗舰(200bp)", enh + 0.5 * flag - 0.01 / 12)]
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "combine_ad_stats.csv", index=False)
    print(stats.round(4).to_string(index=False), flush=True)
    print("已存 combine_ad_stats.csv", flush=True)


if __name__ == "__main__":
    main()