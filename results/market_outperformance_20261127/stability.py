# -*- coding: utf-8 -*-
"""领先候选稳定性：A毛利增强+100%旗舰覆盖层(融资200bp)。
分时段（2005-2014 vs 2015-2025）/逐年CAGR差/滚动三年胜率/最长跑输期/上涨下跌月捕获。
提示词：检查结论是否依赖某年某段；2015-2025是开发历史，2005-2014作另一段参照。
用法：py -3.14 -B results/market_outperformance_20261127/stability.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import cagr, sharpe_excess, mdd


def main():
    bm = pd.read_csv(HERE / "benchmark_monthly.csv", index_col=0, parse_dates=True)
    ae = pd.read_csv(HERE / "index_enhance_monthly.csv", index_col=0, parse_dates=True)
    df = pd.concat([bm[["mkt", "rf", "复制净", "旗舰"]], ae["毛利"].rename("enh")], axis=1).dropna(subset=["mkt", "rf", "旗舰", "enh"])
    cand = df["enh"] + df["旗舰"] - 0.02 / 12   # 领先候选
    df["cand"] = cand
    df["active"] = cand - df["mkt"]

    rows = []
    for lab, a, b in [("2005-2014", "2005-01-01", "2014-12-31"),
                      ("2015-2025(开发)", "2015-02-01", "2025-12-31"),
                      ("全样本2005+", "2005-01-01", "2025-12-31")]:
        w = df.loc[a:b].dropna(subset=["cand"])
        if len(w) < 12:
            continue
        rows.append(dict(窗=lab, 月数=len(w), 候选CAGR=cagr(w["cand"]), 市场CAGR=cagr(w["mkt"]),
                         CAGR差=cagr(w["cand"]) - cagr(w["mkt"]),
                         候选超额夏普=sharpe_excess(w["cand"], w["rf"]),
                         市场超额夏普=sharpe_excess(w["mkt"], w["rf"]),
                         候选MDD=mdd(w["cand"]), 市场MDD=mdd(w["mkt"]),
                         月胜率=float((w["active"] > 0).mean())))
    stats = pd.DataFrame(rows)
    stats.to_csv(HERE / "stability_subperiod.csv", index=False)
    print("=== 分时段 ===", flush=True)
    print(stats.round(4).to_string(index=False), flush=True)

    # 逐年 CAGR 差
    yearly = []
    for y in range(2005, 2026):
        w = df.loc[f"{y}-01-01":f"{y}-12-31"].dropna(subset=["cand"])
        if len(w) >= 10:
            yearly.append(dict(年=y, 候选=float((1 + w["cand"]).prod() - 1),
                               市场=float((1 + w["mkt"]).prod() - 1),
                               差=float((1 + w["cand"]).prod() - (1 + w["mkt"]).prod())))
    ydf = pd.DataFrame(yearly)
    ydf.to_csv(HERE / "stability_yearly.csv", index=False)
    print("\n=== 逐年收益差（候选-市场）===", flush=True)
    print(ydf.round(4).to_string(index=False), flush=True)
    print(f"逐年跑赢年数 {int((ydf['差']>0).sum())}/{len(ydf)}", flush=True)

    # 滚动三年胜率
    roll = df["active"].rolling(36).apply(lambda x: (x > 0).mean())
    print(f"\n滚动三年月胜率：均值={roll.mean():.3f} 最小={roll.min():.3f} 最大={roll.max():.3f}", flush=True)

    # 上涨/下跌月捕获
    up = df[df["mkt"] > 0]; dn = df[df["mkt"] < 0]
    print(f"市场上涨月：候选均值{up['cand'].mean()*12:.4f} vs 市场{up['mkt'].mean()*12:.4f}（上涨捕获）", flush=True)
    print(f"市场下跌月：候选均值{dn['cand'].mean()*12:.4f} vs 市场{dn['mkt'].mean()*12:.4f}（下跌保护）", flush=True)

    # 最长跑输期
    under = (df["active"] < 0).astype(int)
    longest = cur = 0
    for v in under:
        cur = cur + 1 if v else 0
        longest = max(longest, cur)
    print(f"最长连续跑输市场月数={longest}", flush=True)
    print("已存 stability_subperiod/yearly.csv", flush=True)


if __name__ == "__main__":
    main()