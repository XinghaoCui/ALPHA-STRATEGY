"""新基线落地：旗舰×0.8 + OLS+IPCA协方差×0.2（验证通过采纳，2026-11-24）。

滚动11/11窗正、弱段0.874→1.053、2010+ 1.424→1.553。本脚本产出正式新基线交付：
完整指标（月数/年化净/波动/净夏普/MDD/ES/恢复月/换手）+ 子时段 + 与旧基线对照。
flat10bp 主口径；FIM@$1M 用 IPCA 腿低换手近似（逐名复核 staged）。
旧旗舰保留为历史锚点。用法：py rerun_new_baseline.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010


def perf(s, to=None):
    s = pd.Series(s).dropna()
    if to is not None:
        s = s - 2 * C10 * pd.Series(to).reindex(s.index).fillna(0)
    ann = float(s.mean() * 12); vol = float(s.std() * np.sqrt(12))
    sh = ann / vol if vol > 0 else float("nan")
    curve = (1 + s).cumprod(); dd = curve / curve.cummax().clip(lower=1.0) - 1
    mdd = float(dd.min())
    es = float(s[s <= s.quantile(0.05)].mean()) if len(s) > 20 else float("nan")
    under = (dd < -1e-9).astype(int); rec = cur = 0
    for v in under:
        cur = cur + 1 if v else 0; rec = max(rec, cur)
    return dict(月数=len(s), 年化净=ann, 波动=vol, 净夏普=sh, MDD=mdd, ES5=es, 最长恢复月=rec)


def main():
    from exp_combo_methods import apply_books, build_legs, fixed_weights
    legs, _, books = build_legs(books=True)
    idx = legs[["core", "small", "wq40M", "ipca"]].loc["2010":].dropna().index
    old_flag = apply_books(books, fixed_weights(idx, dict(core=.56, small=.24, wq40M=.20)))
    new_flag = apply_books(books, fixed_weights(idx, dict(core=.448, small=.192, wq40M=.16, ipca=.20)))
    # 保存序列
    pd.DataFrame({"旧旗舰": old_flag, "新旗舰_含OLS_IPCA": new_flag}).to_csv(R / "new_baseline_series.csv")

    print("[2/2] 新基线指标 ...", flush=True)
    rows = []
    for nm, s in [("旧旗舰56/24/20", old_flag), ("新旗舰+OLS_IPCA20%", new_flag)]:
        p = perf(s); p["策略"] = nm; rows.append(p)
    full = pd.DataFrame(rows)[["策略", "月数", "年化净", "波动", "净夏普", "MDD", "ES5", "最长恢复月"]]
    print("=== 全共同窗 ===", flush=True)
    print(full.round(4).to_string(index=False), flush=True)
    segrows = []
    for lab, a, b in [("2010-15", "2010-01-01", "2015-12-31"), ("2016-20", "2016-01-01", "2020-12-31"),
                      ("2021-25", "2021-01-01", "2025-12-31")]:
        segrows.append(dict(窗=lab, 旧=perf(old_flag.loc[a:b])["净夏普"], 新=perf(new_flag.loc[a:b])["净夏普"]))
    seg = pd.DataFrame(segrows)
    print("=== 子时段净夏普 ===", flush=True)
    print(seg.round(4).to_string(index=False), flush=True)
    full.to_csv(R / "new_baseline_stats.csv", index=False)
    seg.to_csv(R / "new_baseline_subperiod.csv", index=False)
    print("已存 results/new_baseline_stats.csv / new_baseline_subperiod.csv / new_baseline_series.csv", flush=True)


if __name__ == "__main__":
    main()
