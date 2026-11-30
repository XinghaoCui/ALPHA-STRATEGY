"""采纳风险平价配比为新基线（用户拍板「你建议采纳那我就采纳」）。

新基线 = 5腿（core/small/wq40Q/neissQ/ipca）滚动逆波动风险平价（iv，主）；ERC 备选（弱段更稳）。
权重只用 <t 数据（trailing 36月波动，每6月重估，热身60月）→ 2015+ 为 OOS。
生成 series + stats（2010+全窗 & 2015+OOS，同窗对比原先验配权_统一账本基线）。
复用 combo_legs.csv + exp_combo_methods.rolling_alloc。
用法：py rerun_riskparity_baseline.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from exp_combo_methods import rolling_alloc, sh, build_legs, apply_books, fixed_weights

R = Path(__file__).resolve().parent / "results"
LEGS5 = ["core", "small", "wq40Q", "neissQ", "ipca"]


def perf(s):
    s = pd.Series(s).dropna()
    curve = (1 + s).cumprod()
    peak = curve.cummax().clip(lower=1.0)
    mdd = float((curve / peak - 1).min())
    n = len(s)
    ann = float((curve.iloc[-1]) ** (12 / n) - 1)
    vol = float(s.std() * np.sqrt(12))
    es5 = float(s[s <= s.quantile(0.05)].mean())
    # 最长恢复月
    rec = 0; cur = 0
    for v in (curve / peak - 1):
        cur = cur + 1 if v < 0 else 0
        rec = max(rec, cur)
    return dict(开始月=s.index.min(), 结束月=s.index.max(), 月数=n, 年化净=ann, 波动=vol, 净夏普=sh(s), MDD=mdd, ES5=es5, 最长恢复月=rec)


def main():
    legs_all, _, books = build_legs(books=True)
    l5 = legs_all[LEGS5].loc["2010-01-01":].dropna()
    # 原先验配权_统一账本基线（同腿，wq40M）
    old = apply_books(books, fixed_weights(l5.index, {"core": .448, "small": .192, "wq40M": .16, "ipca": .2}))
    old = old.loc["2010-01-01":].dropna()

    Wiv = rolling_alloc(l5, "iv", warmup=60, reest=6)
    Werc = rolling_alloc(l5, "erc", warmup=60, reest=6)
    iv = apply_books(books, Wiv)
    erc = apply_books(books, Werc)

    series = pd.DataFrame({"风险平价iv": iv, "风险平价erc": erc, "原先验配权_统一账本": old})
    series.to_csv(R / "riskparity_baseline_series.csv")

    common = series.dropna().index
    if common.empty:
        raise ValueError("风险平价与原先验配权没有共同评价月份")
    rows = []
    for nm, s in [("风险平价iv(新基线)", iv), ("风险平价erc(备选)", erc), ("原先验配权_统一账本", old)]:
        row = dict(策略=nm, 窗="热身后共同评估窗")
        row.update(perf(s.loc[common]))
        rows.append(row)
    stats = pd.DataFrame(rows)
    stats.to_csv(R / "riskparity_baseline_stats.csv", index=False)
    print(stats.round(4).to_string(index=False))
    print("\n已存 riskparity_baseline_series.csv / riskparity_baseline_stats.csv")


if __name__ == "__main__":
    main()
