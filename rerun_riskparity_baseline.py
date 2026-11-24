"""采纳风险平价配比为新基线（用户拍板「你建议采纳那我就采纳」）。

新基线 = 5腿（core/small/wq40Q/neissQ/ipca）滚动逆波动风险平价（iv，主）；ERC 备选（弱段更稳）。
权重只用 <t 数据（trailing 36月波动，每6月重估，热身60月）→ 2015+ 为 OOS。
生成 series + stats（2010+全窗 & 2015+OOS，同窗对比旧固定先验基线）。
复用 combo_legs.csv + exp_combo_methods.rolling_alloc。
用法：py rerun_riskparity_baseline.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from exp_combo_methods import rolling_alloc, sh

R = Path(__file__).resolve().parent / "results"
LEGS5 = ["core", "small", "wq40Q", "neissQ", "ipca"]


def perf(s):
    s = pd.Series(s).dropna()
    curve = (1 + s).cumprod()
    peak = curve.cummax()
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
    return dict(月数=n, 年化净=ann, 波动=vol, 净夏普=sh(s), MDD=mdd, ES5=es5, 最长恢复月=rec)


def main():
    legs_all = pd.read_csv(R / "combo_legs.csv", index_col=0, parse_dates=True)
    l5 = legs_all[LEGS5].loc["2010-01-01":].dropna()
    # 旧固定先验基线（同腿，wq40M）
    old = 0.8 * (0.56 * legs_all["core"] + 0.24 * legs_all["small"] + 0.20 * legs_all["wq40M"]) + 0.2 * legs_all["ipca"]
    old = old.loc["2010-01-01":].dropna()

    Wiv = rolling_alloc(l5, "iv", warmup=60, reest=6)
    Werc = rolling_alloc(l5, "erc", warmup=60, reest=6)
    iv = (l5 * Wiv).sum(axis=1).where(Wiv.notna().all(axis=1))
    erc = (l5 * Werc).sum(axis=1).where(Werc.notna().all(axis=1))

    series = pd.DataFrame({"风险平价iv": iv, "风险平价erc": erc, "旧固定先验": old})
    series.to_csv(R / "riskparity_baseline_series.csv")

    rows = []
    for nm, s in [("风险平价iv(新基线)", iv), ("风险平价erc(备选)", erc), ("旧固定先验", old)]:
        for lab, a, b in [("2010+全窗", "2010-01-01", "2025-12-31"), ("2015+OOS", "2015-01-01", "2025-12-31")]:
            ss = s.loc[a:b].dropna()
            row = dict(策略=nm, 窗=lab); row.update(perf(ss)); rows.append(row)
    stats = pd.DataFrame(rows)
    stats.to_csv(R / "riskparity_baseline_stats.csv", index=False)
    print(stats.round(4).to_string(index=False))
    print("\n已存 riskparity_baseline_series.csv / riskparity_baseline_stats.csv")


if __name__ == "__main__":
    main()