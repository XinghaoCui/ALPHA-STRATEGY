"""保持夏普提高年化收益：目标波动杠杆 overlay（负责人「保持夏普同时提高年化收益」）。

原理：夏普=收益/波动。杠杆同比例放大收益与波动→夏普不变、收益升；代价＝绝对回撤同比例放大。
风险平价新基线波动仅2.64%/收益5.32%（极保守），有放大空间。
对风险平价组合施加【组合级 target-vol overlay】：w_t=min(target/σ̂_t, cap)，σ̂=trailing126月波动(≤t)。
扣融资成本 (w−1)·rf（借入部分）。测不同目标波动(6/8/10/12%)×帽(2/3)的 收益/夏普/MDD/ES5 权衡。
注意：core 腿已含自身 target-vol，组合级 overlay 是【额外】杠杆（嵌套），帽控制总杠杆。
另一路径＝加真 alpha（提高收益不比例增风险），需新数据/因子（WRDS）。
用法：py exp_return_boost.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / "results"
RF = 0.03   # 年化融资成本


def perf(s):
    s = pd.Series(s).dropna()
    curve = (1 + s).cumprod(); peak = curve.cummax().clip(lower=1.0)
    n = len(s)
    ann = float(curve.iloc[-1] ** (12 / n) - 1)
    vol = float(s.std() * np.sqrt(12))
    sharpe = float(s.mean() / s.std() * np.sqrt(12)) if s.std() > 0 else np.nan
    exc = s - RF / 12
    exc_sharpe = float(exc.mean() / exc.std() * np.sqrt(12)) if exc.std() > 0 else np.nan
    mdd = float((curve / peak - 1).min())
    es5 = float(s[s <= s.quantile(0.05)].mean())
    return dict(年化净=ann, 波动=vol, 净夏普=sharpe, 超额夏普=exc_sharpe, MDD=mdd, ES5=es5)


def main():
    from exp_combo_methods import apply_books, build_legs, rolling_alloc
    legs_all, _, books = build_legs(books=True)
    names = ["core", "small", "wq40Q", "neissQ", "ipca"]
    legs = legs_all.loc["2010":, names].dropna()
    weights = rolling_alloc(legs, "iv").dropna()
    s = apply_books(books, weights)
    rows = [dict(方案="无杠杆(基线)", 类型="—", **perf(s))]
    # 恒定杠杆（干净，无波动择时）：return=k*s-(k-1)*rf
    for k in [1.5, 2.0, 3.0, 4.0]:
        lev = apply_books(books, k * weights) - (k - 1) * (RF / 12)
        row = dict(方案=f"恒定杠杆{k:.1f}x", 类型="恒定")
        row.update(perf(lev)); row["平均杠杆"] = k
        rows.append(row)
    # 组合级 target-vol（波动择时，有噪声）
    vol_m = s.rolling(12, min_periods=6).std()
    for target in [0.06, 0.08, 0.10]:
        for cap in [2.0, 3.0]:
            w = (target / (vol_m * np.sqrt(12))).clip(upper=cap).shift(2)
            scaled = weights.mul(w, axis=0).dropna()
            lev_ret = apply_books(books, scaled) - (w.reindex(scaled.index) - 1).clip(lower=0) * (RF / 12)
            row = dict(方案=f"target{int(target*100)}%帽{cap:.0f}", 类型="target-vol")
            row.update(perf(lev_ret)); row["平均杠杆"] = float(w.mean())
            rows.append(row)
    tbl = pd.DataFrame(rows)
    tbl.to_csv(R / "exp_return_boost.csv", index=False)
    print(tbl.round(4).to_string(index=False))
    print("\n已存 exp_return_boost.csv")


if __name__ == "__main__":
    main()
