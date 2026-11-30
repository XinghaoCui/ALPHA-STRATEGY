"""最优配比搜索（负责人「各因子最优配比组合出棒棒的策略」）。

各腿按已验证最优频次：B2核心M(overlay) + 小盘隔夜M + WQ40 Q + 净股权融资 Q + OLS+IPCA M。
Q腿按真实持仓逐月结算。网格搜资本权重，净夏普排序+子时段+配对CI vs 新基线。
预登记：主指标净夏普(全样本+近年+弱段三段都报)，放弃条件=弱段恶化或CI含0。
用法：py exp_weight_opt.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from exp_rebalance_freq import sh

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010


def boot_diff(a, b, block=6, B=800, seed=3):
    a = pd.Series(a).dropna(); b = pd.Series(b).dropna()
    idx = a.index.intersection(b.index); a, b = a.loc[idx].values, b.loc[idx].values
    n = len(a)
    if n < block * 2:
        return (np.nan,) * 3
    rng = np.random.default_rng(seed); diffs = []; nb = int(np.ceil(n / block))
    for _ in range(B):
        st = rng.integers(0, n - block + 1, nb)
        ia = np.concatenate([np.arange(s, s + block) for s in st])[:n]
        sa = a[ia].mean() / a[ia].std() * np.sqrt(12) if a[ia].std() > 0 else 0
        sb = b[ia].mean() / b[ia].std() * np.sqrt(12) if b[ia].std() > 0 else 0
        diffs.append(sa - sb)
    return tuple(np.percentile(diffs, [2.5, 50, 97.5]))


def main():
    from exp_combo_methods import apply_books, build_legs, fixed_weights

    legs, _, books = build_legs(books=True)
    names = ["core", "small", "wq40Q", "neissQ", "ipca"]
    dates = legs[names + ["wq40M"]].loc["2010-01-01":].dropna().index

    def portfolio(weights):
        return apply_books(books, fixed_weights(dates, weights))

    base = portfolio(dict(core=.448, small=.192, wq40M=.16, ipca=.20))

    print("[2/3] 网格搜配比 ...", flush=True)
    rows = []
    # 网格：core 0.4-0.65, small 0.1-0.3, wq40Q 0-0.25, neissQ 0-0.15, ipca 0.1-0.3
    for wc in [0.45, 0.55, 0.65]:
        for ws in [0.15, 0.25]:
            for ww in [0.0, 0.15, 0.25]:
                for wn in [0.0, 0.10]:
                    for wi in [0.15, 0.25]:
                        tot = wc + ws + ww + wn + wi
                        if abs(tot - 1.0) > 1e-6:
                            continue
                        s = portfolio(dict(zip(names, (wc, ws, ww, wn, wi))))
                        rows.append(dict(core=wc, small=ws, wq40Q=ww, neissQ=wn, ipca=wi,
                                         全样本=sh(s), 近年=sh(s.loc["2021-01-01":]), 弱段=sh(s.loc["2016-01-01":"2020-12-31"])))
    grid = pd.DataFrame(rows).sort_values("全样本", ascending=False)
    grid.to_csv(R / "exp_weight_grid.csv", index=False)
    print("Top10 全样本：", flush=True)
    print(grid.head(10).round(4).to_string(index=False), flush=True)

    print("[3/3] 最优 vs 新基线 CI ...", flush=True)
    best = grid.iloc[0]
    s_best = portfolio(best[names].to_dict())
    lo, med, hi = boot_diff(s_best, base)
    print(f"最优配比 {best[['core','small','wq40Q','neissQ','ipca']].to_dict()}", flush=True)
    print(f"全样本 {sh(s_best):.4f} vs 新基线 {sh(base):.4f}，ΔCI[{lo:.3f},{hi:.3f}]", flush=True)
    print(f"近年 {sh(s_best.loc['2021-01-01':]):.4f} / 弱段 {sh(s_best.loc['2016-01-01':'2020-12-31']):.4f}", flush=True)
    pd.Series(dict(全样本=sh(s_best), 基线=sh(base), CI_lo=lo, CI_hi=hi,
                   近年=sh(s_best.loc["2021-01-01":]), 弱段=sh(s_best.loc["2016-01-01":"2020-12-31"]))).to_csv(R / "exp_weight_best.csv")
    print("已存 results/exp_weight_grid.csv / exp_weight_best.csv", flush=True)


if __name__ == "__main__":
    main()
