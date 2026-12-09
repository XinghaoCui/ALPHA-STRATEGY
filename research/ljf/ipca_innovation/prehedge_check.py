"""冻结协议之前的设计检查：只用 t <= 2009-11-30 的数据（即 Γ_B 的估计样本内）。

目的：确认“IPCA 条件 beta”在 2010 年以前确实随时间变化、接线正确，而不是一条直线。
不读取、不计算任何 2010 年以后的 IPCA 量。输出只打印到日志 logs/prehedge_check.log。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lib import (SPECS, B_CUTOFF, load_z, fit, month_blocks, factor_returns, ff_monthly, ff_daily,
                 core_holdings, mech, portfolio_exposure, daily_ls_buyhold, realized_beta)


def main():
    z = load_z()
    z = z[z["t"] <= B_CUTOFF]                       # 只看 2010 年以前
    zest = z[z["has_ret"]]
    F = ff_monthly()
    L, S, C = core_holdings()
    cols_d = mech("close").columns.to_numpy()
    ret = mech("ret"); rebal = mech("rebal")
    months = [t for t in rebal if t <= B_CUTOFF and t in L]
    # 0) 接线核对：用持仓 + 日收益重算的月度多空 = core_gross_unhedged
    ref = pd.read_csv("/path/to/quant_lab/class/work_legacy/results/new_baseline_components.csv",
                      index_col=0, parse_dates=True)
    dls = daily_ls_buyhold(L, S, months, ret, rebal)
    # 月度买入持有 = 两腿月复合收益之差，不等于日差的复利；这里按腿复合核对
    print("持仓月数", len(months), "；日序列月数", len(dls))
    real = realized_beta(dls, ff_daily())
    for spec in ["a", "c", "cb"]:
        cols = SPECS[spec]
        G, _ = fit(zest, cols, 5)
        Fz, cond = factor_returns(G, month_blocks(zest, cols))
        mk = F["mktrf"].reindex(Fz.index)
        bmap = Fz.apply(lambda f: np.cov(f, mk)[0, 1]) / mk.var()
        E, cov = portfolio_exposure(G, z, cols, L, S, months, cols_d)
        beta_ipca = E @ bmap.values
        roll = ref["core_beta"]
        df = pd.concat([beta_ipca.rename("ipca"), roll.rename("roll"), real.rename("real")], axis=1).dropna()
        print(f"\n=== 设定 {spec}，K=5，Γ_B（{zest['t'].nunique()} 月）；cond 最大 {cond:.1f}")
        print("市场映射 b_k:", bmap.round(3).to_dict())
        print("持仓覆盖率 均值/最小:", cov.mean().round(4).to_dict(), cov.min().round(4).to_dict())
        print(f"IPCA beta 全部月份 {beta_ipca.index[0].date()}..{beta_ipca.index[-1].date()}："
              f"均值 {beta_ipca.mean():.3f} 标准差 {beta_ipca.std():.3f} 最小 {beta_ipca.min():.3f} 最大 {beta_ipca.max():.3f}")
        print(f"与滚动 beta 共同月份 {len(df)}：相关 ipca~roll {df.ipca.corr(df.roll):.3f}；"
              f"与下月实现 beta 相关 ipca {df.ipca.corr(df.real):.3f} / roll {df.roll.corr(df.real):.3f}")
        print("实现 beta 均值/标准差", round(df.real.mean(), 3), round(df.real.std(), 3))
        print(df.loc["2008-06":"2009-06"].round(2).T.to_string())


if __name__ == "__main__":
    main()


def extra():
    """补充检查（仍只用 2010 年以前）：月度与日度、Dimson 修正下的实现 beta 水平。"""
    import statsmodels.api as sm
    F = ff_monthly(); ffd = ff_daily()
    ref = pd.read_csv("/path/to/quant_lab/class/work_legacy/results/new_baseline_components.csv",
                      index_col=0, parse_dates=True).loc[:B_CUTOFF]
    y = ref["core_gross_unhedged"].dropna(); x = F["mktrf"].reindex(y.index)
    for a, b in [("2001-01", "2009-11"), ("2004-01", "2009-11")]:
        yy, xx = y.loc[a:b], x.loc[a:b]
        r = sm.OLS(yy, sm.add_constant(xx)).fit()
        print(f"月度静态 beta {a}..{b}: {r.params.iloc[1]:.3f}（N={len(yy)}）")
    print("滚动 beta 均值 2004-01..2009-11:", round(ref["core_beta"].loc["2004-01":].mean(), 3))
    L, S, C = core_holdings(); ret = mech("ret"); rebal = mech("rebal")
    months = [t for t in rebal if t <= B_CUTOFF and t in L]
    dls = daily_ls_buyhold(L, S, months, ret, rebal)
    allx = pd.concat(dls.values()).sort_index()
    m = ffd["mktrf"]
    X = pd.concat([m, m.shift(1), m.shift(2)], axis=1, keys=["m0", "m1", "m2"]).reindex(allx.index)
    r = sm.OLS(allx, sm.add_constant(X)).fit()
    print("日度合并回归（2001-07..2009-12）系数 m0/m1/m2:", r.params.round(3).to_dict(),
          "；Dimson 和(0+1):", round(r.params["m0"] + r.params["m1"], 3), "(0+1+2):",
          round(r.params[["m0", "m1", "m2"]].sum(), 3))


if __name__ == "__main__":
    extra()
