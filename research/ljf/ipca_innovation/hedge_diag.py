"""实验 2 事后诊断（看到结果之后写的，不属于协议，不改变判定）：为什么 IPCA 对冲后剩余 beta 反而变大。

1. 各 beta 估计与“月度真实 beta”的水平比较：用 2010+ 月度毛多空对 mktrf 的静态回归作为参照。
2. 偏差来自 Γ（暴露）还是映射 c：把 Γ_B 的暴露换成 2010+ 才估得出的映射 c（有前视，仅诊断）。
3. 现实成本口径的核对：现状序列应与 capacity 的 1000 万美元净收益逐月相同。
输出：hedge_diag.txt
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from lib import (OUT, SPECS, B_CUTOFF, COMPONENTS, load_z, fit, month_blocks, factor_returns, ff_monthly,
                 core_holdings, mech, portfolio_exposure)


def main():
    out = []
    M = pd.read_csv(OUT / "hedge_monthly.csv", index_col=0, parse_dates=True)
    ref = pd.read_csv(COMPONENTS, index_col=0, parse_dates=True)
    F = ff_monthly()
    y = ref["core_gross_unhedged"].loc["2010-01-01":].dropna(); x = F["mktrf"].reindex(y.index)
    r = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    out.append(f"2010+ 月度毛多空对 mktrf 静态 beta = {r.params.iloc[1]:.3f}（t {r.tvalues.iloc[1]:.2f}）")
    for c in ["beta|现状(滚动36月)", "beta|IPCA(主)", "beta|平均(稳健)", "real_beta_dimson", "real_beta_daily"]:
        out.append(f"  {c} 2010+ 均值 {M[c].loc['2010-01-01':].mean():.3f}，标准差 {M[c].loc['2010-01-01':].std():.3f}")
    # 2. 映射 c 用 2010+ 数据（前视，仅诊断）
    z = load_z(); zest = z[z["has_ret"]]
    cols = SPECS["cb"]
    G, _ = fit(zest[zest["t"] <= B_CUTOFF], cols, 5)
    Fall, _ = factor_returns(G, month_blocks(zest, cols))
    L, S, _ = core_holdings(); cols_d = mech("close").columns.to_numpy()
    E, _ = portfolio_exposure(G, z, cols, L, S, list(M.index), cols_d)
    for lab, a, b in [("2009-12 前（协议用）", None, B_CUTOFF), ("2010+（前视）", "2010-01-01", None)]:
        f = Fall.loc[a:b]; mk = F["mktrf"].reindex(f.index)
        c = f.apply(lambda s: np.cov(s, mk)[0, 1]) / mk.var()
        bb = (E @ c.values).loc["2010-01-01":]
        out.append(f"映射 c 用 {lab}：c = {c.round(3).to_dict()}；2010+ IPCA beta 均值 {bb.mean():.3f}")
        out.append(f"   F1 因子与 mktrf 的相关 {f['F1'].corr(mk):.3f}")
    out.append(f"组合在 F1 上的暴露 2001–2009 均值 {E['F1'].loc[:B_CUTOFF].mean():.3f}，2010+ 均值 {E['F1'].loc['2010-01-01':].mean():.3f}")
    # 3. 现实成本核对
    net10m = pd.read_csv("/path/to/quant_lab/class/analysis/capacity/cap_net_10m_monthly.csv",
                         index_col=0, parse_dates=True)["core_ew|主口径Y=0.5|1e7"].reindex(M.index)
    out.append(f"现实口径现状序列 vs capacity 1000 万净收益 最大差 {(M['net_real|现状(滚动36月)'] - net10m).abs().max():.2e}")
    out.append(f"股票成本年化：10bp 口径 {M['stock_cost_10bp'].loc['2010-01-01':].mean()*1200:.2f}%，"
               f"现实口径 {M['stock_cost_real'].loc['2010-01-01':].mean()*1200:.2f}%；期货成本年化 现状 "
               f"{M['fut_cost|现状(滚动36月)'].loc['2010-01-01':].mean()*1200:.3f}% / IPCA "
               f"{M['fut_cost|IPCA(主)'].loc['2010-01-01':].mean()*1200:.3f}%")
    txt = "\n".join(out)
    print(txt)
    (OUT / "hedge_diag.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
