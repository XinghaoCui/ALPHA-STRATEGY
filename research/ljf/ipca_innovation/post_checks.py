"""看到结果后补的三项检查（不属于实验 2 协议）。

1. 52 周新高是“风险因子”还是“直接张成”：动量组合毛多空、UMD、mom_q5q1 对 (a) 的 5 个 IPCA 因子
   再加一个普通 52 周新高十分位等权多空（面板内，信号缺失不参与）回归，看 alpha 是否同样消失。
2. 实验 2 的水平偏差按因子拆开：2010+ 平均暴露 E_k × (c_k[2010+] − c_k[2009 前])。
3. 持仓接线：用持仓 + 日收益按两腿月复合重算毛多空，与 CSV 的 core_gross_unhedged 比较。
输出：post_checks.txt
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lib import (OUT, SPECS, B_CUTOFF, COMPONENTS, load_z, fit, month_blocks, factor_returns, ff_monthly,
                 core_holdings, mech, portfolio_exposure, nw)


def main():
    out = []
    S = pd.read_csv(OUT / "exp1_series.csv", index_col=0, parse_dates=True)
    z = load_z(); zr = z[z["has_ret"]]
    h = {}
    for t, g in zr.groupby("t", sort=True):
        g = g[~g["miss_high52w"]]
        q = pd.qcut(g["high52w"].rank(method="first"), 10, labels=False).to_numpy()
        h[t] = g["ret"].to_numpy()[q == 9].mean() - g["ret"].to_numpy()[q == 0].mean()
    h = pd.Series(h, name="h52_ls")
    Fa = pd.read_csv(OUT / "factors_a_A.csv", index_col=0, parse_dates=True)[[f"K5_F{k}" for k in range(1, 6)]]
    out.append("1) (a) K=5 版本 A 因子 + 普通 52 周新高十分位多空（2010+ / 全期），alpha 年化% (t)")
    for s in ["core_gross_unhedged", "UMD", "mom_q5q1", "core_net"]:
        for win in ["2010-01-01", "2001-01-01"]:
            y = S[s].dropna().loc[win:]
            r0 = nw(y, Fa.reindex(y.index), 4)
            X = pd.concat([Fa, h], axis=1).reindex(y.index)
            r1 = nw(y, X, 4)
            out.append(f"   {s:20s} {win[:4]}+: 仅(a) {r0.params['const']*1200:6.2f} ({r0.tvalues['const']:5.2f}) → "
                       f"+52周新高多空 {r1.params['const']*1200:6.2f} ({r1.tvalues['const']:5.2f})，"
                       f"新高多空系数 {r1.params['h52_ls']:.2f} (t {r1.tvalues['h52_ls']:.1f})")
    out.append(f"   52 周新高多空本身 2010+ 均值 {h.loc['2010-01-01':].mean()*1200:.2f}%/年")

    # 2) 水平偏差拆解
    F = ff_monthly(); zest = z[z["has_ret"]]; cols = SPECS["cb"]
    G, _ = fit(zest[zest["t"] <= B_CUTOFF], cols, 5)
    Fall, _ = factor_returns(G, month_blocks(zest, cols))
    L, Sh, _ = core_holdings(); cols_d = mech("close").columns.to_numpy()
    ref = pd.read_csv(COMPONENTS, index_col=0, parse_dates=True)
    idx = ref["core_net"].dropna().index
    E, _ = portfolio_exposure(G, z, cols, L, Sh, list(idx), cols_d)
    cs = {}
    for lab, a, b in [("pre", None, B_CUTOFF), ("post", "2010-01-01", None)]:
        f = Fall.loc[a:b]; mk = F["mktrf"].reindex(f.index)
        cs[lab] = f.apply(lambda s: np.cov(s, mk)[0, 1]) / mk.var()
    Em = E.loc["2010-01-01":].mean()
    contrib = Em * (cs["post"] - cs["pre"])
    out.append("2) 2010+ IPCA beta 水平变化按因子拆解：平均暴露 E_k，Δc_k，贡献 E_k×Δc_k")
    for k in E.columns:
        out.append(f"   {k}: E={Em[k]:+.3f}  c_pre={cs['pre'][k]:+.3f}  c_post={cs['post'][k]:+.3f}  贡献={contrib[k]:+.3f}")
    out.append(f"   合计 {contrib.sum():+.3f}")

    # 3) 持仓接线
    ret = mech("ret"); rebal = list(mech("rebal")); rv = ret.to_numpy(np.float64)
    rpos = {t: ret.index.get_loc(t) for t in rebal}
    rec = {}
    for t in idx:
        k = rebal.index(t); a, b = rpos[t] + 1, rpos[rebal[k + 1]] + 1
        legs = [np.nanmean(np.nanprod(1.0 + rv[a:b][:, ix], axis=0) - 1.0) for ix, _ in (L[t], Sh[t])]
        rec[t] = legs[0] - legs[1]
    rec = pd.Series(rec)
    out.append(f"3) 持仓 + 日收益重算毛多空 vs CSV core_gross_unhedged：{len(rec)} 月，最大差 "
               f"{(rec - ref['core_gross_unhedged'].reindex(rec.index)).abs().max():.2e}")
    txt = "\n".join(out); print(txt)
    (OUT / "post_checks.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
