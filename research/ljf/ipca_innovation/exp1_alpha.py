"""实验 1 第 2 步：各 IPCA 设定下 UMD、动量组合与整体策略的 alpha。

时间序列 alpha：r_p 对 K 个 IPCA 因子做 OLS，NW 滞后 4（主）与 3（KMP 表 5 用 3），alpha 年化 = 月 × 12。
条件 alpha（只对能拿到持仓的组合）：mean(r_p,t+1 − b_t' f_t+1)，b_t = w_t' Z_t Γ，NW 滞后 4 的 t。
  这是 KMP 意义上“扣掉随时间变化的风险暴露后剩下多少”的直接度量；时间序列 alpha 只用不变的平均暴露。

序列：
  UMD                FF 动量因子（市值加权，30/70 分组），(t, t+1] 复利
  mom_q5q1           面板内按 12-1 动量五分位等权多空（KMP 表 2 的口径，便于和原文对照）
  core_gross_unhedged 同学动量组合毛多空（未对冲、未缩放、未扣成本）——检验 alpha 的干净对象
  core_net           同学动量组合净收益（对冲 + 目标波动率 + 10bp）
  total_new          整体策略（只有 2010+）

输出：alpha_all.csv、alpha_key.csv、cond_alpha.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from lib import OUT, SPECS, COMPONENTS, load_z, ff_monthly, core_holdings, mech, portfolio_exposure, nw

KS = [3, 4, 5, 6]
SER = ["UMD", "mom_q5q1", "core_gross_unhedged", "core_net", "total_new"]


def gamma(spec, ver, K):
    g = pd.read_csv(OUT / "gamma_long.csv")
    g = g[(g.spec == spec) & (g.ver == ver) & (g.K == K)]
    return g.pivot(index="char", columns="factor", values="gamma").loc[SPECS[spec], [f"F{k+1}" for k in range(K)]].values


def mom_quintile(z):
    out, W = {}, {}
    for t, g in z[z["has_ret"]].groupby("t", sort=True):
        q = pd.qcut(g["mom"].rank(method="first"), 5, labels=False).to_numpy()
        out[t] = g["ret"].to_numpy()[q == 4].mean() - g["ret"].to_numpy()[q == 0].mean()
        W[t] = (g["permno"].to_numpy()[q == 4], g["permno"].to_numpy()[q == 0])
    return pd.Series(out), W


def exposure_from_permnos(G, z, cols, W):
    rows = {}
    for t, g in z.groupby("t", sort=True):
        if t not in W:
            continue
        pos = pd.Series(np.arange(len(g)), index=g["permno"].to_numpy())
        Z = g[cols].to_numpy(float)
        L = pos.reindex(W[t][0]).dropna().astype(int).to_numpy(); S = pos.reindex(W[t][1]).dropna().astype(int).to_numpy()
        rows[t] = Z[L].mean(0) @ G - Z[S].mean(0) @ G
    E = pd.DataFrame(rows).T
    E.columns = [f"F{k+1}" for k in range(G.shape[1])]
    return E


def main():
    ref = pd.read_csv(COMPONENTS, index_col=0, parse_dates=True)
    F = ff_monthly()
    z = load_z()
    mq, Wq = mom_quintile(z)
    S = pd.DataFrame({"UMD": F["umd"], "mom_q5q1": mq, "core_gross_unhedged": ref["core_gross_unhedged"],
                      "core_net": ref["core_net"], "total_new": ref["total_new"]})
    S = S.loc["2001-06-01":"2025-11-30"]
    S.to_csv(OUT / "exp1_series.csv")
    rows = []
    for spec in SPECS:
        for ver in ["A", "B"]:
            Fac = pd.read_csv(OUT / f"factors_{spec}_{ver}.csv", index_col=0, parse_dates=True)
            for K in KS:
                X = Fac[[f"K{K}_F{k+1}" for k in range(K)]]
                for s in SER:
                    y = S[s].dropna()
                    for win, yy in [("2010+", y.loc["2010-01-01":]), ("全期", y)]:
                        if win == "全期" and s == "total_new":
                            continue
                        for lag in [4, 3]:
                            r = nw(yy, X.reindex(yy.index), lag)
                            rows.append(dict(spec=spec, ver=ver, K=K, 序列=s, 窗口=win, NW滞后=lag, N月=int(r.nobs),
                                             起=yy.index.min().strftime("%Y-%m"), 均值年化=yy.mean() * 1200,
                                             alpha年化=r.params["const"] * 1200, t=r.tvalues["const"], R2=r.rsquared,
                                             B样本内=(ver == "B" and win == "全期")))
    A = pd.DataFrame(rows)
    A.to_csv(OUT / "alpha_all.csv", index=False)
    # FF6 参照
    ff = []
    for s in SER:
        y = S[s].dropna()
        for win, yy in [("2010+", y.loc["2010-01-01":]), ("全期", y)]:
            if s == "UMD":
                X = F[["mktrf", "smb", "hml", "rmw", "cma"]]
            else:
                X = F[["mktrf", "smb", "hml", "rmw", "cma", "umd"]]
            r = nw(yy, X.reindex(yy.index), 4)
            ff.append(dict(序列=s, 窗口=win, 模型="FF5" if s == "UMD" else "FF6", N月=int(r.nobs),
                           均值年化=yy.mean() * 1200, alpha年化=r.params["const"] * 1200, t=r.tvalues["const"]))
    pd.DataFrame(ff).to_csv(OUT / "alpha_ff_reference.csv", index=False)

    # 条件 alpha
    L, Sh, _ = core_holdings()
    cols_d = mech("close").columns.to_numpy()
    months = sorted(set(L) & set(z["t"].unique()))
    crow = []
    for spec in SPECS:
        cols = SPECS[spec]
        for ver in ["A", "B"]:
            Fac = pd.read_csv(OUT / f"factors_{spec}_{ver}.csv", index_col=0, parse_dates=True)
            for K in KS:
                G = gamma(spec, ver, K)
                f = Fac[[f"K{K}_F{k+1}" for k in range(K)]].copy(); f.columns = [f"F{k+1}" for k in range(K)]
                Ec, _ = portfolio_exposure(G, z, cols, L, Sh, months, cols_d)
                Eq = exposure_from_permnos(G, z, cols, Wq)
                for s, E in [("core_gross_unhedged", Ec), ("mom_q5q1", Eq)]:
                    y = S[s].dropna()
                    fit_part = (E * f.reindex(E.index)).sum(1).reindex(y.index)
                    resid = (y - fit_part).dropna()
                    for win, rr in [("2010+", resid.loc["2010-01-01":]), ("全期", resid)]:
                        r = nw(rr, None, 4)
                        yy = y.reindex(rr.index)
                        crow.append(dict(spec=spec, ver=ver, K=K, 序列=s, 窗口=win, N月=len(rr), 均值年化=yy.mean() * 1200,
                                         条件alpha年化=r.params.iloc[0] * 1200, t=r.tvalues.iloc[0],
                                         风险部分年化=fit_part.reindex(rr.index).mean() * 1200,
                                         B样本内=(ver == "B" and win == "全期")))
        print("条件 alpha", spec, "完成", flush=True)
    pd.DataFrame(crow).to_csv(OUT / "cond_alpha.csv", index=False)

    key = A[(A.NW滞后 == 4)].pivot_table(index=["窗口", "ver", "K", "序列"], columns="spec",
                                          values=["alpha年化", "t"]).round(2)
    key.to_csv(OUT / "alpha_key.csv")
    print(key.loc[("2010+", "A")].to_string())


if __name__ == "__main__":
    main()
