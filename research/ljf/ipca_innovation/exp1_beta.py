"""实验 1 第 3 步：过去收益类信号能否预测下个月的 beta（仿 KMP 第 2 节表 1 与第 5.2 节表 6）。

三部分：
 (1) 个股层面（KMP 表 1 的复刻）：每只股票在持有月 (t, t+1] 内的实现市场 beta（日度，Dimson 1 阶，
     对 1/99 分位截尾）对 t 时的特征回归。特征按 KMP 做截面秩变换到 [-0.5, 0.5]，所以系数 = 从最低到最高
     的 beta 变化。标准误按月份与股票双向聚类。设定 cb 的 24 个特征全部进入（KMP 也是全部特征一起放）。
 (2) 组合层面：按每个信号逐月分十组（等权，面板内股票，信号缺失的股票不参与排序），报告
       预测：b_d,t = mean(Z_t,d) Γ（K=5 维 IPCA 暴露）及映射到市场的 beta = b·c；
       实现：持有月内十分组买入持有日超额收益的 Dimson 市场 beta，以及对日度 IPCA 因子的多元回归 beta。
     注意：只看预测值是循环的——信号本身就在 Z 里，b_d 必然随信号单调变化。真正的证据是实现值。
 (3) 预测是否无偏：实现 beta 对预测 beta 的合并回归（十组 × 月），斜率接近 1 说明 IPCA 的 beta 预测无偏（KMP 表 6）。

主设定：c（含我们的信号，不含市场 beta 特征）与 cb，K=5，Γ 用版本 B（2010+ 为样本外）和版本 A。
输出：beta_stock_panel.csv、beta_deciles.csv、beta_decile_spread.csv、beta_pooled.csv、fig_beta_deciles.png
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import statsmodels.api as sm

from lib import OUT, CACHE, SPECS, B_CUTOFF, load_z, ff_monthly, ff_daily, mech, month_blocks, factor_returns

SIGNALS = ["mom", "int_mom", "lt_rev", "rev", "high52w", "intra_mom", "on_mom", "mkt_beta", "core_comp"]
T0 = time.time()


def log(m):
    print(f"[{time.time()-T0:5.0f}s] {m}", flush=True)


def gamma(spec, ver, K=5):
    g = pd.read_csv(OUT / "gamma_long.csv")
    g = g[(g.spec == spec) & (g.ver == ver) & (g.K == K)]
    return g.pivot(index="char", columns="factor", values="gamma").loc[SPECS[spec], [f"F{k+1}" for k in range(K)]].values


def masked_ols(Y, X, min_obs):
    """逐列 OLS，Y: T×N（NaN 掩码），X: T×P（无 NaN）。返回 N×P。"""
    M = np.isfinite(Y).astype(float); Y0 = np.where(M > 0, Y, 0.0)
    XtX = np.einsum("tk,tn,tl->nkl", X, M, X) + 1e-10 * np.eye(X.shape[1])
    XtY = np.einsum("tk,tn,tn->nk", X, M, Y0)
    out = np.full((Y.shape[1], X.shape[1]), np.nan)
    ok = M.sum(0) >= min_obs
    if ok.any():
        out[ok] = np.linalg.solve(XtX[ok], XtY[ok][..., None])[..., 0]
    return out


def main():
    z = load_z()
    raw = pd.read_parquet(CACHE / "rawpanel.parquet")
    raw["t"] = pd.to_datetime(raw["t"])
    raw = raw.sort_values(["t", "permno"]).reset_index(drop=True)
    assert (raw[["permno", "t"]].to_numpy() == z[["permno", "t"]].to_numpy()).all()
    # 动量组合的复合信号（同学 compB2，mech_cache）
    comp = mech("compB2"); cols_d = mech("close").columns
    tpos = {t: i for i, t in enumerate(comp.index)}; cpos = {p: i for i, p in enumerate(cols_d)}
    raw["core_comp"] = comp.values[z["t"].map(tpos).to_numpy(), z["permno"].map(cpos).to_numpy()]
    for s in SIGNALS:
        raw[f"miss_{s}"] = z[f"miss_{s}"].to_numpy() if f"miss_{s}" in z else raw[s].isna().to_numpy()
    ret = mech("ret"); rebal = list(mech("rebal"))
    ffd = ff_daily(); F = ff_monthly()
    rv = ret.to_numpy(np.float64); didx = ret.index
    rf_d = ffd["rf"].reindex(didx).to_numpy(); mk_d = ffd["mktrf"].reindex(didx).to_numpy()
    mk_l = ffd["mktrf"].shift(1).reindex(didx).to_numpy()
    rpos = {t: didx.get_loc(t) for t in rebal}

    gams = {(sp, v): gamma(sp, v) for sp in ["c", "cb"] for v in ["A", "B"]}
    # 映射 c_k：版本 B 用 2009-11 前的因子月度收益，版本 A 用全部月份
    zest = z[z["has_ret"]]
    cmap = {}
    for (sp, v), G in gams.items():
        Fz, _ = factor_returns(G, month_blocks(zest if v == "A" else zest[zest["t"] <= B_CUTOFF], SPECS[sp]))
        mk = F["mktrf"].reindex(Fz.index)
        cmap[(sp, v)] = (Fz.apply(lambda f: np.cov(f, mk)[0, 1]) / mk.var()).to_numpy()

    stock_rows, dec_rows = [], []
    months = sorted(z["t"].unique())
    rank_cols = [c for c in SPECS["cb"] if c != "const"]
    for j, t in enumerate(months):
        t = pd.Timestamp(t)
        k = rebal.index(t)
        if k + 1 >= len(rebal):
            continue
        a, b = rpos[t] + 1, rpos[rebal[k + 1]] + 1
        g = z[z["t"] == t]; gr = raw[raw["t"] == t]
        ci = g["permno"].map(cpos).to_numpy()
        R = rv[a:b][:, ci] - rf_d[a:b][:, None]               # 日超额收益（缺失为 NaN）
        X = np.column_stack([np.ones(b - a), mk_d[a:b], mk_l[a:b]])
        # (1) 个股实现 beta（Dimson）
        bs = masked_ols(R, X, 15)
        beta_s = bs[:, 1] + bs[:, 2]
        sr = pd.DataFrame({"t": t, "permno": g["permno"].to_numpy(), "real_beta": beta_s})
        rk = gr[rank_cols].rank(pct=True).to_numpy() - 0.5
        for ii, c in enumerate(rank_cols):
            sr[c] = rk[:, ii]
        stock_rows.append(sr)
        # 日度 IPCA 因子收益（各设定/版本），用 t 时特征和持有月日收益
        fd = {}
        for key, G in gams.items():
            Z = g[SPECS[key[0]]].to_numpy(float); ZG = Z @ G
            ff_ = np.full((b - a, G.shape[1]), np.nan)
            for d in range(b - a):
                ok = np.isfinite(R[d])
                A_ = ZG[ok].T @ ZG[ok]
                ff_[d] = np.linalg.solve(A_, ZG[ok].T @ R[d, ok])
            fd[key] = ff_
        # (2) 十分组
        Rn = np.nan_to_num(rv[a:b][:, ci], nan=0.0)
        for s in SIGNALS:
            v = gr[s].to_numpy(); ok = np.isfinite(v) & ~gr[f"miss_{s}"].to_numpy()
            if ok.sum() < 200:
                continue
            q = np.full(len(v), -1)
            q[ok] = pd.qcut(pd.Series(v[ok]).rank(method="first"), 10, labels=False).to_numpy()
            for dd in range(10):
                m = q == dd
                V = np.cumprod(1.0 + Rn[:, m], axis=0).mean(1)
                rd = V / np.concatenate([[1.0], V[:-1]]) - 1.0 - rf_d[a:b]
                okd = np.isfinite(rd) & np.isfinite(X).all(1)
                bm = np.linalg.lstsq(X[okd], rd[okd], rcond=None)[0]
                row = dict(t=t, 信号=s, 组=dd + 1, n=int(m.sum()), real_mkt=bm[1] + bm[2])
                for key, G in gams.items():
                    bp = g[SPECS[key[0]]].to_numpy(float)[m].mean(0) @ G
                    row[f"pred_mkt|{key[0]}{key[1]}"] = float(bp @ cmap[key])
                    Xf = np.column_stack([np.ones(b - a), fd[key]])
                    okf = np.isfinite(rd) & np.isfinite(Xf).all(1)
                    bf = np.linalg.lstsq(Xf[okf], rd[okf], rcond=None)[0][1:]
                    for kk in range(G.shape[1]):
                        row[f"pred_F{kk+1}|{key[0]}{key[1]}"] = bp[kk]
                        row[f"real_F{kk+1}|{key[0]}{key[1]}"] = bf[kk]
                dec_rows.append(row)
        if j % 24 == 0:
            log(f"{t.date()} 完成")
    SP = pd.concat(stock_rows, ignore_index=True)
    D = pd.DataFrame(dec_rows)
    D.to_csv(CACHE / "beta_deciles_monthly.csv", index=False)     # 逐月十分组明细（聚合量，但较大，放缓存）
    log("逐月计算完成")

    # ---- (1) 个股面板回归（KMP 表 1）
    SP = SP.dropna(subset=["real_beta"])
    lo = SP.groupby("t")["real_beta"].transform(lambda x: x.quantile(0.01))
    hi = SP.groupby("t")["real_beta"].transform(lambda x: x.quantile(0.99))
    SP["real_beta"] = SP["real_beta"].clip(lo, hi)
    out = []
    for win, sub in [("全期", SP), ("2010+", SP[SP["t"] >= "2010-01-01"])]:
        gm = pd.factorize(sub["t"])[0]; gf = pd.factorize(sub["permno"])[0]
        Xs = sm.add_constant(sub[rank_cols])
        r = sm.OLS(sub["real_beta"], Xs).fit(cov_type="cluster", cov_kwds={"groups": np.column_stack([gm, gf])})
        for c in ["const"] + rank_cols:
            out.append(dict(窗口=win, 特征=c, 系数=r.params[c], t=r.tvalues[c], N=int(r.nobs), R2=r.rsquared))
        # 单变量（只放信号本身 + 常数）
        for c in ["mom", "int_mom", "lt_rev", "rev", "high52w", "intra_mom", "on_mom"]:
            r1 = sm.OLS(sub["real_beta"], sm.add_constant(sub[[c]])).fit(
                cov_type="cluster", cov_kwds={"groups": np.column_stack([gm, gf])})
            out.append(dict(窗口=win, 特征=f"单变量:{c}", 系数=r1.params[c], t=r1.tvalues[c], N=int(r1.nobs), R2=r1.rsquared))
    pd.DataFrame(out).to_csv(OUT / "beta_stock_panel.csv", index=False)
    log("个股面板回归完成")

    # ---- (2) 十分组平均 + D10−D1
    vcols = [c for c in D.columns if c.startswith(("pred_", "real_"))]
    rows, spr = [], []
    for win, sub in [("全期", D), ("2010+", D[D["t"] >= "2010-01-01"])]:
        mtab = sub.groupby(["信号", "组"])[vcols].mean().reset_index(); mtab.insert(0, "窗口", win)
        rows.append(mtab)
        for s in SIGNALS:
            x = sub[sub["信号"] == s]
            if x.empty:
                continue
            hi_ = x[x["组"] == 10].set_index("t"); lo_ = x[x["组"] == 1].set_index("t")
            for c in vcols:
                dlt = (hi_[c] - lo_[c]).dropna()
                rr = sm.OLS(dlt, np.ones(len(dlt))).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
                spr.append(dict(窗口=win, 信号=s, 变量=c, D10减D1均值=dlt.mean(), t=rr.tvalues.iloc[0],
                                时序标准差=dlt.std(), N月=len(dlt)))
            for key in ["cB", "cbB", "cA", "cbA"]:
                dp = (hi_[f"pred_mkt|{key}"] - lo_[f"pred_mkt|{key}"]); dr = (hi_["real_mkt"] - lo_["real_mkt"])
                ok = dp.notna() & dr.notna()
                spr.append(dict(窗口=win, 信号=s, 变量=f"D10−D1 预测与实现市场 beta 的时序相关|{key}",
                                D10减D1均值=float(np.corrcoef(dp[ok], dr[ok])[0, 1]), N月=int(ok.sum())))
    pd.concat(rows).to_csv(OUT / "beta_deciles.csv", index=False)
    pd.DataFrame(spr).to_csv(OUT / "beta_decile_spread.csv", index=False)

    # ---- (3) 实现对预测的合并回归（十组 × 月，按月聚类）
    pr = []
    for win, sub in [("全期", D), ("2010+（版本 B 样本外）", D[D["t"] >= "2010-01-01"])]:
        for key in ["cB", "cbB", "cA", "cbA"]:
            for var in ["mkt"] + [f"F{k}" for k in range(1, 6)]:
                if var == "mkt":
                    y = sub["real_mkt"]; x = sub[f"pred_mkt|{key}"]
                else:
                    y = sub[f"real_{var}|{key}"]; x = sub[f"pred_{var}|{key}"]
                ok = y.notna() & x.notna()
                gm = pd.factorize(sub["t"][ok])[0]
                r = sm.OLS(y[ok], sm.add_constant(x[ok])).fit(cov_type="cluster", cov_kwds={"groups": gm})
                pr.append(dict(窗口=win, 设定=key, 变量=var, 斜率=r.params.iloc[1], t斜率=r.tvalues.iloc[1],
                               t斜率等于1=(r.params.iloc[1] - 1) / r.bse.iloc[1], 截距=r.params.iloc[0], R2=r.rsquared,
                               N=int(r.nobs)))
    pd.DataFrame(pr).to_csv(OUT / "beta_pooled.csv", index=False)
    log("完成")


if __name__ == "__main__":
    main()
