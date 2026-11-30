"""IPCA 组合优化 vs 常规方法：样本外（OOS）对比。

回答负责人的问题："IPCA 是否存在优越性？" 判据不是 IC / 样本内 R²（IPCA 是风险/载荷
模型，非 alpha 引擎；且 CESifo 2020 批评其"零alpha=风险"部分循环），而是：**在同一组合
优化任务上，IPCA 的特征工具化载荷/协方差结构，能否带来更好的样本外组合（夏普/回撤/净收益）？**

公平设计（分离两个通道）：
  期望收益 mu：  IPCA  mu=beta'lambda, beta=Gamma'z（降秩、因子结构，lambda=训练窗因子均值）
                 OLS   mu=z'b, b=Fama-MacBeth 训练窗逐月截面回归均值（无约束、全秩）
  协方差 Sigma： IPCA  Sigma=beta cov_f beta'+D（特征工具化、时变载荷）
                 PCA   统计因子载荷（训练窗收益 PCA，静态）+D
                 FF3   预设因子载荷（训练窗 FF3 beta，静态）+D
  优化器统一：  切线（max-Sharpe）多空组合 w ∝ Sigma^{-1} mu，Woodbury 低秩+对角求逆，
                 归一化 gross=1。所有模型同一优化器、同一测试月、同一前向收益。
  基线：        等权 / 市值权 / 动量十分位多空（T0）。

OOS 防前视：Gamma/lambda/cov_f/b/PCA/FF3 全部只用训练窗（< split）；测试月 z 为 PIT 滞后
特征；收益为 t→t+1 前向（tot_ret 含退市）。训练窗拟合一次，测试窗逐月应用。

结果（派生，无原始授权数据）-> results/ipca_portfolio_*。中文标签。
用法：py ipca_portfolio.py [--univ 3000] [--split 2015-01-01] [--factors 4]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from ipca import InstrumentedPCA
from sklearn.decomposition import PCA

from factors import prepare, _monthly_factors
from factor_eval import forward_returns, COST
from characteristics import all_chars, build_panel, standardize
from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
CHARS = ["size", "mom", "rev", "bm", "gp", "ag", "accr", "lev"]
D_FLOOR = 0.0025          # 月度 idio 方差下限（≈5% idio 波动），防退化集中
# R3 H1-5 披露：D_FLOOR 按【小数收益²】标定（0.0025≈(5%)²）。线性 IPCA 变体 y 为小数
# → 托底生效；BetaNet 变体 y 为百分数（×100）→ 方差×1e4，D_FLOOR 相对可忽略（≈0% 托底）。
# 两类协方差托底口径不可直接比较（BetaNet 已不采纳，影响有限）；严格版应按 y_scale² 缩放 D_FLOOR。


def perf(x: pd.Series) -> dict:
    x = x.dropna()
    c = (1 + x).cumprod()
    mdd = float((c / c.cummax().clip(lower=1.0) - 1).min())
    ann = x.mean() * 12
    sharpe = ann / (x.std() * np.sqrt(12)) if x.std() else np.nan
    return dict(ann=ann, sharpe=sharpe, mdd=mdd,
                calmar=ann / abs(mdd) if mdd else np.nan)


def tangency_ls(mu, B, covf, D):
    """max-Sharpe 多空 w ∝ Sigma^{-1} mu, Sigma=B covf B'+diag(D)。Woodbury。gross=1。"""
    Dinv = 1.0 / np.maximum(D, 1e-8)
    M = np.linalg.inv(covf) + (B.T * Dinv) @ B
    Minv = np.linalg.inv(M)
    v = Dinv * mu
    w = v - Dinv * (B @ (Minv @ (B.T @ v)))
    g = np.abs(w).sum()
    return w / g if g > 0 else w


def period_ledger(target, returns, previous=None):
    """Charge opening/rebalance orders versus drifted holdings. Missing held return settles flat."""
    realised = pd.Series(np.nan_to_num(returns, nan=0.0), index=target.index)
    gross = float(target @ realised)
    if gross <= -1:
        raise ValueError("Portfolio equity exhausted during holding period")
    before = previous if previous is not None else pd.Series(dtype=float)
    turnover = float(target.subtract(before, fill_value=0.0).abs().sum()) / 2
    return gross, turnover, target * (1 + realised) / (1 + gross)


def clean_D(D):
    """缺失/不足 -> 截面中位数；再设下限，防低 idio 方差股被过度集中。"""
    D = np.asarray(D, float)
    med = np.nanmedian(D[np.isfinite(D)])
    D = np.where(np.isfinite(D), D, med)
    return np.maximum(D, D_FLOOR)


def fm_ols_b(train, nm):
    """Fama-MacBeth：训练窗逐月截面 OLS y~[1,z]，取 z 系数均值 -> b (L,)。"""
    bs = []
    for t, g in train.groupby("t", sort=False):
        X = np.column_stack([np.ones(len(g)), g[nm].values])
        y = g["ret"].values
        ok = np.isfinite(y)
        if ok.sum() < 50:
            continue
        coef = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
        bs.append(coef[1:])
    return np.mean(bs, axis=0)


def monthly_stock_returns(d, months):
    """个股月收益 (T x N)，d.ret 在给定月复利（含退市 tot_ret）。"""
    rv = d.ret.values
    rpos = [d.ret.index.get_loc(t) for t in d.rebal]
    out = pd.DataFrame(np.nan, index=pd.DatetimeIndex(months), columns=d.ret.columns)
    for k, t in enumerate(months):
        j = d.rebal.get_loc(t)
        a = rpos[j - 1] + 1 if j > 0 else 0
        b = rpos[j] + 1
        out.iloc[k] = np.nanprod(1.0 + rv[a:b], axis=0) - 1.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--split", default="2015-01-01")
    ap.add_argument("--factors", type=int, default=4)
    ap.add_argument("--max-iter", type=int, default=100)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    K = args.factors
    tag = args.split.replace("-", "")

    print("[1/5] 准备 PIT 面板 ...", flush=True)
    d = prepare(top_univ=args.univ)
    fwd = forward_returns(d)
    chars = all_chars(d)
    panel, complete, nm, cov = build_panel(d, fwd, {k: chars[k] for k in CHARS},
                                           impute_fund=True)
    z = standardize(complete, nm)
    split = pd.Timestamp(args.split)
    train = z[z["t"] < split].dropna(subset=["ret"]).reset_index(drop=True)
    test = z[z["t"] >= split].reset_index(drop=True)
    master = np.sort(z["permno"].unique())
    mpos = {p: i for i, p in enumerate(master)}
    months_tr = sorted(train["t"].unique())
    print(f"    训练 {len(months_tr)} 月 / 测试 {test['t'].nunique()} 月, "
          f"{len(master)} 股, L={len(nm)}, K={K}", flush=True)

    print("[2/5] 训练窗拟合 IPCA + PCA + FF3 + OLS ...", flush=True)
    pc, _ = pd.factorize(train["permno"], sort=True)
    tc, _ = pd.factorize(train["t"], sort=True)
    Xtr = train[nm].to_numpy(float)
    ytr = train["ret"].to_numpy(float)
    idxtr = np.column_stack([pc, tc])
    model = InstrumentedPCA(n_factors=K, intercept=False, max_iter=args.max_iter)
    model.fit(X=Xtr, y=ytr, indices=idxtr, data_type="portfolio")
    Gamma, Factors = model.get_factors()
    lam = Factors.mean(axis=1)
    cov_ipca = np.atleast_2d(np.cov(Factors))        # K=1 时 np.cov 返回标量→升为(1,1)
    fit_tr = np.einsum("nk,kn->n", Xtr @ Gamma, Factors[:, tc])
    eps = ytr - fit_tr
    D_ipca_s = pd.DataFrame({"p": train["permno"].values, "e": eps}).groupby("p")["e"].var()
    D_ipca = np.full(len(master), np.nan)
    for p, v in D_ipca_s.items():
        if p in mpos:
            D_ipca[mpos[p]] = v
    D_ipca = clean_D(D_ipca)
    b_ols = fm_ols_b(train, nm)

    # IPCA 训练窗（样本内）因子诊断：Gamma 载荷 + 因子夏普
    fstats = pd.DataFrame({"ann": Factors.mean(1) * 12, "vol": Factors.std(1) * np.sqrt(12)})
    fstats["sharpe"] = fstats["ann"] / fstats["vol"]
    fstats.index = [f"F{k+1}" for k in range(K)]
    gdf = pd.DataFrame(Gamma, index=nm, columns=fstats.index)
    gdf.to_csv(RESULTS / f"ipca8_gamma_{tag}.csv")
    fstats.to_csv(RESULTS / f"ipca8_factor_stats_{tag}.csv")
    print("\n===== IPCA 训练窗 Gamma（特征->载荷，样本内）=====")
    print(zh(gdf).round(3).to_string())
    print("\n===== IPCA 训练窗因子夏普（样本内）=====")
    print(zh(fstats).round(3).to_string())

    # PCA 协方差（静态统计载荷）
    piv = train.pivot(index="t", columns="permno", values="ret").reindex(columns=master)
    R = piv.to_numpy(float)
    nobs = np.isfinite(R).sum(0)
    colmean = np.nanmean(R, axis=0)
    colmean = np.where(np.isfinite(colmean), colmean, 0.0)
    Rf = np.where(np.isnan(R), colmean, R)
    Rf = np.nan_to_num(Rf, nan=0.0)
    pca = PCA(n_components=K).fit(Rf)
    B_pca = pca.components_.T
    scores = pca.transform(Rf)
    cov_pca = np.atleast_2d(np.cov(scores.T))        # K=1 时升为(1,1)，防下游矩阵运算崩溃
    D_pca = np.nanvar(Rf - scores @ pca.components_, axis=0)
    D_pca[nobs < 24] = np.nan
    D_pca = clean_D(D_pca)

    # FF3 协方差（静态预设载荷），月频因子对齐训练月
    mfm = _monthly_factors(d)
    ffm = pd.DataFrame({k: mfm[k] for k in ["mktrf", "smb", "hml", "rf"]}, index=d.rebal)
    fftr = ffm.reindex(months_tr)
    fac = fftr[["mktrf", "smb", "hml"]].to_numpy(float)
    rfv = fftr["rf"].to_numpy(float)
    mret = monthly_stock_returns(d, months_tr)
    B_ff3 = np.full((len(master), 3), np.nan)
    D_ff3 = np.full(len(master), np.nan)
    for j, p in enumerate(master):
        y = mret[p].to_numpy(float) - rfv
        ok = np.isfinite(y) & np.isfinite(fac).all(1)
        if ok.sum() < 24:
            continue
        X = np.column_stack([np.ones(ok.sum()), fac[ok]])
        coef = np.linalg.lstsq(X, y[ok], rcond=None)[0]
        B_ff3[j] = coef[1:]
        D_ff3[j] = np.var(y[ok] - X @ coef)
    B_ff3 = np.where(np.isnan(B_ff3), np.nanmedian(B_ff3, axis=0), B_ff3)
    D_ff3 = clean_D(D_ff3)
    cov_ff3 = np.cov(fac.T)

    print("[3/5] 测试窗逐月优化（OOS）...", flush=True)
    keys = ["IPCA_mu+IPCA_cov", "OLS_mu+IPCA_cov", "IPCA_mu+PCA_cov",
            "IPCA_mu+FF3_cov", "OLS_mu+PCA_cov", "OLS_mu+FF3_cov",
            "等权", "市值权", "动量多空"]
    series = {k: [] for k in keys}
    used_dates, conc, turnover = [], {k: [] for k in keys}, {k: [] for k in keys}
    to_prev = {k: None for k in keys}
    for t in sorted(test["t"].unique()):
        g = test[test["t"] == t]
        if len(g) < 100:
            continue
        used_dates.append(t)
        p_t = g["permno"].to_numpy()
        it = np.array([mpos[p] for p in p_t])
        z_t = g[nm].to_numpy(float)
        y_t = g["ret"].fillna(0.0).to_numpy(float)
        beta_ipca = z_t @ Gamma
        mu = {"IPCA": beta_ipca @ lam, "OLS": z_t @ b_ols}
        covs = {"IPCA": (beta_ipca, cov_ipca, D_ipca[it]),
                "PCA": (B_pca[it], cov_pca, D_pca[it]),
                "FF3": (B_ff3[it], cov_ff3, D_ff3[it])}
        mc = d.mcap.loc[t].reindex(p_t).to_numpy(float)
        mom_t = chars["mom"].loc[t].reindex(p_t).to_numpy(float)
        wdict = {}
        for mun in ["IPCA", "OLS"]:
            for cvn in ["IPCA", "PCA", "FF3"]:
                key = f"{mun}_mu+{cvn}_cov"
                B, cf, D = covs[cvn]
                w = tangency_ls(mu[mun], B, cf, D)
                wdict[key] = (w, p_t)
                series[key].append(float(w @ y_t))
                conc[key].append((np.abs(w).max(), 1 / np.sum(w ** 2)))
        wdict["等权"] = (np.ones(len(g)) / len(g), p_t)
        series["等权"].append(float(y_t.mean()))
        wv = mc / np.nansum(mc)
        wdict["市值权"] = (wv, p_t)
        series["市值权"].append(float(wv @ y_t))
        q = pd.qcut(pd.Series(mom_t).rank(method="first"), 10, labels=False)
        series["动量多空"].append(float(y_t[q == 9].mean() - y_t[q == 0].mean()))
        wdict["动量多空"] = (np.where(q == 9, 1.0 / max((q == 9).sum(), 1), 0.0) - np.where(q == 0, 1.0 / max((q == 0).sum(), 1), 0.0), p_t)
        for key, wp in wdict.items():
            if wp is None:
                continue
            w, pp = wp
            cur = pd.Series(w, index=pp)
            _, traded, to_prev[key] = period_ledger(cur, y_t, to_prev[key])
            turnover[key].append(traded)
    idx = pd.DatetimeIndex(used_dates)
    rets = pd.DataFrame({k: pd.Series(v, index=idx) for k, v in series.items()})
    stats = pd.DataFrame({k: perf(rets[k]) for k in rets}).T
    to_mean = {k: float(np.mean(v)) if v else np.nan for k, v in turnover.items()}
    net = rets - 2 * COST * pd.DataFrame(turnover, index=idx)
    netstats = pd.DataFrame({k: perf(net[k]) for k in net}).T

    print("\n===== OOS 组合对比（毛，top%d, split=%s）=====" % (args.univ, args.split))
    print(zh(stats).round(3).to_string())
    print("\n===== OOS 组合对比（含成本）=====")
    print(zh(netstats).round(3).to_string())
    print("\n===== 平均月换手 / 集中度（max|w|, 有效持仓数）=====")
    for k in stats.index:
        cc = conc.get(k, [])
        cm = np.mean(cc, axis=0) if cc else (np.nan, np.nan)
        print(f"  {k}: 换手={to_mean.get(k, np.nan):.3f} max|w|={cm[0]:.3f} effN={cm[1]:.0f}")

    print("[4/5] 图 + 中文报告 ...", flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    for k in ["IPCA_mu+IPCA_cov", "OLS_mu+PCA_cov", "等权", "动量多空"]:
        c = (1 + rets[k]).cumprod()
        ax[0].plot(c.index, c.values, label=k)
    ax[0].set_yscale("log"); ax[0].legend(fontsize=8); ax[0].set_title("OOS 累计净值（毛，log）")
    for k in ["IPCA_mu+IPCA_cov", "OLS_mu+PCA_cov"]:
        c = (1 + rets[k]).cumprod()
        ax[1].plot(c.index, (c / c.cummax().clip(lower=1.0) - 1).values, label=k)
    ax[1].legend(fontsize=8); ax[1].set_title("OOS 回撤")
    fig.tight_layout(); fig.savefig(RESULTS / f"ipca_portfolio_oos_{tag}.png", dpi=110); plt.close(fig)

    stats.to_csv(RESULTS / f"ipca_portfolio_stats_{tag}.csv")
    netstats.to_csv(RESULTS / f"ipca_portfolio_netstats_{tag}.csv")
    rets.to_csv(RESULTS / f"ipca_portfolio_returns_{tag}.csv")
    pd.Series(to_mean, name="turnover").to_csv(RESULTS / f"ipca_portfolio_turnover_{tag}.csv")

    # RESULTS.md 由 make_report.py 统一从 CSV 生成（避免重复追加）。
    print(f"\n已存到 {RESULTS}")


if __name__ == "__main__":
    main()
