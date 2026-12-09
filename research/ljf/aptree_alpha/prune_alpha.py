"""第 2 步：AP-tree 剪枝（均值收缩 + 岭 + LASSO，用 LARS 路径求解）→ SDF → 策略 alpha。

剪枝目标（BPZ 的弹性网均值-方差形式；节点收益先按 1/sqrt(2^depth) 缩放，可关）：
    min_w  0.5 * w'(S + lam2*I) w  -  mu_t' w  +  lam1 * sum|w|
    mu_t = (1 - delta) * mu + delta * mean(mu)        （均值向截面平均收缩；主配置在原始收益口径下
                                                       收缩后再除以 sqrt(2^depth)，d3_scaled_shrinkS 在缩放后口径下收缩）
    lam2 = c2 * trace(S) / N                          （岭，按协方差平均方差标定）
  用 sklearn.linear_model.lars_path_gram(Xy=mu_t, Gram=S+lam2*I, method="lasso") 求整条
  LASSO 路径，取第一次恰好有 K 个非零权重的点（K 作为显式超参，等价于选 lam1）。
  权重再除以 sqrt(2^depth) 换回原始节点收益口径；不去均值、不归一（节点本身是超额收益，
  任意线性组合仍是自融资组合；回归 alpha 对 SDF 的比例缩放不变）。

两个版本：
  A 全样本：超参用 5 段连续时间分块交叉验证（留一块，按留出块 SDF 拼接后的夏普选），
            然后在全样本上估权重。这是标准资产定价检验口径（基准是样本内有效组合）。
  B 无前视：只用 index < 2010-01-01 的数据。训练 < 2007-01，验证 2007-01..2009-12 选超参，
            再用全部 2010 年前数据按选定超参重估权重，固定权重算 2010+ 的 SDF 收益。

回归：策略各列 = a + b' F + e，Newey-West(HAC) 滞后 3/4/5。
  (i)  F = SDF（单因子）
  (ii) F = 剪枝选出的 K 个节点组合（窗口内重估载荷）
"""
from __future__ import annotations

import os
import sys
import json
import time
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, "/path/to/quant_lab/class/analysis")

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import lars_path_gram

from ff6_alpha import forward_monthly_factors, regress, FACTORS

HERE = Path(__file__).resolve().parent
CACHE, OUT = HERE / "cache", HERE / "out"
FF5 = Path("/path/to/quant_lab/class/data_views/full/Compustat/raw/ff_fivefactors.parquet")
STRAT = Path("/path/to/quant_lab/class/work_legacy/results/new_baseline_components.csv")
COLS = ["total_new", "core_net", "smallcap_on_rev_net", "wq40_net", "ipca_olsmu_net"]
LAGS = [3, 4, 5]

GROUPS = {
    "MOM":      ["size/bm/mom", "size/mom/rev", "size/gp/mom"],
    "NOMOM":    ["size/bm/gp", "size/gp/ag", "size/bm/rev"],
    "NOMOMREV": ["size/bm/gp", "size/gp/ag"],
    "ALL":      ["size/bm/mom", "size/mom/rev", "size/gp/mom", "size/bm/gp", "size/gp/ag", "size/bm/rev"],
}
SINGLE = ["size/bm/mom", "size/mom/rev", "size/gp/mom", "size/bm/gp", "size/gp/ag", "size/bm/rev"]

DELTAS = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
C2S = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
KS = [10, 15, 20, 30, 40]
B_TRAIN_END, B_EST_END = "2007-01-01", "2010-01-01"
TEST_START = "2010-01-01"
SHRINK_RAW = True   # 由 main() 按配置设置


# ---------------------------------------------------------------- 剪枝
def moments(R, depths, scale=True, shrink_raw=True):
    """缩放后节点收益的均值与协方差（同一估计样本只算一次）。"""
    D = np.sqrt(2.0 ** depths) if scale else np.ones(len(depths))
    Rs = R / D
    return D, Rs.mean(0), np.cov(Rs, rowvar=False), shrink_raw


def lars_weights(mom, delta, c2, Ks):
    """mom = moments(...)。返回 {K: 原始口径权重 (N,)}。"""
    D, mu, S, shrink_raw = mom
    if shrink_raw:
        # 在原始收益口径下把均值向截面平均收缩，再除以 sqrt(2^depth)。
        # 若在缩放后的口径下收缩，截面平均被大量深层节点拉低，delta 大时根节点（市场）的
        # 目标均值只剩叶子的约 1/3，优化器会机械地做空市场（已验证，见 README 第 7 节）。
        mu_r = mu * D
        mu_t = ((1 - delta) * mu_r + delta * mu_r.mean()) / D
    else:
        mu_t = (1 - delta) * mu + delta * mu.mean()
    lam2 = c2 * np.trace(S) / S.shape[0]
    G = S.copy()
    G[np.diag_indices_from(G)] += lam2
    _, _, coefs = lars_path_gram(Xy=mu_t, Gram=G, n_samples=1, method="lasso",
                                 max_iter=3 * max(Ks) + 30, copy_Gram=False)
    nnz = (np.abs(coefs) > 0).sum(0)
    out = {}
    for K in Ks:
        j = np.where(nnz == K)[0]
        if len(j) == 0:
            j = np.where(nnz >= K)[0]
        if len(j) == 0:
            continue
        out[K] = coefs[:, j[0]] / D
    return out


def sr(x):
    x = np.asarray(x, float)
    return float(x.mean() / x.std(ddof=1) * np.sqrt(12)) if len(x) > 2 and x.std() > 0 else np.nan


def unit(w, R):
    """把权重缩放到估计期 SDF 年化波动 10%（正比例缩放，不改符号、不影响 alpha）。"""
    s = (R @ w).std(ddof=1) * np.sqrt(12)
    return w * (0.10 / s) if s > 0 else w


def select_B(R, dates, depths, scale):
    tr = dates < pd.Timestamp(B_TRAIN_END)
    va = (dates >= pd.Timestamp(B_TRAIN_END)) & (dates < pd.Timestamp(B_EST_END))
    rows = []
    mom = moments(R[tr], depths, scale, SHRINK_RAW)
    for dl in DELTAS:
        for c2 in C2S:
            ws = lars_weights(mom, dl, c2, KS)
            for K, w in ws.items():
                rows.append(dict(delta=dl, c2=c2, K=K, sr_train=sr(R[tr] @ w), sr_val=sr(R[va] @ w)))
    return pd.DataFrame(rows), "sr_val"


def select_A(R, dates, depths, scale, nfold=5, deltas=None):
    T = len(R)
    folds = np.array_split(np.arange(T), nfold)
    oof = {}
    for f in folds:
        trm = np.ones(T, bool); trm[f] = False
        mom = moments(R[trm], depths, scale, SHRINK_RAW)
        for dl in (deltas or DELTAS):
            for c2 in C2S:
                ws = lars_weights(mom, dl, c2, KS)
                for K, w in ws.items():
                    w = unit(w, R[trm])
                    oof.setdefault((dl, c2, K), []).append(R[f] @ w)
    rows = []
    for (dl, c2, K), parts in oof.items():
        if len(parts) == nfold:
            x = np.concatenate(parts)
            rows.append(dict(delta=dl, c2=c2, K=K, sr_cv=sr(x)))
    return pd.DataFrame(rows), "sr_cv"


# ---------------------------------------------------------------- 回归
def ts_reg(y: pd.Series, X: pd.DataFrame, lag: int):
    df = pd.concat([y.rename("y"), X], axis=1, sort=True).dropna()
    res = sm.OLS(df["y"], sm.add_constant(df[X.columns])).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    return dict(N月=len(df), alpha年化pct=res.params["const"] * 1200, t_alpha=res.tvalues["const"],
                R2=res.rsquared, adjR2=res.rsquared_adj,
                start=str(df.index[0].date()), end=str(df.index[-1].date())), res


def rms_alpha(Rnodes: pd.DataFrame, F: pd.Series):
    """节点组合对 SDF 的 alpha 均方根（年化 %），以及对'只有均值'（即原始均值）的均方根。"""
    a = []
    for c in Rnodes.columns:
        df = pd.concat([Rnodes[c].rename("y"), F.rename("f")], axis=1).dropna()
        res = sm.OLS(df["y"], sm.add_constant(df[["f"]])).fit()
        a.append(res.params["const"])
    a = np.array(a) * 1200
    m = Rnodes.mean().to_numpy() * 1200
    return float(np.sqrt((a ** 2).mean())), float(np.sqrt((m ** 2).mean()))


# ---------------------------------------------------------------- 主流程
def run_config(depth, scale, groups, strat, Rall, meta, tag, detail=True, FF6=None):
    res_rows, sel_rows, coef_rows, grid_rows, sdf_rows = [], [], [], [], []
    sdf_series = {}
    for gname, trips in groups.items():
        keep = meta[(meta["depth"] <= depth) &
                    meta["triplets"].fillna("").apply(lambda s: bool(set(s.split(";")) & set(trips)))]
        R_df = Rall[keep["key"]].copy()
        R_df = R_df.dropna(axis=1)                      # 有缺失月的节点丢弃（计数写入 sdf_summary）
        n_drop = len(keep) - R_df.shape[1]
        km = meta.set_index("key").loc[R_df.columns]
        depths = km["depth"].to_numpy(float)
        dates = R_df.index
        R = R_df.to_numpy()
        for ver in (["A", "A0", "B", "Bcv"] if detail else ["A", "B", "Bcv"]):
            t0 = time.time()
            if ver == "A":
                grid, crit = select_A(R, dates, depths, scale)
                est = np.ones(len(R), bool)
            elif ver == "A0":   # 补充：版本 A 但不做均值收缩（delta=0），更接近样本内切线组合，对策略最不利
                grid, crit = select_A(R, dates, depths, scale, deltas=[0.0])
                est = np.ones(len(R), bool)
            elif ver == "B":
                grid, crit = select_B(R, dates, depths, scale)
                est = dates < pd.Timestamp(B_EST_END)
            else:   # Bcv：只用 2010 年前数据，超参用 5 段连续分块交叉验证选
                est = dates < pd.Timestamp(B_EST_END)
                grid, crit = select_A(R[est], dates[est], depths, scale)
            best = grid.sort_values(crit, ascending=False).iloc[0]
            dl, c2, K = float(best["delta"]), float(best["c2"]), int(best["K"])
            # 灵敏度：K x delta x c2 全网格，在估计样本上重估后算 total_new alpha
            fits = {}
            mom = moments(R[est], depths, scale, SHRINK_RAW)
            for d2 in DELTAS:
                for cc in C2S:
                    for KK, w in lars_weights(mom, d2, cc, KS).items():
                        fits[(d2, cc, KK)] = unit(w, R[est])
            w = fits[(dl, c2, K)]
            F = pd.Series(R @ w, index=dates, name="SDF")
            sdf_series[f"{tag}|{gname}|{ver}"] = F
            sel = np.where(np.abs(w) > 0)[0]
            test = dates >= pd.Timestamp(TEST_START)
            rms_sdf, rms_raw = rms_alpha(R_df.loc[test], F[test])
            # SDF 自身在 FF6 上的暴露（2010+），帮助解释 SDF 是什么
            dff = pd.concat([F[test], FF6], axis=1, sort=True).dropna()
            ffit = sm.OLS(dff["SDF"], sm.add_constant(dff[FACTORS])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
            ffx = {f"ff6_b_{k}": ffit.params[k] for k in FACTORS}
            ffx.update(ff6_alpha_ann_pct=ffit.params["const"] * 1200, ff6_t_alpha=ffit.tvalues["const"],
                       ff6_R2=ffit.rsquared)
            wsum = float(w.sum()); wabs = float(np.abs(w).sum())
            sdf_rows.append(dict(config=tag, group=gname, version=ver, n_nodes=R_df.shape[1],
                                 n_dropped_nan=n_drop, delta=dl, c2=c2, K=K, n_selected=len(sel),
                                 crit=crit, crit_value=float(best[crit]),
                                 sr_est=sr(F[est]), sr_2010plus=sr(F[test]),
                                 sr_full=sr(F), mean_2010plus_ann_pct=F[test].mean() * 1200,
                                 rms_alpha_nodes_2010plus=rms_sdf, rms_mean_nodes_2010plus=rms_raw,
                                 net_weight_over_gross=wsum / wabs, **ffx,
                                 est_start=str(dates[est][0].date()), est_end=str(dates[est][-1].date()),
                                 secs=round(time.time() - t0, 1)))
            for (d2, cc, KK), ww in fits.items():
                FF = pd.Series(R @ ww, index=dates)
                for col in ["total_new", "core_net"]:
                    y = strat[col].loc[TEST_START:].dropna()
                    r, _ = ts_reg(y, FF.to_frame("SDF"), 4)
                    grid_rows.append(dict(config=tag, group=gname, version=ver, delta=d2, c2=cc, K=KK,
                                          series=col, alpha年化pct=r["alpha年化pct"], t_alpha=r["t_alpha"],
                                          R2=r["R2"], sr_sdf_2010plus=sr(FF[test]),
                                          selected=(d2 == dl and cc == c2 and KK == K)))
            if not detail:
                # 稳健性配置只报 (i)
                pass
            # 选中节点表
            if detail:
                tot = np.abs(w[sel]).sum()
                for j in sel[np.argsort(-np.abs(w[sel]))]:
                    sel_rows.append(dict(config=tag, group=gname, version=ver, key=R_df.columns[j],
                                         depth=int(depths[j]), weight=w[j], weight_share=w[j] / tot,
                                         desc=km["desc"].iloc[j],
                                         node_mean_ann_pct_est=R[est, j].mean() * 1200,
                                         node_sr_est=sr(R[est, j]), n_median=km["n_median"].iloc[j]))
            # 回归
            Xsel = R_df.iloc[:, sel]
            for col in COLS:
                y_full = strat[col].dropna()
                windows = [("2010+", y_full.loc[TEST_START:])]
                if col != "total_new" and y_full.index[0] < pd.Timestamp(TEST_START):
                    lab = "全部可用期" if ver.startswith("A") else "全部可用期(2004-2009在估计窗内,非样本外)"
                    windows.append((lab, y_full))
                for wname, y in windows:
                    for L in LAGS:
                        r, fit = ts_reg(y, F.to_frame("SDF"), L)
                        res_rows.append(dict(config=tag, group=gname, version=ver, series=col, window=wname,
                                             benchmark="(i) SDF", lag=L, n_factors=1, beta=fit.params["SDF"],
                                             t_beta=fit.tvalues["SDF"], **r))
                        if detail:
                            r2, fit2 = ts_reg(y, Xsel, L)
                            res_rows.append(dict(config=tag, group=gname, version=ver, series=col, window=wname,
                                                 benchmark="(ii) 选中节点", lag=L, n_factors=Xsel.shape[1],
                                                 beta=np.nan, t_beta=np.nan, **r2))
                            if L == 4:
                                for k in Xsel.columns:
                                    coef_rows.append(dict(config=tag, group=gname, version=ver, series=col,
                                                          window=wname, node=k, coef=fit2.params[k],
                                                          t=fit2.tvalues[k]))
            print(f"[{tag}] {gname:8s} {ver}: N={R_df.shape[1]} delta={dl} c2={c2} K={K} "
                  f"{crit}={best[crit]:.2f} SR_est={sr(F[est]):.2f} SR_2010+={sr(F[test]):.2f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    return (pd.DataFrame(res_rows), pd.DataFrame(sel_rows), pd.DataFrame(coef_rows),
            pd.DataFrame(grid_rows), pd.DataFrame(sdf_rows), pd.DataFrame(sdf_series))


def main():
    OUT.mkdir(exist_ok=True)
    strat = pd.read_csv(STRAT, index_col=0, parse_dates=True)
    Rall = pd.read_parquet(CACHE / "node_ret_d4.parquet")
    meta = pd.read_csv(OUT / "node_meta_d4.csv")
    strat.index = pd.DatetimeIndex(strat.index).as_unit("ns")
    Rall.index = pd.DatetimeIndex(Rall.index).as_unit("ns")
    assert strat.index.isin(Rall.index).all(), "策略月份与节点月份不完全一致"

    # 0) 复现 FF6：total_new 2010+ 应约 5.6%/年, t≈4.9
    ff_dates = pd.read_parquet(FF5, columns=["date"])["date"]
    rebal = pd.DatetimeIndex(ff_dates.groupby(ff_dates.dt.to_period("M")).max().values)
    Fff = forward_monthly_factors(FF5, rebal)
    Fff.index = pd.DatetimeIndex(Fff.index).as_unit("ns")
    rows = []
    for col in COLS:
        for wname, y in [("2010+", strat[col].loc[TEST_START:].dropna()), ("全部可用期", strat[col].dropna())]:
            for L in LAGS:
                r = regress(y, Fff[FACTORS], L); r.update(series=col, window=wname, lag=L); rows.append(r)
    ff6 = pd.DataFrame(rows)
    ff6.to_csv(OUT / "ff6_reference.csv", index=False)
    print(ff6[(ff6.lag == 4)][["series", "window", "N月", "alpha年化%", "t(alpha)", "R2"]].round(3).to_string(index=False))

    global SHRINK_RAW
    configs = [("d3_scaled", 3, True, GROUPS, True, True),
               ("d3_scaled_shrinkS", 3, True, GROUPS, True, False),
               ("d3_unscaled", 3, False, GROUPS, True, True),
               ("d4_scaled", 4, True, GROUPS, False, True),
               ("d3_scaled_single", 3, True, {s: [s] for s in SINGLE}, False, True)]
    only = sys.argv[1:]
    outs = {k: [] for k in ["res", "sel", "coef", "grid", "sdf", "series"]}
    for tag, depth, scale, groups, detail, shrink_raw in configs:
        if only and tag not in only:
            continue
        SHRINK_RAW = shrink_raw
        parts = run_config(depth, scale, groups, strat, Rall, meta, tag, detail, Fff[FACTORS])
        for k, p in zip(outs, parts):
            outs[k].append(p)
        suffix = "_".join(only) if only else "allconfigs_run"
        pd.concat(outs["res"]).to_csv(OUT / f"alpha_results_{suffix}.csv", index=False)
        pd.concat(outs["sel"]).to_csv(OUT / f"selected_nodes_{suffix}.csv", index=False)
        pd.concat(outs["coef"]).to_csv(OUT / f"node_regression_coefs_{suffix}.csv", index=False)
        pd.concat(outs["grid"]).to_csv(OUT / f"hyperparam_sensitivity_{suffix}.csv", index=False)
        pd.concat(outs["sdf"]).to_csv(OUT / f"sdf_summary_{suffix}.csv", index=False)
        pd.concat(outs["series"], axis=1).to_csv(OUT / f"sdf_returns_{suffix}.csv")


if __name__ == "__main__":
    main()
