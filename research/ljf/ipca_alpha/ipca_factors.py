"""第 2 步：估计 IPCA（K=1..6），构建因子收益序列，输出 Γ 表。

模型（Kelly-Pruitt-Su 2019）：r_(i,t+1) = z_(i,t)' Γ f_(t+1) + e，Γ 为 L×K。
  - z：同学的 18 个特征，逐月截面 winsorize(1/99) + z-score（characteristics.standardize）。
  - r：t -> t+1 个股超额收益（tot_ret 复利 - 同区间 rf 复利）。
  - Γ：ipca 包 InstrumentedPCA(data_type="portfolio", intercept=False) 的 ALS 估计。
  - 每月因子收益统一用同一个函数算：f_(t+1) = solve(Γ' Z_t' Z_t Γ, Γ' Z_t' r_(t+1))。
    （不用包里的 predictOOS，它有维度 bug。）

两种特征设定：
  nc  = 18 个特征（同学设定）。z-score 后每列截面均值为 0，所以每个因子都是零成本多空组合，
        减不减 rf 结果完全一样（代码里会验证），也就不存在“市场水平”因子。
  c   = 18 个特征 + 常数列 1（KPS 原文做法）。常数列让模型可以有市场型因子，此时必须用超额收益。

两种估计口径：
  A  全样本估计 Γ（标准资产定价检验口径）。
  B  只用 t <= 2009-11-30 的行估计 Γ（这些行的收益最晚到 2009-12-31，即只用 2010-01 之前的数据），
     之后 Γ 固定，逐月用上式算因子收益（无前视口径）。

输出（OUT 目录，均为聚合序列/系数，无个股数据）：
  factors_{spec}_{ver}.csv     每个 K 的因子收益，列名 K{K}_F{k}，index = 建仓月末 t（收益区间 t -> t+1）
  gamma_long.csv               所有 (spec, ver, K) 的 Γ
  gamma_K5_{spec}_{ver}.csv    K=5 的 Γ 表
  char_portfolios.csv          单特征管理组合收益 (z_l' r)/(z_l' z_l)，用于给因子起名
  fit_diagnostics.csv          收敛检查、条件数、样本量
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, "/path/to/quant_lab/class/work_legacy")
from characteristics import standardize            # noqa: E402
from ipca import InstrumentedPCA                   # noqa: E402

CACHE = Path(os.environ.get("IPCA_CACHE",
             "/tmp/ljf/scratchpad/ipca_cache"))
OUT = Path(__file__).resolve().parent
CHARS = ["size", "mom", "rev", "bm", "gp", "ag", "accr", "lev", "ep", "roe", "roa",
         "cfo_at", "ato", "pm", "capx_at", "issuance", "accr_bs", "rd_at"]
B_CUTOFF = pd.Timestamp("2009-11-30")    # 版本 B：只用 t <= 此日的行估计 Γ
KMAX = 6
MAX_ITER = 20000
ITER_TOL = 1e-9


def load_z():
    """标准化面板 + 超额收益。标准化结果缓存，避免重复的逐月循环。"""
    zp = CACHE / "z18.parquet"
    if zp.exists():
        return pd.read_parquet(zp)
    raw = pd.read_parquet(CACHE / "panel18.parquet")
    assert list(raw.columns[3:]) == CHARS, raw.columns
    z = standardize(raw.reset_index(drop=True), CHARS)
    rf = pd.read_csv(CACHE / "rf.csv", index_col=0, parse_dates=True)["rf"]
    z["rf"] = z["t"].map(rf).to_numpy()
    assert z["rf"].notna().all(), "rf 有缺失月份"
    z["exret"] = z["ret"] - z["rf"]
    z = z.sort_values(["t", "permno"]).reset_index(drop=True)
    z.to_parquet(zp)
    return z


def month_blocks(z, cols):
    """按月切块：{t: (Z_t, r_t, raw r_t)}。"""
    out = {}
    for t, g in z.groupby("t", sort=True):
        out[t] = (g[cols].to_numpy(float), g["exret"].to_numpy(float), g["ret"].to_numpy(float))
    return out


def factor_returns(Gamma, blocks, use_raw=False):
    """f_(t+1) = solve(Γ' Z_t' Z_t Γ, Γ' Z_t' r_(t+1))；返回 (DataFrame T×K, 最大条件数)。"""
    rows, conds = {}, []
    for t, (Z, ex, raw) in blocks.items():
        r = raw if use_raw else ex
        ZG = Z @ Gamma
        A = ZG.T @ ZG
        conds.append(np.linalg.cond(A))
        rows[t] = np.linalg.solve(A, ZG.T @ r)
    F = pd.DataFrame(rows).T
    F.columns = [f"F{k+1}" for k in range(Gamma.shape[1])]
    return F, float(np.max(conds))


def fit(z, cols, K):
    pc, _ = pd.factorize(z["permno"], sort=True)
    tc, tu = pd.factorize(z["t"], sort=True)
    m = InstrumentedPCA(n_factors=K, intercept=False, max_iter=MAX_ITER, iter_tol=ITER_TOL)
    m.fit(X=z[cols].to_numpy(float), y=z["exret"].to_numpy(float),
          indices=np.column_stack([pc, tc]), data_type="portfolio", quiet=True)
    G, F = m.get_factors()
    assert np.isfinite(G).all() and np.isfinite(F).all()
    Fpkg = pd.DataFrame(F.T, index=pd.DatetimeIndex(tu), columns=[f"F{k+1}" for k in range(K)])
    return G, Fpkg


def main():
    t0 = time.time()
    z = load_z()
    z["const"] = 1.0
    print(f"面板 {len(z)} 股-月，{z['t'].nunique()} 月，{z['t'].min().date()}..{z['t'].max().date()}，"
          f"{z['permno'].nunique()} 股", flush=True)
    assert (z.groupby("t")[CHARS].mean().abs().max().max() < 1e-10), "z-score 后截面均值应为 0"

    specs = {"nc": CHARS, "c": CHARS + ["const"]}
    zB = z[z["t"] <= B_CUTOFF]
    print(f"版本 B 训练：{zB['t'].min().date()}..{zB['t'].max().date()}，{zB['t'].nunique()} 月", flush=True)

    # 单特征管理组合（起名用）：(z_l' r)/(z_l' z_l)，即单变量截面回归斜率
    cp = {}
    for t, g in z.groupby("t", sort=True):
        Z = g[CHARS].to_numpy(float); r = g["exret"].to_numpy(float)
        cp[t] = (Z * r[:, None]).sum(0) / (Z ** 2).sum(0)
    pd.DataFrame(cp, index=CHARS).T.to_csv(OUT / "char_portfolios.csv")

    gam_rows, diag = [], []
    for spec, cols in specs.items():
        blocks = month_blocks(z, cols)
        for ver, zz in [("A", z), ("B", zB)]:
            allF = {}
            for K in range(1, KMAX + 1):
                t1 = time.time()
                G, Fpkg = fit(zz, cols, K)
                F, cond = factor_returns(G, blocks)
                # 收敛/映射检查：在估计样本内，按 Γ 重算的因子收益应等于包返回的因子
                gap = float((F.loc[Fpkg.index] - Fpkg).abs().max().max())
                rel = gap / float(Fpkg.abs().max().max())
                # 减 rf 是否无影响（nc 设定理论上应完全一致）
                Fraw, _ = factor_returns(G, blocks, use_raw=True)
                rawgap = float((Fraw - F).abs().max().max())
                diag.append(dict(spec=spec, ver=ver, K=K, n_months_fit=zz["t"].nunique(),
                                 n_obs_fit=len(zz), max_abs_gap_vs_pkg=gap, rel_gap_vs_pkg=rel,
                                 max_cond_GZZG=cond, raw_vs_excess_gap=rawgap,
                                 gamma_orth_err=float(np.abs(G.T @ G - np.eye(K)).max()),
                                 secs=time.time() - t1))
                print(f"  {spec}/{ver} K={K}: 与包因子差 {gap:.2e}（相对 {rel:.1e}）"
                      f" cond {cond:.1f} raw-vs-ex {rawgap:.2e} {time.time()-t1:.0f}s", flush=True)
                for k in range(K):
                    allF[f"K{K}_F{k+1}"] = F[f"F{k+1}"]
                for li, c in enumerate(cols):
                    for k in range(K):
                        gam_rows.append(dict(spec=spec, ver=ver, K=K, factor=f"F{k+1}", char=c,
                                             gamma=G[li, k]))
                if K == 5:
                    pd.DataFrame(G, index=cols, columns=[f"F{k+1}" for k in range(K)]) \
                        .to_csv(OUT / f"gamma_K5_{spec}_{ver}.csv")
            pd.DataFrame(allF).to_csv(OUT / f"factors_{spec}_{ver}.csv")
    pd.DataFrame(gam_rows).to_csv(OUT / "gamma_long.csv", index=False)
    pd.DataFrame(diag).to_csv(OUT / "fit_diagnostics.csv", index=False)
    print(f"完成 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
