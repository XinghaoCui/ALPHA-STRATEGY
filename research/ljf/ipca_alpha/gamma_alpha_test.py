"""第 5 步（可选）：KPS 的 Γ_α 检验——把策略用到的信号加进 IPCA，看它们是否带“定价误差”。

模型：r_(i,t+1) = z_(i,t)' Γ_α + z_(i,t)' Γ_β f_(t+1) + e。
  Γ_α ≠ 0 表示：在 K 个因子之外，特征还能预测收益（即 alpha 与特征有关）。
  ipca 包 intercept=True 就是这个模型：Γ 的最后一列是 Γ_α，且被约束为与 Γ_β 正交（KPS 的标准化）。

特征：
  18 = 同学的 18 个特征 + 常数列
  20 = 上面再加 intra_mom（日内动量）、high52w（52 周新高）。12-1 动量 mom 本来就在其中。
  两套用同一批 (股票, 月)（去掉 intra_mom 缺失的 0.17% 行后重新做逐月 winsorize + z-score），便于对比。

检验：KPS(2019) 第 3.1 节的残差 wild bootstrap（与 ipca 包 BS_Walpha 同一流程）：
  1) 估计不受限模型，得 Γ_α、Γ_β、f 以及每月特征组合残差 d_t = Q_t - W_t Γ f_t；
  2) 在原假设 Γ_α = 0 下构造 Q~_t = W_t Γ_β f_t + q * d_s，s 随机抽月份，q ~ 单位方差 t(5)
     （论文写的是单位方差；ipca 包实现里没做方差归一，会让检验略偏保守——这里按论文）；
  3) 重估模型，记录整条 Γ_α~。
  联合检验统计量 W_α = Γ_α' Γ_α；另报每个特征的 |Γ_α,l| 与 {intra_mom, high52w}、{mom, intra_mom, high52w}
  子集平方和的 bootstrap p 值（同一批抽样，同一原假设）。
输出：gamma_alpha_test.csv（Γ_α 及 p 值）、gamma_alpha_joint.csv
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.dont_write_bytecode = True
sys.path.insert(0, "/path/to/quant_lab/class/work_legacy")
from characteristics import standardize            # noqa: E402
from ipca import InstrumentedPCA                   # noqa: E402

CACHE = Path(os.environ.get("IPCA_CACHE",
             "/tmp/ljf/scratchpad/ipca_cache"))
OUT = Path(__file__).resolve().parent
CHARS = ["size", "mom", "rev", "bm", "gp", "ag", "accr", "lev", "ep", "roe", "roa",
         "cfo_at", "ato", "pm", "capx_at", "issuance", "accr_bs", "rd_at"]
EXTRA = ["intra_mom", "high52w"]
K = int(os.environ.get("GA_K", 5))
NDRAWS = int(os.environ.get("GA_NDRAWS", 1000))
NJOBS = int(os.environ.get("GA_NJOBS", 12))
MAX_ITER, TOL = 5000, 1e-7


def build():
    raw = pd.read_parquet(CACHE / "panel18.parquet")
    ex = pd.read_parquet(CACHE / "extra.parquet")
    df = raw.merge(ex, on=["permno", "t"], how="left", validate="1:1")
    n0 = len(df)
    df = df.dropna(subset=EXTRA).reset_index(drop=True)
    print(f"去掉额外信号缺失行：{n0} -> {len(df)}（{1-len(df)/n0:.4%}）", flush=True)
    z = standardize(df, CHARS + EXTRA)
    rf = pd.read_csv(CACHE / "rf.csv", index_col=0, parse_dates=True)["rf"]
    z["exret"] = z["ret"] - z["t"].map(rf).to_numpy()
    z["const"] = 1.0
    return z


def fit(z, cols):
    pc, _ = pd.factorize(z["permno"], sort=True)
    tc, _ = pd.factorize(z["t"], sort=True)
    m = InstrumentedPCA(n_factors=K, intercept=True, max_iter=MAX_ITER, iter_tol=TOL)
    m.fit(X=z[cols].to_numpy(float), y=z["exret"].to_numpy(float),
          indices=np.column_stack([pc, tc]), data_type="portfolio", quiet=True)
    m.X = m.y = m.indices = None          # 释放个股级数据，bootstrap 只需 Q/W
    # 收敛检查：用最终 Γ 重算 F-step，应与包返回的因子一致
    T = m.metad["T"]; Kb = K
    Gb, Ga = m.Gamma[:, :Kb], m.Gamma[:, -1]
    gap = 0.0
    for t in range(T):
        W, Q = m.W[:, :, t], m.Q[:, t]
        f = np.linalg.solve(Gb.T @ W @ Gb, Gb.T @ (Q - W @ Ga))
        gap = max(gap, float(np.abs(f - m.Factors[:Kb, t]).max()))
    print(f"    收敛检查：重算因子与包因子最大差 {gap:.2e}（因子量级约 {np.abs(m.Factors[:Kb]).max():.2e}）", flush=True)
    return m


def boot_one(m, d, seed):
    rng = np.random.default_rng(seed)
    L, T = m.metad["L"], m.metad["T"]
    scale = np.sqrt(3.0 / 5.0)            # t(5) 方差 5/3 -> 归一为 1
    for _ in range(20):
        Qb = np.empty((L, T))
        for t in range(T):
            Qb[:, t] = m.W[:, :, t] @ m.Gamma[:, :-1] @ m.Factors[:-1, t] \
                + rng.standard_t(5) * scale * d[:, rng.integers(0, T)]
        try:
            G, _ = m._fit_ipca(Q=Qb, W=m.W, val_obs=m.val_obs, PSF=m.PSF, quiet=True,
                               data_type="portfolio")
            return G[:, -1]
        except np.linalg.LinAlgError:
            continue
    return np.full(L, np.nan)


def run(z, cols, tag):
    t0 = time.time()
    m = fit(z, cols)
    ga = m.Gamma[:, -1]
    T = m.metad["T"]
    d = np.column_stack([m.Q[:, t] - m.W[:, :, t] @ m.Gamma @ m.Factors[:, t] for t in range(T)])
    print(f"[{tag}] 拟合 {time.time()-t0:.0f}s，W_α={ga @ ga:.3e}，开始 {NDRAWS} 次 bootstrap", flush=True)
    t1 = time.time()
    B = Parallel(n_jobs=NJOBS, backend="loky")(delayed(boot_one)(m, d, s) for s in range(NDRAWS))
    B = np.array(B)
    ok = np.isfinite(B).all(1)
    B = B[ok]
    print(f"[{tag}] bootstrap {time.time()-t1:.0f}s，有效 {ok.sum()}/{NDRAWS}", flush=True)
    rows = []
    for li, c in enumerate(cols):
        rows.append(dict(特征集=tag, K=K, 特征=c, Gamma_alpha=ga[li],
                         月度alpha_每1sd_pct=ga[li] * 100,
                         p_bootstrap=float(np.mean(np.abs(B[:, li]) >= abs(ga[li])))))
    joint = [dict(特征集=tag, K=K, 检验="全部特征 W_α", 统计量=float(ga @ ga),
                  p_bootstrap=float(np.mean((B ** 2).sum(1) >= ga @ ga)), 有效抽样=int(ok.sum()))]
    for name, S in [("{intra_mom, high52w}", EXTRA), ("{mom, intra_mom, high52w}", ["mom"] + EXTRA),
                    ("{mom}", ["mom"]), ("{intra_mom}", ["intra_mom"]), ("{high52w}", ["high52w"])]:
        idx = [cols.index(c) for c in S if c in cols]
        if len(idx) != len(S):
            continue
        st = float((ga[idx] ** 2).sum())
        joint.append(dict(特征集=tag, K=K, 检验=name, 统计量=st,
                          p_bootstrap=float(np.mean((B[:, idx] ** 2).sum(1) >= st)), 有效抽样=int(ok.sum())))
    return rows, joint


def main():
    z = build()
    rows, joint = [], []
    if os.environ.get("GA_SETS") == "19":
        # 拆开看：只加 intra_mom、只加 high52w（回答“mom 的 Γ_α 被哪个信号吸收”）
        sets = [("19+常数(加intra_mom)", CHARS + ["intra_mom", "const"]),
                ("19+常数(加high52w)", CHARS + ["high52w", "const"])]
        suffix = "_19"
    else:
        sets = [("18+常数", CHARS + ["const"]), ("20+常数", CHARS + EXTRA + ["const"])]
        suffix = ""
    for tag, cols in sets:
        r, j = run(z, cols, tag)
        rows += r; joint += j
    pd.DataFrame(rows).to_csv(OUT / f"gamma_alpha_test_K{K}{suffix}.csv", index=False)
    pd.DataFrame(joint).to_csv(OUT / f"gamma_alpha_joint_K{K}{suffix}.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(joint).to_string(index=False))
    print(pd.DataFrame(rows).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
