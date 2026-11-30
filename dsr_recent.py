"""IPCA 近年窗 K 网格选择的 Deflated Sharpe（任务 #93 收尾，多重检验折扣）。

K=1..10 网格 = N 次试验 → 验证集选出的 K* 的测试夏普须过 DSR
（Bailey & López de Prado 2014, "The Deflated Sharpe Ratio"）：
  SR0 = sqrt(V[SR_trials]) · ((1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e)))   （null 下期望最大夏普）
  DSR = Φ( (SR̂−SR0)·sqrt(T−1) / sqrt(1 − skew·SR̂ + (kurt−1)/4·SR̂²) )
SR̂ 用【月频】夏普（mean/std，不年化）；skew/kurt 用 Pearson 峰度（正态=3）；
V[SR_trials] 用同测试窗各 K 的月频净夏普方差（试验间离散度）。
诚实口径：主行 = 验证集选出的 K*（事前规则）；另列事后最优 K（描述性，须额外折扣）。
输入：results/ipca_recent{15y,10y}_{grid,meta,returns}_*.csv。
输出：results/dsr_recent_summary.csv。中文标签。
用法：PYTHONIOENCODING=utf-8 py dsr_recent.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis

RESULTS = Path(__file__).resolve().parent / "results"
GAMMA = 0.5772156649015329          # Euler-Mascheroni
WINDOWS = [("15y", "20220101"), ("10y", "20230101")]


def dsr(sr_monthly: float, sr_trials: np.ndarray, rets: pd.Series) -> dict:
    """sr_monthly=观测月夏普；sr_trials=各试验月夏普；rets=该策略月净收益。"""
    N = len(sr_trials)
    V = float(np.var(sr_trials, ddof=1))
    sr0 = np.sqrt(V) * ((1 - GAMMA) * norm.ppf(1 - 1.0 / N)
                        + GAMMA * norm.ppf(1 - 1.0 / (N * np.e)))
    T = len(rets)
    g3 = float(skew(rets, bias=False))
    g4 = float(kurtosis(rets, fisher=False, bias=False))   # Pearson（正态=3）
    denom = np.sqrt(max(1 - g3 * sr_monthly + (g4 - 1) / 4 * sr_monthly ** 2, 1e-12))
    z = (sr_monthly - sr0) * np.sqrt(T - 1) / denom
    return dict(N试验=N, SR0_null期望最大=sr0, 月夏普=sr_monthly,
                年化夏普=sr_monthly * np.sqrt(12), T月=T, 偏度=g3, 峰度=g4,
                DSR_z=z, DSR_p=float(norm.cdf(z)))


def main():
    from factor_eval import COST
    rows = []
    for label, tag in WINDOWS:
        grid = pd.read_csv(RESULTS / f"ipca_recent{label}_grid_{tag}.csv", index_col=0)
        meta = pd.read_csv(RESULTS / f"ipca_recent{label}_meta_{tag}.csv", index_col=0)
        rets = pd.read_csv(RESULTS / f"ipca_recent{label}_returns_{tag}.csv",
                           index_col=0, parse_dates=True)
        turnover = pd.read_csv(RESULTS / f"ipca_recent{label}_turnover_{tag}.csv", index_col=0, parse_dates=True)
        if not rets.index.equals(turnover.index) or not rets.columns.equals(turnover.columns):
            raise ValueError("Unaligned gross and turnover inputs")
        net = rets - 2 * COST * turnover
        kstar = int(meta.loc["Kstar_valsharpe", "choice"])
        # 各 K 的月频净夏普（年化/√12）＝试验离散度
        trials = (grid["test_netsharpe"] / np.sqrt(12)).to_numpy(float)
        trials = trials[np.isfinite(trials)]
        # 事后最优 K：只在已保存收益序列的 K 中取（choice 仅存 K*/K*_R²/4）
        avail = [int(c.split("K")[1]) for c in net.columns if c.startswith("IPCA_K")]
        kpost = max(avail, key=lambda k: grid.loc[k, "test_netsharpe"])
        for ksel, kind in [(kstar, "验证集选K*(事前规则)"),
                           (kpost, "事后最优K(描述性,限已存序列)")]:
            col = f"IPCA_K{ksel}"
            if col not in net.columns:
                continue
            r = net[col].dropna()
            sr_m = float(r.mean() / r.std())
            rows.append(dict(窗口=label, 切分=tag, 选择=kind, K=ksel,
                             **dsr(sr_m, trials, r)))
        # OLS期望+IPCA协方差（μ 无 K 选择，但协方差用 K* → 同网格折扣参照）
        col = "OLS期望+IPCA协方差"
        if col in net.columns:
            r = net[col].dropna()
            rows.append(dict(窗口=label, 切分=tag, 选择="OLS期望+IPCA(K*)协方差", K=kstar,
                             **dsr(float(r.mean() / r.std()), trials, r)))
        # 基线参照：动量多空（无网格选择，DSR 仅作同口径对照）
        r = net["动量多空"].dropna()
        rows.append(dict(窗口=label, 切分=tag, 选择="基线:动量多空(无选择)", K=0,
                         **dsr(float(r.mean() / r.std()), trials, r)))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "dsr_recent_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    print("\n判读：DSR_p > 0.95 才算在多重检验折扣后仍显著；"
          "事后最优K行=额外选择偏差，p 值还须再打折。")
    print("已存 results/dsr_recent_summary.csv")


if __name__ == "__main__":
    main()
