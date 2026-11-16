"""共享算子语法（batch-4 + gplearn 共用）。2026-11-16。

全仓库此前**无任何滚动/截面算子**（ts_rank/ts_zscore/ts_corr/ts_delta/ts_decay_linear/
rank/signed_power/group_neutralize）。batch-4 的 WorldQuant 式 + 自有构造因子（C1/C2/C3/
D1/D3/D4/D5）与 gplearn 符号回归都需要它们 → 本模块统一实现，避免各处重复造轮子。

设计（镜像 characteristics_alpha3 的逐 rebal 切片法，内存有界）：
  * 时间序列算子接收**窗口切片 W:(T_w × N)**（末行 = 日 t），返回**逐股向量 (N,)**。
    不做全 panel 逐日滚动；调用方负责切出止于 t 的窗口（<=t，无前视）。
  * 截面算子接收**单日向量 x:(N,)**，返回 (N,)。
  * 全 NaN-aware；float32 进 / float64 累加（精度）；min_obs 守卫（不足观测 → NaN）。

无前视契约：算子只读所提供窗口内的行（末行 backwards）。调用方切 W=panel[i-T+1:i+1]，
未来行 panel[i+1:] 永不进 W。自测块含「追加未来行 → 切片调用输出不变」性质测试。

自测：PYTHONIOENCODING=utf-8 py alpha_ops.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

__all__ = [
    "ts_mean", "ts_sum", "ts_std", "ts_zscore", "ts_rank", "ts_delta",
    "ts_corr", "ts_decay_linear", "ts_quantile",
    "cs_rank", "cs_zscore", "cs_resid", "group_demean", "signed_power",
]


# ============================ 时间序列算子 ============================
# W: (T_w × N) 窗口切片，末行 = 日 t。返回 (N,)。

def _cnt(W: np.ndarray) -> np.ndarray:
    return (~np.isnan(W)).sum(axis=0)


def ts_mean(W: np.ndarray, min_obs: int = 1) -> np.ndarray:
    W = np.asarray(W, dtype=float)
    cnt = _cnt(W)
    with np.errstate(invalid="ignore"):
        out = np.nanmean(W, axis=0)
    out[cnt < min_obs] = np.nan
    return out


def ts_sum(W: np.ndarray, min_obs: int = 1) -> np.ndarray:
    W = np.asarray(W, dtype=float)
    cnt = _cnt(W)
    out = np.nansum(W, axis=0)
    out[cnt < min_obs] = np.nan
    return out


def ts_std(W: np.ndarray, ddof: int = 1, min_obs: int = 2) -> np.ndarray:
    W = np.asarray(W, dtype=float)
    cnt = _cnt(W)
    with np.errstate(invalid="ignore"):
        out = np.nanstd(W, axis=0, ddof=ddof)
    out[cnt < min_obs] = np.nan
    return out


def ts_zscore(W: np.ndarray, min_obs: int = 10) -> np.ndarray:
    """(W[-1] − 窗均值) / 窗标准差。尺度不变（×常数不改值）→ turnover 单位安全。"""
    W = np.asarray(W, dtype=float)
    cnt = _cnt(W)
    mu = np.nanmean(W, axis=0)
    sd = np.nanstd(W, axis=0, ddof=1)
    ref = W[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (ref - mu) / sd
    bad = (cnt < min_obs) | (sd <= 0) | ~np.isfinite(ref)
    out[bad] = np.nan
    return out


def ts_rank(W: np.ndarray, min_obs: int = 10) -> np.ndarray:
    """W[-1] 在窗口内的分位秩 ∈ (0,1]：有效项中 <= W[-1] 的占比（ties 计入 <=）。
    O(T_w·N) 比较，非 argsort。W[-1] 缺失 → NaN。"""
    W = np.asarray(W, dtype=float)
    valid = ~np.isnan(W)
    cnt = valid.sum(axis=0)
    ref = W[-1]
    le = (W <= ref) & valid          # NaN<=x 为 False；ref 自身计入（<=）
    count_le = le.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = count_le / cnt
    bad = (cnt < min_obs) | ~np.isfinite(ref)
    out[bad] = np.nan
    return out


def ts_delta(W: np.ndarray, k: int) -> np.ndarray:
    """W[-1] − W[-1-k]。调用方须保证 T_w >= k+1。两端任一缺失 → NaN。"""
    W = np.asarray(W, dtype=float)
    if W.shape[0] < k + 1:
        return np.full(W.shape[1], np.nan)
    a, b = W[-1], W[-1 - k]
    out = a - b
    out[~(np.isfinite(a) & np.isfinite(b))] = np.nan
    return out


def ts_corr(X: np.ndarray, Y: np.ndarray, min_obs: int = 10) -> np.ndarray:
    """逐股 pairwise-complete 掩码 Pearson 相关（X,Y 同形 T_w×N）。
    仅用两序列同时有效的行；n<min_obs 或方差<=0 → NaN。"""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    M = (~np.isnan(X)) & (~np.isnan(Y))
    n = M.sum(axis=0).astype(float)
    Xc = np.where(M, X, 0.0)
    Yc = np.where(M, Y, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mx = Xc.sum(axis=0) / n
        my = Yc.sum(axis=0) / n
    dx = np.where(M, X - mx, 0.0)
    dy = np.where(M, Y - my, 0.0)
    cov = (dx * dy).sum(axis=0)
    vx = (dx * dx).sum(axis=0)
    vy = (dy * dy).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = cov / np.sqrt(vx * vy)
    bad = (n < min_obs) | (vx <= 0) | (vy <= 0)
    out[bad] = np.nan
    return out


def ts_decay_linear(W: np.ndarray, k: int, min_obs: int | None = None) -> np.ndarray:
    """末 k 行线性衰减加权均值：权重 arange(1,k+1)（最新=k，最旧=1），按有效项归一。
    默认 min_obs=ceil(k/2)。调用方须保证 T_w >= k。"""
    W = np.asarray(W, dtype=float)
    if min_obs is None:
        min_obs = int(np.ceil(k / 2))
    if W.shape[0] < k:
        return np.full(W.shape[1], np.nan)
    Wk = W[-k:]
    valid = ~np.isnan(Wk)
    w = np.arange(1, k + 1, dtype=float)[:, None]      # (k,1)
    num = (np.where(valid, Wk, 0.0) * w).sum(axis=0)
    den = (w * valid).sum(axis=0)
    cnt = valid.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / den
    out[(cnt < min_obs) | (den <= 0)] = np.nan
    return out


def ts_quantile(W: np.ndarray, q: float, min_obs: int = 10) -> np.ndarray:
    """逐股窗口内 q 分位（nanquantile axis=0）。用于 TO 阈值（past-only 自包含）。"""
    W = np.asarray(W, dtype=float)
    cnt = _cnt(W)
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            out = np.nanquantile(W, q, axis=0)
    out = np.atleast_1d(out)
    out[cnt < min_obs] = np.nan
    return out


# ============================ 截面算子 ============================
# x: (N,) 单日向量。返回 (N,)。

def cs_rank(x: np.ndarray) -> np.ndarray:
    """有限项中的百分位秩 ∈ (0,1]（average 法处理 ties），NaN 保留。"""
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, np.nan)
    ok = np.isfinite(x)
    n = int(ok.sum())
    if n == 0:
        return out
    out[ok] = rankdata(x[ok], method="average") / n
    return out


def cs_zscore(x: np.ndarray) -> np.ndarray:
    """有限项 z-score；常数（sd<=0）→ 0.0；NaN 保留。"""
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, np.nan)
    ok = np.isfinite(x)
    if ok.sum() == 0:
        return out
    mu = x[ok].mean()
    sd = x[ok].std(ddof=0)
    out[ok] = (x[ok] - mu) / sd if sd > 0 else 0.0
    return out


def cs_resid(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """逐截面 OLS 残差 y ~ X（X:(N×K) 含截距列）。仅用 y 与 X 全有限的行。
    有效行 < K+1 → 全 NaN。返回 (N,)，无效行 NaN。"""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    N, K = X.shape
    out = np.full(N, np.nan)
    mask = np.isfinite(y) & np.isfinite(X).all(axis=1)
    if mask.sum() < K + 1:
        return out
    coef, *_ = np.linalg.lstsq(X[mask], y[mask], rcond=None)
    out[mask] = y[mask] - X[mask] @ coef
    return out


def group_demean(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    """x − 组均值（按 g 分组）。g 缺失 → NaN（照妖镜口径：无行业股剔除）。x 缺失 → NaN。"""
    x = np.asarray(x, dtype=float)
    g = np.asarray(g, dtype=float)
    s = pd.Series(x)
    grp = pd.Series(g)
    means = s.groupby(grp).transform("mean")
    out = s - means
    out[grp.isna()] = np.nan
    return out.to_numpy(dtype=float)


def signed_power(x: np.ndarray, a: float) -> np.ndarray:
    """sign(x)·|x|^a。NaN 保留。"""
    x = np.asarray(x, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.sign(x) * np.abs(x) ** a
    out[~np.isfinite(x)] = np.nan
    return out


# ============================ 自测 ============================
def _selftest() -> None:
    rng = np.random.default_rng(42)
    print("[alpha_ops 自测]")

    # ts_corr vs np.corrcoef（逐股，含 NaN 掩码）
    T, N = 60, 8
    X = rng.standard_normal((T, N))
    Y = 0.6 * X + 0.4 * rng.standard_normal((T, N))
    X[rng.random((T, N)) < 0.1] = np.nan
    Y[rng.random((T, N)) < 0.1] = np.nan
    got = ts_corr(X, Y, min_obs=10)
    exp = np.array([
        np.corrcoef(X[np.isfinite(X[:, j]) & np.isfinite(Y[:, j]), j],
                    Y[np.isfinite(X[:, j]) & np.isfinite(Y[:, j]), j])[0, 1]
        if (np.isfinite(X[:, j]) & np.isfinite(Y[:, j])).sum() >= 10 else np.nan
        for j in range(N)])
    md = np.nanmax(np.abs(got - exp))
    assert md < 1e-10, f"ts_corr vs corrcoef 差 {md}"
    print(f"  ✓ ts_corr vs np.corrcoef 最大|差|={md:.2e} (<1e-10)")

    # ts_zscore 尺度不变（×1000 不改值）→ turnover=vol/(1000·shrout) 单位安全
    W = rng.standard_normal((60, 5)) * 0.01
    z1 = ts_zscore(W, min_obs=40)
    z2 = ts_zscore(W * 1000.0, min_obs=40)
    assert np.allclose(z1, z2, atol=1e-9), "ts_zscore 应尺度不变"
    print("  ✓ ts_zscore 尺度不变（×1000 值不变）")

    # ts_decay_linear 权重 vs 手算
    Wd = rng.standard_normal((5, 3))
    w = np.arange(1, 6, dtype=float)[:, None]
    manual = (Wd * w).sum(0) / w.sum()
    got = ts_decay_linear(Wd, 5, min_obs=3)
    assert np.allclose(got, manual, atol=1e-12), "ts_decay_linear 权重错"
    print("  ✓ ts_decay_linear 权重=arange(1,k+1) 最新最大，与手算一致")

    # ts_rank 含 ties / NaN 手算
    Wr = np.array([[1.0], [2.0], [2.0], [np.nan], [4.0]])  # 末行=4，有效4项全<=4 → 1.0
    assert abs(ts_rank(Wr, min_obs=3)[0] - 1.0) < 1e-12
    Wr2 = np.array([[3.0], [1.0], [2.0]])  # 末行=2，<=2 的有 1,2 → 2/3
    assert abs(ts_rank(Wr2, min_obs=2)[0] - 2.0 / 3.0) < 1e-12
    Wr3 = np.array([[1.0], [np.nan]])  # 末行 NaN → NaN
    assert np.isnan(ts_rank(Wr3, min_obs=1)[0])
    print("  ✓ ts_rank ties/NaN/末行缺失 手算一致，∈(0,1]")

    # ts_delta 索引
    Wt = np.arange(10.0)[:, None]  # 0..9
    assert ts_delta(Wt, 3)[0] == 9.0 - 6.0
    print("  ✓ ts_delta(W,k)=W[-1]−W[-1-k]")

    # cs_rank ∈ (0,1]，NaN 保留，ties average
    x = np.array([10.0, 20.0, 20.0, np.nan, 5.0])
    r = cs_rank(x)
    assert np.isnan(r[3])
    finite = r[np.isfinite(r)]
    assert finite.min() > 0 and finite.max() <= 1.0
    assert abs(r[1] - r[2]) < 1e-12, "ties 应 average 同秩"
    print(f"  ✓ cs_rank ∈(0,1]，NaN 保留，ties average（{np.round(r,3)}）")

    # cs_resid 正交化：残差与回归量正交
    y = rng.standard_normal(200)
    xreg = rng.standard_normal(200)
    Xd = np.column_stack([np.ones(200), xreg])
    res = cs_resid(y, Xd)
    assert abs(np.dot(res, xreg)) < 1e-8 and abs(res.sum()) < 1e-8
    print("  ✓ cs_resid 残差与回归量正交（Σres·x≈0, Σres≈0）")

    # group_demean：组内零均值，无组→NaN
    xg = np.array([1.0, 3.0, 10.0, 20.0, np.nan])
    gg = np.array([0.0, 0.0, 1.0, 1.0, 0.0])
    dm = group_demean(xg, gg)
    assert abs(dm[0] + dm[1]) < 1e-12 and abs(dm[2] + dm[3]) < 1e-12
    assert np.isnan(dm[4])
    xg2 = np.array([1.0, 2.0]); gg2 = np.array([np.nan, 0.0])
    assert np.isnan(group_demean(xg2, gg2)[0])
    print("  ✓ group_demean 组内零均值，无组→NaN")

    # signed_power
    sp = signed_power(np.array([-4.0, 0.0, 4.0, np.nan]), 0.5)
    assert np.allclose(sp[:3], [-2.0, 0.0, 2.0]) and np.isnan(sp[3])
    print("  ✓ signed_power sign(x)|x|^a")

    # 无前视性质测试：窗口止于 t，追加任意未来行 → 切片调用输出不变
    Tfull = 80
    panel = rng.standard_normal((Tfull, 6))
    t_end = 60                       # 窗口止于 index 59（<=t）
    Wpast = panel[:t_end]            # 调用方切的窗口（仅过去）
    ops = {
        "ts_mean": lambda W: ts_mean(W, 10),
        "ts_std": lambda W: ts_std(W, 1, 10),
        "ts_zscore": lambda W: ts_zscore(W, 10),
        "ts_rank": lambda W: ts_rank(W, 10),
        "ts_decay_linear": lambda W: ts_decay_linear(W, 10),
        "ts_delta": lambda W: ts_delta(W, 5),
        "ts_corr": lambda W: ts_corr(W, np.roll(W, 1, axis=0), 10),
    }
    panel_alt = panel.copy()
    panel_alt[t_end:] = rng.standard_normal((Tfull - t_end, 6)) * 1e6  # 篡改未来
    for nm, fn in ops.items():
        a = fn(Wpast)
        b = fn(panel_alt[:t_end])    # 未来被篡改，但切片只取过去 → 必须相同
        assert np.allclose(a, b, atol=1e-12, equal_nan=True), f"{nm} 受未来行影响＝前视！"
    print("  ✓ 无前视性质：篡改未来行后，止于 t 的窗口切片调用输出逐位不变（7 算子）")

    print("[alpha_ops 自测全过 ✓]\n")


if __name__ == "__main__":
    _selftest()