"""IPCA 修复回归闸门（审计 P0-4/P0-5/P1-P 防复发测试，合成数据）。

T1 Kronecker 布局：kron(zz,outer(fa,fa)) 解向量=行主序 vec(Θ(L,K+1))，
   交错提取 [α|Γ] 必须恢复真 Θ；旧版分块切（coef[:L]/coef[L:]）必须失败。
T2 嵌套目标不等式：含真 α 面板，obj(alpha=True) ≤ obj(alpha=False)（嵌套模型）。
T3 R² 身份：total（实现 f 横截面拟合）≥ pred（train λ 真预测），且两者==独立手算。
运行：PYTHONIOENCODING=utf-8 py test_ipca_fixes.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ipca_improve import Panel, fit_ipca, _objective
from ipca_kselect import oos_eval


def test_kron_layout():
    rng = np.random.default_rng(11)
    N, L, K, T = 80, 4, 2, 12
    Theta = rng.normal(size=(L, K + 1)) * 0.3
    # 多月聚合正规方程（单月 Θ 不可识别，只有 Θ·fa 可识别）
    A = np.zeros((L * (K + 1), L * (K + 1)))
    b = np.zeros(L * (K + 1))
    for _ in range(T):
        Z = rng.normal(size=(N, L))
        f = rng.normal(size=K)
        fa = np.r_[1.0, f]
        y = Z @ Theta @ fa + rng.normal(0, 1e-4, N)
        zz, zr = Z.T @ Z, Z.T @ y
        A += np.kron(zz, np.outer(fa, fa))
        b += np.kron(zr, fa)
    coef = np.linalg.lstsq(A, b, rcond=None)[0]
    M = coef.reshape(L, K + 1)               # 正确：行主序交错
    np.testing.assert_allclose(M, Theta, atol=1e-3)
    # 突变体（旧版 P0-4）：分块切 → 必须不能恢复真 Θ
    alpha_mut = coef[:L]
    gamma_mut = coef[L:].reshape(L, K)
    assert not np.allclose(np.column_stack([alpha_mut, gamma_mut]), Theta, atol=1e-2), \
        "分块切突变体竟恢复真 Θ——布局测试失效"
    print("  T1 Kronecker 布局（交错恢复真Θ / 分块切突变体被捕获）：PASS", flush=True)


def _synth_panel(seed=5, T=40, N=60, L=4, K=2, with_alpha=True):
    rng = np.random.default_rng(seed)
    names = [f"z{l}" for l in range(L)]
    Gamma = rng.normal(size=(L, K)) * 0.5
    alpha = rng.normal(size=L) * 0.2 if with_alpha else np.zeros(L)
    times = pd.date_range("2000-01-31", periods=T, freq="ME")
    Zs, ys, perms = [], [], []
    for t in range(T):
        Z = rng.normal(size=(N, L))
        Z[:, 0] = 1.0                        # 常数工具
        f = rng.normal(size=K)
        y = Z @ alpha + (Z @ Gamma) @ f + rng.normal(0, 0.05, N)
        Zs.append(Z); ys.append(y); perms.append(np.arange(N))
    return Panel(names, times, Zs, ys, perms), alpha, Gamma


def test_nested_objective():
    panel, alpha_true, Gamma_true = _synth_panel()
    fit_a = fit_ipca(panel, K=2, alpha=True, tau=0.0, init="eigen", max_iter=80)
    fit_n = fit_ipca(panel, K=2, alpha=False, tau=0.0, init="eigen", max_iter=80)
    lam_a, lam_n = fit_a.lam, fit_n.lam
    obj_a = _objective(panel, fit_a.gamma, fit_a.alpha, fit_a.factors, lam_a, 0.0)
    obj_n = _objective(panel, fit_n.gamma, None, fit_n.factors, lam_n, 0.0)
    # 嵌套模型：alpha=True 包含 alpha=False（α=0）→ 目标必须≤（旧版错位提取发散，必失败）。
    # R2-P1-13②：旧 5% 相对界太松——obj_n 被遗漏 α 膨胀到数百时，界随之放宽，
    # 列 swap 突变体（obj_a≈341）穿透。改【绝对噪声地板】界：真模型 obj≈T·N·σ²。
    noise_floor = len(panel.times) * len(panel.Zs[0]) * 0.05 ** 2
    assert obj_a <= obj_n + 1e-6, f"嵌套不等式违反：obj_a={obj_a:.4f} > obj_n={obj_n:.4f}"
    assert obj_a < 8 * noise_floor, \
        f"obj_a={obj_a:.2f} 远超噪声地板 {noise_floor:.2f}（α/Γ 提取错位会发散到此量级）"
    assert np.isfinite(fit_a.alpha).all() and fit_a.alpha.shape == (4,)
    assert np.isfinite(fit_a.gamma).all() and fit_a.gamma.shape == (4, 2)
    # R2-P1-13②：α 恢复断言（gauge 不变量 b=α+Γλ；α 单独不可识别，R2-N9）。
    # 合成 DGP f~N(0,I) → λ_true≈0，b_true≈α_true+Γ_true·λ_true；列 swap 突变体
    # 的 b̂ 偏离 O(1)，远超抽样误差 ~σ/√(N·T)·√L≈0.002。
    lam_true = np.mean([np.linalg.lstsq(Z @ Gamma_true, y - Z @ alpha_true, rcond=None)[0]
                        for Z, y in zip(panel.Zs, panel.ys)], axis=0)
    b_true = alpha_true + Gamma_true @ lam_true
    b_hat = fit_a.alpha + fit_a.gamma @ fit_a.lam
    err = float(np.linalg.norm(b_hat - b_true))
    assert err < 0.15, f"b=α+Γλ 恢复失败 ‖b̂−b_true‖={err:.4f}（列 swap/布局突变体必失败）"
    print(f"  T2 嵌套目标（绝对噪声地板界）+ b=α+Γλ 恢复 ‖err‖={err:.4f}：PASS", flush=True)


def test_r2_identities():
    rng = np.random.default_rng(9)
    N, L, K, T = 120, 4, 2, 4
    nm = [f"z{l}" for l in range(L)]
    Gamma = rng.normal(size=(L, K)) * 0.5
    lam = rng.normal(size=K) * 0.01
    months = pd.date_range("2010-01-31", periods=T, freq="ME")
    rows = []
    Zs, ys = [], []
    for t in months:
        Z = rng.normal(size=(N, L)); Z[:, 0] = 1.0
        f = rng.normal(size=K)
        y = (Z @ Gamma) @ f + rng.normal(0, 0.02, N)
        Zs.append(Z); ys.append(y)
        rows.append(pd.DataFrame({"permno": np.arange(N), "t": t, "ret": y,
                                  **{nm[l]: Z[:, l] for l in range(L)}}))
    zsub = pd.concat(rows, ignore_index=True)
    mpos = {p: p for p in range(N)}
    D_master = np.full(N, 0.0004)
    covf = np.eye(K) * 0.01
    r, to, r2t, r2p, cm, weak = oos_eval(zsub, list(months), Gamma, lam, covf, D_master,
                                         mpos, nm, crosscheck=True)
    assert not weak, "健康 λ（~0.01）不应触发弱识别守卫"
    # 独立手算两个 R²
    sse_t = sse_p = sst = 0.0
    for Z, y in zip(Zs, ys):
        ZG = Z @ Gamma
        f_oos = np.linalg.solve(Gamma.T @ (Z.T @ Z) @ Gamma + 1e-10 * np.eye(K),
                                Gamma.T @ (Z.T @ y))
        yt = ZG @ f_oos
        yp = ZG @ lam
        sse_t += float(np.sum((y - yt) ** 2))
        sse_p += float(np.sum((y - yp) ** 2))
        sst += float(np.sum((y - y.mean()) ** 2))
    np.testing.assert_allclose(r2t, 1 - sse_t / sst, rtol=1e-10)
    np.testing.assert_allclose(r2p, 1 - sse_p / sst, rtol=1e-10)
    # 同月实现 f 拟合必然不差于 train λ 预测 → total ≥ pred（身份不等式）
    assert r2t >= r2p - 1e-12, f"total R²={r2t} < pred R²={r2p}（身份颠倒）"
    assert len(r) == T
    print(f"  T3 R² 身份分报 total={r2t:.4f} ≥ pred={r2p:.4f}（==独立手算）：PASS", flush=True)


def test_weak_id_guard_and_nan_poison():
    """R2-N4/N6 回归：弱识别守卫（截面 μ RMS）+ NaN-Z 跳过 + NaN-y 不毒化 total R²。"""
    rng = np.random.default_rng(13)
    N, L, K, T = 120, 4, 2, 4
    nm = [f"z{l}" for l in range(L)]
    Gamma = rng.normal(size=(L, K)) * 0.5
    lam = rng.normal(size=K) * 0.01
    months = pd.date_range("2010-01-31", periods=T, freq="ME")
    rows, Zs, ys = [], [], []
    for t in months:
        Z = rng.normal(size=(N, L)); Z[:, 0] = 1.0
        f = rng.normal(0.0, 0.03, size=K)
        y = (Z @ Gamma) @ f + rng.normal(0, 0.02, N)
        Zs.append(Z); ys.append(y)
        rows.append(pd.DataFrame({"permno": np.arange(N), "t": t, "ret": y,
                                  **{nm[l]: Z[:, l] for l in range(L)}}))
    zsub = pd.concat(rows, ignore_index=True)
    mpos = {p: p for p in range(N)}
    D_master = np.full(N, 0.0004)
    covf = np.eye(K) * 0.01
    # 探针1：λ 爆 1000×（模拟 K≈L 病态解）→ 截面 μ RMS≫0.5 → weak_id=True、
    # pred R²=NaN，但 total R²/组合仍有限（尺度不变）。旧 rms(Γλ)/√L 守卫松 √L 倍。
    _, _, r2t_b, r2p_b, _, weak_b = oos_eval(zsub, list(months), Gamma, lam * 1000,
                                             covf, D_master, mpos, nm)
    assert weak_b and np.isnan(r2p_b) and np.isfinite(r2t_b), "弱识别守卫未触发/误伤 total"
    # 探针2：健康 λ 不触发（无误伤）
    _, _, _, r2p_ok, _, weak_ok = oos_eval(zsub, list(months), Gamma, lam, covf,
                                           D_master, mpos, nm)
    assert not weak_ok and np.isfinite(r2p_ok)
    # 探针3（R2-N6）：一个月 Z 注入 NaN → 该月显式跳过，双 R² 仍有限（旧版全 NaN）
    z_nan = zsub.copy()
    z_nan.loc[z_nan["t"] == months[1], nm[1]] = np.nan
    r_n, _, r2t_n, r2p_n, _, _ = oos_eval(z_nan, list(months), Gamma, lam, covf,
                                          D_master, mpos, nm)
    assert len(r_n) == T - 1 and np.isfinite(r2t_n) and np.isfinite(r2p_n), \
        "NaN-Z 月未跳过或毒化 R²"
    # 探针4（R2-N6）：单个 y=NaN → ok 掩码 + Numer 零填 → 双 R² 仍有限
    z_nany = zsub.copy()
    z_nany.loc[(z_nany["t"] == months[0]) & (z_nany["permno"] == 5), "ret"] = np.nan
    _, _, r2t_y, r2p_y, _, _ = oos_eval(z_nany, list(months), Gamma, lam, covf,
                                        D_master, mpos, nm)
    assert np.isfinite(r2t_y) and np.isfinite(r2p_y), "NaN-y 毒化 R²（Numer 未零填）"
    print("  T4 弱识别守卫（λ×1000 触发/健康不触发）+ NaN-Z 跳过 + NaN-y 零填：PASS", flush=True)


if __name__ == "__main__":
    print("[IPCA 修复回归闸门]", flush=True)
    test_kron_layout()
    test_nested_objective()
    test_r2_identities()
    test_weak_id_guard_and_nan_poison()
    print("全部 PASS ✓（α布局错位/R²身份混用/弱识别守卫/NaN毒化 突变体均被捕获）", flush=True)
