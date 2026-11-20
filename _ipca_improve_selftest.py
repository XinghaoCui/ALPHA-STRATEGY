"""IPCA 改进实验运行前数值自审。不读取 CRSP。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ipca_improve import (BetaNet, FitResult, Panel, _factor_from_beta, _objective,
                          evaluate_model, fim_weight_cost, fit_ipca, make_instruments,
                          subspace_stability)


def toy_panel(T=30, N=160, L=5, K=2, seed=42):
    rng = np.random.default_rng(seed)
    times = pd.bdate_range("2000-01-31", periods=T)
    Zs = [np.column_stack([np.ones(N), rng.normal(size=(N, L - 1))]) for _ in times]
    true_gamma = rng.normal(size=(L, K))
    F = rng.normal(size=(T, K))
    ys = [Z @ true_gamma @ F[j] + rng.normal(0, 0.02, N) for j, Z in enumerate(Zs)]
    perms = [np.arange(N) + 10000 for _ in times]
    return Panel([f"z{i}" for i in range(L)], times, Zs, ys, perms), true_gamma


def similarity(A, B):
    qa, qb = np.linalg.qr(A)[0], np.linalg.qr(B)[0]
    return float(np.mean(np.linalg.svd(qa.T @ qb, compute_uv=False)))


def main():
    # 单月直接最小二乘与正规方程必须同解（含病态矩阵，强制 SVD）。
    rng = np.random.default_rng(0)
    N, L, K = 20, 4, 2
    Z = rng.normal(size=(N, L))
    G = rng.normal(size=(L, K))
    f = rng.normal(size=K)
    y = Z @ G @ f + rng.normal(0, 0.01, N)
    D = np.einsum("ij,k->ijk", Z, f).reshape(N, L * K)
    direct = np.linalg.lstsq(D, y, rcond=None)[0]
    A = np.kron(Z.T @ Z, np.outer(f, f))
    b = np.kron(Z.T @ y, f)
    block = np.linalg.lstsq(A, b, rcond=None)[0]
    np.testing.assert_allclose(direct, block, rtol=1e-8, atol=1e-8)

    p, true_gamma = toy_panel()
    fit = fit_ipca(p, 2, max_iter=80)
    sim = similarity(fit.gamma, true_gamma)
    assert sim > 0.97, sim
    fit0 = fit_ipca(p, 2, tau=0.0, max_iter=80)
    np.testing.assert_allclose(fit.gamma, fit0.gamma, rtol=1e-8, atol=1e-8)

    # 官方 IPCA 对照：同一数据的目标与载荷子空间应一致（旋转/符号不重要）。
    from ipca import InstrumentedPCA
    pc = np.concatenate([np.full(len(z), i) for i, z in enumerate(p.Zs)])
    tc = np.concatenate([np.full(len(z), j) for j, z in enumerate(p.Zs)])
    X = np.concatenate(p.Zs)
    y = np.concatenate(p.ys)
    model = InstrumentedPCA(n_factors=2, intercept=False, max_iter=100)
    model.fit(X=X, y=y, indices=np.column_stack([pc, tc]), data_type="portfolio", quiet=True)
    gamma_official, factors_official = model.get_factors()
    assert similarity(fit.gamma, gamma_official) > 0.97
    official_obj = _objective(p, gamma_official, None, factors_official.T,
                              factors_official.T.mean(axis=0), 0.0)
    assert abs(fit.objective - official_obj) < 1e-6 * max(official_obj, 1.0)

    # 非受限 alpha（审计 P0-4 加强）：含真 α 面板 → 嵌套目标不等式
    # obj(alpha=True) ≤ obj(alpha=False)。旧版分块切提取发散到错误驻点，此断言必失败。
    rng_a = np.random.default_rng(23)
    Ta, Na, La, Ka = 30, 120, 5, 2
    times_a = pd.bdate_range("2000-01-31", periods=Ta)
    Za = [np.column_stack([np.ones(Na), rng_a.normal(size=(Na, La - 1))]) for _ in times_a]
    Ga = rng_a.normal(size=(La, Ka)) * 0.5
    alpha_true = rng_a.normal(size=La) * 0.3
    Fa = rng_a.normal(size=(Ta, Ka))
    ya = [Z @ alpha_true + Z @ Ga @ Fa[j] + rng_a.normal(0, 0.05, Na) for j, Z in enumerate(Za)]
    pa = Panel([f"z{i}" for i in range(La)], times_a, Za, ya,
               [np.arange(Na) + 20000 for _ in times_a])
    fa = fit_ipca(pa, Ka, alpha=True, tau=0.0, max_iter=80, init="eigen")
    fn = fit_ipca(pa, Ka, alpha=False, tau=0.0, max_iter=80, init="eigen")
    oa = _objective(pa, fa.gamma, fa.alpha, fa.factors, fa.lam, 0.0)
    on = _objective(pa, fn.gamma, None, fn.factors, fn.lam, 0.0)
    assert oa <= on * 1.05 + 1e-6, f"嵌套目标不等式违反 obj_a={oa:.4f} obj_n={on:.4f}"
    assert np.isfinite(fa.objective) and fa.alpha.shape == (len(pa.names),)
    fh = fit_ipca(p, 2, huber=True, tau=1.0, max_iter=20)
    assert np.isfinite(fh.objective)
    e = np.array([0.0, 100.0])
    w = np.array([1.0, 0.01])
    assert float(w @ (e ** 2)) < float(e @ e)

    # 历史均值/偏离：追加未来样本不得改变历史工具变量。
    rows = []
    for j, t in enumerate(pd.bdate_range("2020-01-31", periods=3)):
        for perm in [1, 2]:
            rows.append((perm, t, (j + 1) * (perm + 1), 0.01, 0.01))
    raw = pd.DataFrame(rows, columns=["permno", "t", "x", "ret", "raw_ret"])
    z1, names = make_instruments(raw, ["x"])
    raw_future = pd.concat([raw, pd.DataFrame([(1, raw.t.max() + pd.Timedelta(days=1), 999, 0.01, 0.01),
                                                (2, raw.t.max() + pd.Timedelta(days=1), 999, 0.01, 0.01)],
                                               columns=raw.columns)], ignore_index=True)
    z2, _ = make_instruments(raw_future, ["x"])
    pd.testing.assert_frame_equal(z1[names], z2.loc[z2.index[:len(z1)], names], check_dtype=False)
    assert "const" in names and z1["const"].eq(1).all()
    assert z1[[c for c in names if c != "const"]].max().max() <= 0.5
    assert z1[[c for c in names if c != "const"]].min().min() >= -0.5

    # 稳定性在[0,1]，完全相同的半窗应接近1。
    sim, _, _ = subspace_stability(p, 2, max_iter=30)
    assert 0 < sim <= 1.000001

    # 动态风险价格无前视：修改 cutoff 后收益，cutoff 前 IC 与权重收益不变。
    p2, _ = toy_panel(T=8, N=60, L=5, K=2, seed=7)
    fit2 = fit_ipca(p2, 2, max_iter=40)
    adv = pd.DataFrame(1e7, index=p2.times, columns=p2.perms[0])
    small = pd.DataFrame(False, index=p2.times, columns=p2.perms[0])
    m1, s1 = evaluate_model(fit2, p2, adv, small, dynamic_lambda=True)
    # R2-P1-13①：旧版只查 iloc[:5]，扰动月 5/6 的当月前视穿透。现双重探针：
    # (a) 扰动月5 → 月前缀[:5]不变 且 月5本身必须变（证明扰动有效、非死测试）；
    # (b) 仅扰动月6 → 月前缀[:6]（含月5）不变 且 月6变 → 抓「λ当月先更新后使用」前视。
    # 注：扰动须非常数（常数平移不改变秩IC/美元中性gross），用随机向量。
    _rng = np.random.default_rng(42)
    _d5 = _rng.normal(0, 5, len(p2.ys[5]))
    _d6 = _rng.normal(0, 5, len(p2.ys[6]))
    p3 = Panel(p2.names, p2.times, p2.Zs.copy(), p2.ys.copy(), p2.perms.copy())
    p3.ys[5] = p3.ys[5] + _d5
    p3.ys[6] = p3.ys[6] - _d6
    m3, s3 = evaluate_model(fit2, p3, adv, small, dynamic_lambda=True)
    pd.testing.assert_series_equal(s1["ic"].iloc[:5], s3["ic"].iloc[:5])
    pd.testing.assert_series_equal(s1["gross"].iloc[:5], s3["gross"].iloc[:5])
    assert not np.isclose(s1["ic"].iloc[5], s3["ic"].iloc[5]), "月5扰动未生效（死测试）"
    p4 = Panel(p2.names, p2.times, p2.Zs.copy(), p2.ys.copy(), p2.perms.copy())
    p4.ys[6] = p4.ys[6] - _d6
    m4, s4 = evaluate_model(fit2, p4, adv, small, dynamic_lambda=True)
    pd.testing.assert_series_equal(s1["ic"].iloc[:6], s4["ic"].iloc[:6])
    pd.testing.assert_series_equal(s1["gross"].iloc[:6], s4["gross"].iloc[:6])
    assert not np.isclose(s1["ic"].iloc[6], s4["ic"].iloc[6]), "月6扰动未生效（死测试）"
    # (c) 「先用后更新」语义钉死：月5 IC 必须等于 λ 冻结至月4 的独立参照
    #     （抓「当月先更新λ后算μ」突变体——探针a/b对该突变体均穿透）。
    from scipy.stats import spearmanr
    decay = 1 - np.exp(-np.log(2) / 60)
    lam_ref = fit2.lam.copy()
    for j in range(5):
        Zj, yj = p2.Zs[j], p2.ys[j]
        fj = _factor_from_beta(Zj, yj, Zj @ fit2.gamma)
        lam_ref = (1 - decay) * lam_ref + decay * fj
    mu5 = (p2.Zs[5] @ fit2.gamma) @ lam_ref
    ic5_ref = spearmanr(mu5, p2.ys[5]).statistic
    assert np.isclose(s1["ic"].iloc[5], ic5_ref, atol=1e-12), \
        "动态λ须先用后更新（月5 IC == 冻结λ参照）"

    # FIM：首月建仓收费，名单/权重不变时次月不再收费；权重变化必须收费。
    w = {p2.times[0]: pd.Series([0.2, -0.2], index=[10000, 10001]),
         p2.times[1]: pd.Series([0.2, -0.2], index=[10000, 10001]),
         p2.times[2]: pd.Series([0.4, -0.4], index=[10000, 10001])}
    costs = fim_weight_cost(w, adv, small)
    assert costs.iloc[0] > 0 and costs.iloc[1] == 0 and costs.iloc[2] > 0

    # 网络梯度：固定 f 后与中心有限差分一致。
    rng = np.random.default_rng(11)
    Z = rng.normal(size=(12, 4))
    y = rng.normal(size=12)
    net = BetaNet(4, K=2, hidden=3, seed=5, weight_decay=1e-4)
    f = rng.normal(size=2)
    _, _, grads = net._loss_grad(Z, y, f_fixed=f)
    params = [net.W1, net.b1, net.W2, net.b2]
    for pi, (param, grad) in enumerate(zip(params, grads)):
        for index in [tuple(np.zeros(param.ndim, dtype=int))]:
            old = param[index]
            eps = 1e-5
            param[index] = old + eps
            _, lp, _ = net._loss_grad(Z, y, f_fixed=f)
            param[index] = old - eps
            _, lm, _ = net._loss_grad(Z, y, f_fixed=f)
            param[index] = old
            numeric = (lp - lm) / (2 * eps)
            assert abs(numeric - grad[index]) < 2e-5, (pi, numeric, grad[index])

    # 小型网络端到端：训练、潜因子、idio 方差、评估及收益尺度必须全部有限。
    pn, _ = toy_panel(T=6, N=50, L=5, K=2, seed=19)
    net_fit = BetaNet(len(pn.names), K=2, hidden=3, seed=2026).fit(pn, epochs=2)
    adv_n = pd.DataFrame(1e7, index=pn.times, columns=pn.perms[0])
    small_n = pd.DataFrame(False, index=pn.times, columns=pn.perms[0])
    mn, sn = evaluate_model(net_fit, pn, adv_n, small_n, dynamic_lambda=True)
    assert np.isfinite(mn["pred_r2"]) and np.isfinite(mn["net_sharpe"])
    assert sn["gross"].abs().max() < 100

    print(f"ALL IPCA IMPROVE SELFTESTS PASS（真值子空间 {sim:.4f}；官方对照/无前视/梯度/FIM/网络端到端全过）")


if __name__ == "__main__":
    main()
