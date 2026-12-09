# -*- coding: utf-8 -*-
"""真 IPCA 实验轻量测试（合成玩具，不加载 CRSP）。

覆盖：Woodbury 切线、侧内配权规则（minvar/signalmv/rp/diag）、risk_inputs 缺失/托底/regime、
gross 归一、季度携带、HAC 回归、忠实度检查、配对 bootstrap 同一性、侧名义守恒。
用法：PYTHONIOENCODING=utf-8 py -B -m pytest results/ipca_true_20261209/test_ipca_true.py -q
  或：PYTHONIOENCODING=utf-8 py -B results/ipca_true_20261209/test_ipca_true.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from ipca_portfolio import tangency_ls                       # noqa: E402
from ipca_true_model import (NAMES, CHARS18, D_FLOOR, fidelity_check,  # noqa: E402
                             natural_month_labels, rolling_covf, rolling_D, fm_b)
from ipca_true_experiment import (side_weights, risk_inputs, new_ipca_targets,  # noqa: E402
                                  carry_quarterly, hac_regression, regime_of,
                                  risk_leg_targets)
from exp_combo_methods import erc_weights                    # noqa: E402
from core_window_experiment import block_bootstrap           # noqa: E402


def _toy_art(t, K=5, n=6):
    rng = np.random.default_rng(11)
    Z = np.column_stack([np.ones(n), rng.normal(size=(n, len(NAMES) - 1))])
    G = rng.normal(size=(len(NAMES), K)) * 0.1
    covf = np.eye(K) * 0.002
    permnos = np.arange(1, n + 1)
    draw = pd.Series(rng.uniform(0.005, 0.05, n), index=permnos)
    art = {
        "z": {t: (permnos, Z)},
        "G": {("formal", K): G, ("warmup", K): G},
        "dmed": {("formal", K, t): float(draw.median()), ("warmup", K, t): float(draw.median())},
        "draw": {("formal", K, t): draw, ("warmup", K, t): draw},
        "covf": {("formal", K, t): covf, ("warmup", K, t): covf},
        "b_fm": {"formal": rng.normal(size=len(NAMES) - 1), "warmup": rng.normal(size=len(NAMES) - 1)},
    }
    return art, permnos, Z, G, covf, draw


def test_tangency_woodbury_vs_direct():
    rng = np.random.default_rng(3)
    n, K = 40, 5
    B = rng.normal(size=(n, K))
    covf = np.eye(K) * 0.003 + 0.0005
    D = rng.uniform(0.003, 0.05, n)
    mu = rng.normal(size=n)
    Sigma = B @ covf @ B.T + np.diag(D)
    direct = np.linalg.solve(Sigma, mu)
    direct /= np.abs(direct).sum()
    w = tangency_ls(mu, B, covf, D)
    np.testing.assert_allclose(w, direct, atol=1e-10)
    assert abs(np.abs(w).sum() - 1) < 1e-12


def test_side_minvar_vs_qp():
    from scipy.optimize import minimize
    t = pd.Timestamp("2015-01-30")
    art, permnos, Z, G, covf, draw = _toy_art(t)
    B, cf, D = risk_inputs(art, t, 5, permnos)
    Sigma = B @ cf @ B.T + np.diag(D)
    w = side_weights(art, t, 5, pd.Index(permnos), "minvar", None)
    # 若全正，截负代理 = 真长仓 QP 解
    if (w > 0).all():
        res = minimize(lambda x: x @ Sigma @ x, np.ones(len(w)) / len(w),
                       jac=lambda x: 2 * Sigma @ x, method="SLSQP",
                       bounds=[(0, None)] * len(w),
                       constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}],
                       options={"maxiter": 500, "ftol": 1e-14})
        np.testing.assert_allclose(w, res.x, atol=1e-6)
    assert abs(w.sum() - 1) < 1e-12 and (w >= 0).all()


def test_side_rp_equal_risk_contribution():
    t = pd.Timestamp("2015-01-30")
    art, permnos, *_ = _toy_art(t)
    B, cf, D = risk_inputs(art, t, 5, permnos)
    Sigma = B @ cf @ B.T + np.diag(D)
    w = side_weights(art, t, 5, pd.Index(permnos), "rp", None)
    rc = w * (Sigma @ w)
    assert abs(w.sum() - 1) < 1e-9
    np.testing.assert_allclose(rc / rc.sum(), np.ones(len(w)) / len(w), atol=1e-5)


def test_side_diag_inverse_variance():
    t = pd.Timestamp("2015-01-30")
    art, permnos, *_ = _toy_art(t)
    w = side_weights(art, t, 5, pd.Index(permnos), "diag", None)
    D = np.maximum(art["draw"][("formal", 5, t)].to_numpy(), D_FLOOR)
    expect = (1 / D) / (1 / D).sum()
    np.testing.assert_allclose(w, expect, atol=1e-12)


def test_risk_inputs_missing_names_and_floor():
    t = pd.Timestamp("2015-01-30")
    art, permnos, Z, G, covf, draw = _toy_art(t)
    names = np.array([1, 2, 999])  # 999 无 Z 行
    B, cf, D = risk_inputs(art, t, 5, names)
    assert np.all(B[2] == 0)
    assert D[2] == max(art["dmed"][("formal", 5, t)], D_FLOOR)
    np.testing.assert_allclose(B[0], Z[0] @ G, atol=1e-12)
    assert (D >= D_FLOOR).all()


def test_regime_boundary():
    assert regime_of(pd.Timestamp("2014-12-31")) == "warmup"
    assert regime_of(pd.Timestamp("2015-01-30")) == "formal"
    assert regime_of(pd.Timestamp("2010-01-29")) == "warmup"


def test_new_ipca_gross_and_diag():
    t = pd.Timestamp("2015-01-30")
    art, permnos, Z, G, covf, draw = _toy_art(t)
    mu4 = pd.DataFrame(0.1, index=[t], columns=permnos)
    tg = new_ipca_targets(art, pd.DatetimeIndex([t]), "4leg", 5, "rolling", mu4)
    w = tg[t]
    assert abs(np.abs(w).sum() - 1) < 1e-10
    tg2 = new_ipca_targets(art, pd.DatetimeIndex([t]), "4leg", 5, "diag", mu4)
    D = np.maximum(draw.reindex(permnos).to_numpy(), D_FLOOR)
    raw = 0.1 / D
    expect = raw / np.abs(raw).sum()
    np.testing.assert_allclose(tg2[t].to_numpy(), expect, atol=1e-12)


def test_carry_quarterly():
    me = pd.DatetimeIndex(["2015-01-30", "2015-02-27", "2015-03-31", "2015-04-30"])
    q = {pd.Timestamp("2015-03-31")}
    z = pd.DataFrame([[1.0], [2.0], [3.0], [4.0]], index=me, columns=["x"])
    out = carry_quarterly(z, me, q)
    assert np.isnan(out.iloc[0, 0]) and np.isnan(out.iloc[1, 0])
    assert out.iloc[2, 0] == 3.0 and out.iloc[3, 0] == 3.0


def test_risk_leg_targets_side_notionals():
    t = pd.Timestamp("2015-01-30")
    art, permnos, *_ = _toy_art(t)
    raw = {t: pd.Series([0.25, 0.25, 0.25, -0.25, -0.25, -0.25], index=permnos)}
    zsig = pd.DataFrame(0.5, index=[t], columns=permnos)
    for rule in ("minvar", "signalmv", "rp", "diag"):
        out = risk_leg_targets(art, raw, rule, 5, zsig)[t]
        longs = out[out > 0].sum()
        shorts = out[out < 0].sum()
        assert abs(longs - 1.0) < 1e-9, rule
        assert abs(shorts + 1.0) < 1e-9, rule
        assert set(out.index) == set(permnos), rule  # 选股不变


def test_signalmv_short_side_direction():
    """B2 空头侧 μ=−z：信号 varied 时空头权重应非均匀（不退化 EW）。"""
    t = pd.Timestamp("2015-01-30")
    art, permnos, *_ = _toy_art(t)
    # 常数 D → 近对角 Σ 下 w∝μ，方向可断言
    art["draw"][("formal", 5, t)] = pd.Series(0.01, index=permnos)
    art["dmed"][("formal", 5, t)] = 0.01
    raw = {t: pd.Series([1/3, 1/3, 1/3, -1/3, -1/3, -1/3], index=permnos)}
    zsig = pd.DataFrame([[2.0, 1.0, 0.5, -0.5, -1.0, -2.0]], index=[t], columns=permnos)
    out = risk_leg_targets(art, raw, "signalmv", 5, zsig)[t]
    short_w = -out[out < 0]
    long_w = out[out > 0]
    assert short_w.std() > 1e-6, "short side degenerated to EW"
    assert long_w.std() > 1e-6, "long side degenerated to EW"
    assert short_w.idxmax() == 6   # 信号最低者获最大空头权重
    assert long_w.idxmax() == 1    # 信号最高者获最大多头权重


def test_hac_regression_recovers_ols():
    rng = np.random.default_rng(5)
    idx = pd.period_range("2015-02", periods=130, freq="M").to_timestamp(how="end")
    x = rng.normal(size=130)
    y = pd.Series(0.002 + 0.5 * x + rng.normal(scale=0.001, size=130), index=idx)
    X = pd.DataFrame({"F1": x}, index=idx)
    rows = hac_regression(y, X, lags=(4,))
    r = rows[0]
    assert abs(r["alpha_monthly"] - 0.002) < 0.0005
    assert abs(r["F1_monthly"] - 0.5) < 0.02
    assert r["n"] == 130


def test_fidelity_check_identical():
    idx = pd.period_range("2015-02", periods=130, freq="M")
    rng = np.random.default_rng(9)
    ours = pd.DataFrame(rng.normal(size=(130, 5)), index=idx,
                        columns=[f"F{j+1}" for j in range(5)])
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "her.csv"
        rows = [{"K": 5, "month": str(m), "factor": j + 1,
                 "return_decimal": ours.loc[m, f"F{j+1}"]}
                for m in idx for j in range(5)]
        pd.DataFrame(rows).to_csv(p, index=False)
        res = fidelity_check(ours, p, 5)
        assert res["status"] == "PASS" and res["min_corr"] > 0.999999


def test_bootstrap_identity():
    rng = np.random.default_rng(1)
    x = rng.normal(0.004, 0.01, 131)
    out = block_bootstrap(x, x, x, x, nboot=100)
    assert out["d_sharpe"] == 0 and out["d_sharpe_p_boot"] == 1


# ---- 审查 R1 要求补的反例（P0 捕获器 + 无前视/规格守卫）----

def test_risk_leg_targets_pre_deploy_passthrough():
    """P0-1 反例：t=2005-01-31 有 z 面板行但无风险工件 → passthrough 不抛错。"""
    t = pd.Timestamp("2005-01-31")
    art, permnos, *_ = _toy_art(t)
    # 风险工件只保留部署窗键（删除 t 的 dmed/covf/draw），z 仍在
    art["dmed"] = {}
    art["covf"] = {}
    art["draw"] = {}
    raw = {t: pd.Series([0.5, 0.5, -0.5, -0.5, 0.0, 0.0], index=permnos)}
    zsig = pd.DataFrame(0.5, index=[t], columns=permnos)
    out = risk_leg_targets(art, raw, "minvar", 5, zsig)[t]
    pd.testing.assert_series_equal(out, raw[t])


def test_frozen_outer_four_leg_renorm():
    """P0-2 反例：4 腿 frozen_outer 删 ipca 列重归一；列 ⊆ books 键；热身 NaN 保持。"""
    from ipca_true_experiment import frozen_outer_weights, LEGS4, LEGS5
    idx = pd.date_range("2015-01-30", periods=3, freq="ME")
    base = pd.DataFrame([[0.2, 0.2, 0.2, 0.2, 0.2],
                         [np.nan] * 5,
                         [0.4, 0.1, 0.2, 0.1, 0.2]], index=idx, columns=LEGS5)
    w4 = frozen_outer_weights(base, LEGS4)
    assert list(w4.columns) == LEGS4
    books = {lg: {} for lg in LEGS4}
    assert set(w4.columns) <= set(books)
    np.testing.assert_allclose(w4.iloc[0].to_numpy(), [0.25] * 4, atol=1e-12)
    assert w4.iloc[1].isna().all()
    np.testing.assert_allclose(w4.iloc[2].to_numpy(),
                               np.array([0.4, 0.1, 0.2, 0.1]) / 0.8, atol=1e-12)
    w5 = frozen_outer_weights(base, LEGS5)
    pd.testing.assert_frame_equal(w5, base)


def test_fm_b_training_cutoff():
    """fm_b 只用训练窗标签月；窗外极端收益不得进入 b。"""
    from ipca_true_model import fm_b
    rng = np.random.default_rng(13)
    months = pd.period_range("2001-08", periods=14, freq="M")
    formations = pd.DatetimeIndex([ (m - 1).to_timestamp(how="end") for m in months ])
    rows, labs = [], []
    for k in range(14):
        n = 60
        Z = rng.normal(size=(n, 18))
        y = Z @ np.ones(18) * 0.01 + rng.normal(scale=0.001, size=n)
        if k >= 12:                     # 窗外两月：极端收益
            y = y + 100.0
        for i in range(n):
            rows.append(dict(formation_date=formations[k], permno=i,
                             **{nm: Z[i, j] for j, nm in enumerate(CHARS18)}))
            labs.append(y[i])
    zp = pd.DataFrame(rows)
    labels = pd.Series(labs, index=pd.MultiIndex.from_frame(
        zp[["formation_date", "permno"]]))
    train = months[:12]
    b, nb = fm_b(zp, labels, train)
    assert nb == 12
    np.testing.assert_allclose(b, np.ones(18) * 0.01, atol=0.002)


def test_rolling_D_future_invariance():
    """rolling_D：未来残差扰动不改过去形成月的 D。"""
    rng = np.random.default_rng(17)
    months = pd.period_range("2010-01", periods=80, freq="M")
    eps = pd.DataFrame(rng.normal(size=(80, 3)), index=months, columns=[1, 2, 3])
    formations = pd.DatetimeIndex([m.to_timestamp(how="end") for m in months[60:]])
    D1 = rolling_D(eps, formations)
    eps2 = eps.copy()
    eps2.loc[eps2.index > months[65]] += 50.0
    D2 = rolling_D(eps2, formations)
    t = formations[5]                   # 2015-06，未来扰动在其后
    pd.testing.assert_series_equal(D1.loc[t], D2.loc[t])


def test_new_ipca_frozen_covf():
    """C1：cov=frozen 取 regime 首月 covf，后续月 covf 变化不影响权重。"""
    t0 = pd.Timestamp("2015-01-30")
    t1 = pd.Timestamp("2015-02-27")
    art, permnos, Z, G, covf, draw = _toy_art(t0)
    art["z"][t1] = art["z"][t0]
    art["dmed"][("formal", 5, t1)] = art["dmed"][("formal", 5, t0)]
    art["draw"][("formal", 5, t1)] = art["draw"][("formal", 5, t0)]
    art["covf"][("formal", 5, t1)] = covf * 100.0   # 未来月 covf 巨变
    mu4 = pd.DataFrame(0.1, index=[t0, t1], columns=permnos)
    tg = new_ipca_targets(art, pd.DatetimeIndex([t0, t1]), "4leg", 5, "frozen", mu4)
    np.testing.assert_allclose(tg[t0].to_numpy(), tg[t1].to_numpy(), atol=1e-12)
    tg_roll = new_ipca_targets(art, pd.DatetimeIndex([t0, t1]), "4leg", 5, "rolling", mu4)
    assert not np.allclose(tg_roll[t0].to_numpy(), tg_roll[t1].to_numpy())


def test_hac_regression_missing_month_raises():
    rng = np.random.default_rng(19)
    idx = pd.period_range("2015-02", periods=130, freq="M").to_timestamp(how="end")
    idx = idx.delete(50)                # 缺一个月
    y = pd.Series(rng.normal(size=129), index=idx)
    X = pd.DataFrame({"F1": rng.normal(size=129)}, index=idx)
    try:
        hac_regression(y, X, lags=(4,))
    except ValueError:
        return
    raise AssertionError("missing month must raise")


def main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(fns)} TESTS PASS")


if __name__ == "__main__":
    main()