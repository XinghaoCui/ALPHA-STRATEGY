"""exp_combo_methods 运行前可信性闸门（变异测试，负责人「先审代码再跑/闸门非充分需独立反例」）。

T1 滚动 iv 权重无前视：扰动 >t 的未来收益，t 月权重不变。
T2 ERC 真·风险平价：解出的权重各腿风险贡献 RC_i=w_i(Σw)_i 近似相等。
T3 ML 训练无前视：扰动目标月 >=t 的未来收益，t 月预测权重不变（训练只用目标月<t）。
T4 apply_w 加权正确：组合收益=Σ w_i·leg_i（手工核对）。
M1/M2 变异反例：故意引入前视（iv 用全样本含未来 / ML 训练含目标月>=t），闸门必须失败→证明非空。
用法：py probe_combo_audit.py
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from exp_combo_methods import rolling_alloc, erc_weights, rolling_ml, apply_w, make_xy, LEGS


def synth(n=120, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2010-01-31", periods=n, freq="ME")
    return pd.DataFrame(rng.normal(0.005, 0.03, (n, len(LEGS))), index=idx, columns=LEGS)


def t1_no_lookahead_iv():
    legs = synth()
    W = rolling_alloc(legs, "iv", warmup=60, reest=6)
    k = 80
    pert = legs.copy()
    pert.iloc[k + 1:] = pert.iloc[k + 1:] + 5.0     # 只改未来
    Wp = rolling_alloc(pert, "iv", warmup=60, reest=6)
    assert np.allclose(W.iloc[k].values, Wp.iloc[k].values, equal_nan=True), "T1: iv 权重泄漏未来"
    print("T1 PASS 滚动 iv 权重无前视")


def t2_erc_equal_rc():
    legs = synth()
    cov = LedoitWolf().fit(legs.tail(60).values).covariance_
    w = erc_weights(cov)
    rc = w * (cov @ w)
    assert abs(w.sum() - 1) < 1e-6, "T2: ERC 权重和≠1"
    assert (rc.max() - rc.min()) / rc.mean() < 1e-3, f"T2: RC 不等 {rc}"
    print(f"T2 PASS ERC 风险贡献相等（相对极差 {(rc.max()-rc.min())/rc.mean():.2e}）")


def t3_no_lookahead_ml():
    legs = synth()
    W = rolling_ml(legs, "rf", warmup=60, reest=6)
    k = 90
    pert = legs.copy()
    pert.iloc[k + 1:] = pert.iloc[k + 1:] + 5.0     # 改未来（含目标月>=k）
    Wp = rolling_ml(pert, "rf", warmup=60, reest=6)
    assert np.allclose(W.iloc[k].values, Wp.iloc[k].values, equal_nan=True), "T3: ML 权重泄漏未来"
    print("T3 PASS ML 训练/预测无前视（扰动未来）")


def t3b_same_month_no_lookahead():
    """P0-2 加固：扰动【当月 k】收益 → W[k] 必须不变（预测用 X.iloc[k-1]，不含当月）。
    旧版 X.iloc[k] 含当月 legs[k]，W[k] 乘回 legs[k]＝同期前视，此反例可抓。"""
    legs = synth()
    W = rolling_ml(legs, "rf", warmup=60, reest=6)
    k = 90
    pert = legs.copy()
    pert.iloc[k] = pert.iloc[k] + 5.0               # 只改当月 k
    Wp = rolling_ml(pert, "rf", warmup=60, reest=6)
    assert np.allclose(W.iloc[k].values, Wp.iloc[k].values, equal_nan=True), "T3b: ML 同期前视（W[k]依赖legs[k]"
    print("T3b PASS ML 预测不含当月（扰动当月 k → W[k] 不变）")


def t4_apply_w():
    legs = synth()
    W = pd.DataFrame(0.2, index=legs.index, columns=legs.columns)
    s = apply_w(legs, W)
    manual = legs.mul(0.2).sum(axis=1)
    assert np.allclose(s.values, manual.values), "T4: apply_w 加权错误"
    print("T4 PASS apply_w 加权正确")


def m1_mutate_iv_fullsample():
    """变异：iv 用全样本 std（含未来）→ T1 必须失败。"""
    legs = synth()

    def bad_iv(legs, warmup=60, reest=6):
        sd = legs.std()                              # 全样本含未来（故意前视）
        inv = 1.0 / sd
        w = (inv / inv.sum()).values
        W = pd.DataFrame(np.nan, index=legs.index, columns=legs.columns)
        for k in range(warmup, len(legs)):
            W.iloc[k] = w
        return W

    W = bad_iv(legs); k = 80
    pert = legs.copy(); pert.iloc[k + 1:] += 5.0
    Wp = bad_iv(pert)
    leaked = not np.allclose(W.iloc[k].values, Wp.iloc[k].values)
    assert leaked, "M1: 闸门空！全样本 iv 前视未被检出"
    print("M1 PASS 变异（全样本 iv）被闸门检出 → 闸门非空")


def m2_mutate_ml_includes_future():
    """变异：ML 训练含目标月>=t → T3 必须失败。"""
    legs = synth()
    X, Y = make_xy(legs)

    def bad_ml(legs, warmup=60, reest=6):
        X, Y = make_xy(legs)
        idx = legs.index
        W = pd.DataFrame(np.nan, index=idx, columns=legs.columns)
        from sklearn.ensemble import RandomForestRegressor
        model = None
        for k in range(len(idx)):
            if k < warmup:
                continue
            if model is None or (k - warmup) % reest == 0:
                t = idx[k]
                mask = Y.index <= t                  # 变异：含目标月==t（前视）
                Xtr = X.loc[mask].dropna(); Ytr = Y.loc[Xtr.index].dropna()
                common = Xtr.index.intersection(Ytr.index)
                if len(common) >= 36:
                    model = RandomForestRegressor(n_estimators=60, max_depth=3,
                                                  min_samples_leaf=8, random_state=3)
                    model.fit(Xtr.loc[common].values, Ytr.loc[common].values)
            if model is not None and np.isfinite(X.iloc[k].values).all():
                pred = model.predict(X.iloc[k].values.reshape(1, -1))[0]
                pos = np.clip(pred, 0, None)
                W.iloc[k] = pos / pos.sum() if pos.sum() > 0 else 0.2
        return W

    W = bad_ml(legs); k = 90
    pert = legs.copy(); pert.iloc[k + 1:] += 5.0
    Wp = bad_ml(pert)
    leaked = not np.allclose(W.iloc[k].values, Wp.iloc[k].values)
    assert leaked, "M2: 闸门空！ML 含未来目标未被检出"
    print("M2 PASS 变异（ML 含未来目标）被闸门检出 → 闸门非空")


def m3_mutate_ml_same_month():
    """变异（P0-2）：预测用 X.iloc[k]（含当月 legs[k]）→ T3b 必须失败。"""
    legs = synth()

    def bad_ml_same(legs, warmup=60, reest=6):
        X, Y = make_xy(legs)
        idx = legs.index
        W = pd.DataFrame(np.nan, index=idx, columns=legs.columns)
        from sklearn.ensemble import RandomForestRegressor
        model = None
        for k in range(len(idx)):
            if k < warmup:
                continue
            if model is None or (k - warmup) % reest == 0:
                t = idx[k]
                mask = Y.index < t
                Xtr = X.loc[mask].dropna(); Ytr = Y.loc[Xtr.index].dropna()
                common = Xtr.index.intersection(Ytr.index)
                if len(common) >= 36:
                    model = RandomForestRegressor(n_estimators=60, max_depth=3,
                                                  min_samples_leaf=8, random_state=3)
                    model.fit(Xtr.loc[common].values, Ytr.loc[common].values)
            if model is not None and np.isfinite(X.iloc[k].values).all():
                pred = model.predict(X.iloc[k].values.reshape(1, -1))[0]   # 变异：X.iloc[k] 含当月
                pos = np.clip(pred, 0, None)
                W.iloc[k] = pos / pos.sum() if pos.sum() > 0 else 0.2
        return W

    W = bad_ml_same(legs); k = 90
    pert = legs.copy(); pert.iloc[k] += 5.0          # 只改当月 k
    Wp = bad_ml_same(pert)
    leaked = not np.allclose(W.iloc[k].values, Wp.iloc[k].values)
    assert leaked, "M3: 闸门空！ML 同期前视未被检出"
    print("M3 PASS 变异（ML 同期前视 X.iloc[k]）被闸门检出 → 闸门非空")


if __name__ == "__main__":
    from probe_freq_audit import test_monthly_path
    test_monthly_path()
    t1_no_lookahead_iv()
    t2_erc_equal_rc()
    t3_no_lookahead_ml()
    t3b_same_month_no_lookahead()
    t4_apply_w()
    m1_mutate_iv_fullsample()
    m2_mutate_ml_includes_future()
    m3_mutate_ml_same_month()
    print("=== 全部闸门通过（含 3 个独立变异反例）===")
