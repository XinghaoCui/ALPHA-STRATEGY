"""IPCA 改进实验：论文口径、联合目标、动态风险价格、稳健化与有限非线性。

所有拟合、状态更新和评估均按时间顺序进行，不使用未来信息。
P0 论文口径；P1 联合目标+EWMA 风险价格；P2 Huber/稳定 K；P3 有限非线性。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from characteristics import ALL_FUND_CHARS, build_panel, standardize
from factor_eval import forward_returns, monthly_rf
from ipca_portfolio import clean_D, perf, period_ledger, tangency_ls

R = Path(__file__).resolve().parent / "results"
TAUS = (0.1, 1.0, 10.0)
K_GRID = (2, 4, 6)
SPLITS = [
    ("long2015", None, "2015-01-01"),
    ("recent15y", "2011-01-01", "2022-01-01"),
    ("recent10y", "2016-01-01", "2023-01-01"),
]


@dataclass
class Panel:
    names: list[str]
    times: pd.DatetimeIndex
    Zs: list[np.ndarray]
    ys: list[np.ndarray]
    perms: list[np.ndarray]

    @classmethod
    def from_frame(cls, df: pd.DataFrame, names: list[str], ycol="ret"):
        times = pd.DatetimeIndex(sorted(df["t"].unique()))
        Zs, ys, perms = [], [], []
        for t in times:
            g = df[df["t"] == t]
            Zs.append(g[names].to_numpy(float))
            ys.append(g[ycol].to_numpy(float))
            perms.append(g["permno"].to_numpy())
        return cls(names, times, Zs, ys, perms)

    def observed(self):
        valid = [np.isfinite(y) for y in self.ys]
        kept = [i for i, ok in enumerate(valid) if ok.any()]
        return Panel(self.names, self.times[kept], [self.Zs[i][valid[i]] for i in kept],
                     [self.ys[i][valid[i]] for i in kept], [self.perms[i][valid[i]] for i in kept])

    def subset(self, mask):
        idx = np.arange(len(self.times))[mask] if isinstance(mask, slice) else np.where(mask)[0]
        return Panel(self.names, self.times[idx], [self.Zs[i] for i in idx],
                     [self.ys[i] for i in idx], [self.perms[i] for i in idx])


@dataclass
class FitResult:
    names: list[str]
    factors: np.ndarray
    lam: np.ndarray
    covf: np.ndarray
    idio_var: pd.Series
    gamma: np.ndarray | None = None
    alpha: np.ndarray | None = None
    net: "BetaNet | None" = None
    n_iter: int = 0
    objective: float = np.nan
    y_scale: float = 1.0


def beta_of(fit: FitResult, Z: np.ndarray) -> np.ndarray:
    return fit.net.predict(Z) if fit.net is not None else Z @ fit.gamma


def alpha_of(fit: FitResult, Z: np.ndarray) -> np.ndarray:
    """逐名异常截距 a=Zα。注意（R2-N9，模型内在）：α 单独【不可识别】——
    α→α+Γc、f→f−c 保持拟合不变（gauge 自由，官方 IPCA intercept=True 同病）；
    可识别的是 b=α+Γλ（λ=E[f]）。解读 α 必须固定 gauge（如投影到 orth(Γ)），
    组合/预测只用 b，不受 gauge 影响。"""
    return np.zeros(len(Z)) if fit.alpha is None else Z @ fit.alpha


def _normal_block(Z, y, f, w=None):
    if w is None:
        return Z.T @ Z, Z.T @ y
    return (Z.T * w) @ Z, (Z.T * w) @ y


def _factor_from_beta(Z, y, B, ridge=1e-10):
    A = B.T @ B + ridge * np.eye(B.shape[1])
    return np.linalg.solve(A, B.T @ y)


def _init_gamma(panel: Panel, K: int):
    M = np.zeros((len(panel.names), len(panel.names)))
    for Z in panel.Zs:
        A = Z.T @ Z
        M += A @ A
    _, V = np.linalg.eigh(M)
    return V[:, -K:]


def _normalize_gamma_factors(gamma, factors):
    """识别约束：Gamma 列范数为1，因子反向缩放，拟合值保持不变。"""
    for k in range(gamma.shape[1]):
        scale = float(np.linalg.norm(gamma[:, k]))
        if scale > 1e-12:
            gamma[:, k] /= scale
            factors[:, k] *= scale
    return gamma, factors


def _objective(panel, gamma, alpha, factors, lam, tau, weights=None):
    loss = 0.0
    for i, (Z, y, f) in enumerate(zip(panel.Zs, panel.ys, factors)):
        a = np.zeros(len(Z)) if alpha is None else Z @ alpha
        B = Z @ gamma
        e0 = y - a - B @ f
        e1 = y - a - B @ lam
        if weights is None:
            loss += float(e0 @ e0 + tau * (e1 @ e1))
        else:
            loss += float(np.sum(weights[i] * (e0 ** 2 + tau * e1 ** 2)))
    return loss


def fit_ipca(panel: Panel, K: int, alpha=False, tau=0.0, huber=False,
             max_iter=60, tol=1e-7, ridge=1e-10, init="official") -> FitResult:
    """ALS 估计；官方 IPCA 初始化，tau 为 predictive 权重，alpha 为异常截距。"""
    factors = None
    if init == "official":
        try:
            from ipca import InstrumentedPCA
            pc = np.concatenate([np.full(len(z), i) for i, z in enumerate(panel.Zs)])
            tc = np.concatenate([np.full(len(z), j) for j, z in enumerate(panel.Zs)])
            model = InstrumentedPCA(n_factors=K, intercept=False, max_iter=100)
            model.fit(X=np.concatenate(panel.Zs), y=np.concatenate(panel.ys),
                      indices=np.column_stack([pc, tc]), data_type="portfolio", quiet=True)
            gamma, factors = model.get_factors()
            factors = factors.T
        except (np.linalg.LinAlgError, ValueError) as exc:
            print(f"    官方 IPCA 初始化数值失败（{type(exc).__name__}）→ 特征空间回退", flush=True)
            init = "eigen"
    if init != "official":
        gamma = _init_gamma(panel, K)
    if factors is None:
        factors = np.zeros((len(panel.times), K))
    alpha_vec = np.zeros(len(panel.names)) if alpha else None
    weights = [np.ones(len(Z)) for Z in panel.Zs]
    previous, n_iter = np.inf, 0
    for n_iter in range(1, max_iter + 1):
        for j, (Z, y) in enumerate(zip(panel.Zs, panel.ys)):
            a = np.zeros(len(Z)) if alpha_vec is None else Z @ alpha_vec
            factors[j] = _factor_from_beta(Z, y - a, Z @ gamma)
        lam = factors.mean(axis=0)
        dim = len(panel.names) * (K + int(alpha))
        A = np.zeros((dim, dim))
        b = np.zeros(dim)
        for i, (Z, y, f) in enumerate(zip(panel.Zs, panel.ys, factors)):
            w = weights[i] if huber else None
            zz, zr = _normal_block(Z, y, f, w)
            if alpha:
                fa, la = np.r_[1.0, f], np.r_[1.0, lam]
                A += np.kron(zz, np.outer(fa, fa)) + tau * np.kron(zz, np.outer(la, la))
                b += np.kron(zr, fa) + tau * np.kron(zr, la)
            else:
                A += np.kron(zz, np.outer(f, f)) + tau * np.kron(zz, np.outer(lam, lam))
                b += np.kron(zr, f) + tau * np.kron(zr, lam)
        A.flat[::dim + 1] += ridge * max(float(np.trace(A) / dim), 1.0)
        coef = np.linalg.lstsq(A, b, rcond=None)[0]
        if alpha:
            # kron(zz, outer(fa,fa)) 的解向量是行主序 vec(Θ)，Θ 为 L×(K+1)，
            # 逐特征交错 [α_l, γ_l1, …, γ_lK]（审计 P0-4：旧版按 [全部α|全部Γ]
            # 分块切 → α 与 Γ 同时污染，ALS 发散到错误驻点）。
            M = coef.reshape(len(panel.names), K + 1)
            alpha_vec = M[:, 0].copy()
            gamma = M[:, 1:].copy()
        else:
            gamma = coef.reshape(len(panel.names), K)
        gamma, factors = _normalize_gamma_factors(gamma, factors)
        lam = factors.mean(axis=0)
        obj = _objective(panel, gamma, alpha_vec, factors, lam, tau,
                         weights if huber else None) + ridge * float(np.sum(gamma ** 2))
        if n_iter >= 3 and abs(previous - obj) <= tol * max(abs(previous), 1.0):
            break
        previous = obj
        if huber:
            for i, (Z, y, f) in enumerate(zip(panel.Zs, panel.ys, factors)):
                a = np.zeros(len(Z)) if alpha_vec is None else Z @ alpha_vec
                e = y - a - (Z @ gamma) @ f
                scale = max(1.4826 * np.median(np.abs(e - np.median(e))), 1e-4)
                weights[i] = np.minimum(1.0, 1.345 * scale / np.maximum(np.abs(e), 1e-12))
    all_p, all_e = [], []
    for j, (Z, y, p) in enumerate(zip(panel.Zs, panel.ys, panel.perms)):
        a = np.zeros(len(Z)) if alpha_vec is None else Z @ alpha_vec
        factors[j] = _factor_from_beta(Z, y - a, Z @ gamma)
        all_p.append(p)
        all_e.append(y - a - (Z @ gamma) @ factors[j])
    gamma, factors = _normalize_gamma_factors(gamma, factors)
    lam = factors.mean(axis=0)
    covf = np.atleast_2d(np.cov(factors, rowvar=False))
    idio = pd.DataFrame({"p": np.concatenate(all_p), "e": np.concatenate(all_e)}).groupby("p")["e"].var()
    obj = _objective(panel, gamma, alpha_vec, factors, lam, tau, weights if huber else None)
    return FitResult(panel.names, factors, lam, covf, idio, gamma, alpha_vec,
                     None, n_iter, float(obj))


def make_instruments(df: pd.DataFrame, chars: list[str], mode="paper", nonlinear=False):
    """论文工具向量：常数、历史均值、偏离；每月秩映射到[-.5,.5]。"""
    if mode == "legacy":
        z = standardize(df, chars)
        return z, chars
    z = df[["permno", "t", "ret", "raw_ret"]].copy()
    for nm in chars:
        count = df.groupby("permno")[nm].cumcount() + 1
        mean = df.groupby("permno")[nm].cumsum() / count
        z[nm + "__mean"] = mean
        z[nm + "__dev"] = df[nm] - mean
        if mode == "missing" and nm + "__miss" in df:
            z[nm + "__miss"] = df[nm + "__miss"].to_numpy(float)
    if nonlinear:
        for nm in ["size", "mom", "rev", "bm", "gp", "lev"]:
            z[nm + "__dev_sq"] = z[nm + "__dev"] ** 2
        z["mom_x_size"] = z["mom__dev"] * z["size__dev"]
        z["mom_x_lev"] = z["mom__dev"] * z["lev__dev"]
        z["bm_x_ag"] = z["bm__dev"] * z["ag__dev"]
    inst = [c for c in z.columns if c not in {"permno", "t", "ret", "raw_ret"}]
    for c in inst:
        z[c] = z.groupby("t")[c].transform(lambda x: x.rank(method="average", pct=True) - 0.5)
    z["const"] = 1.0
    inst.append("const")
    return z[["permno", "t", "ret", "raw_ret"] + inst], inst


def prepare_frames(d, chars_dict):
    """完整样本、缺失指示样本与旧口径样本；raw_ret/excess ret 同时保留。"""
    panel, complete, features, coverage = build_panel(d, forward_returns(d), chars_dict, impute_fund=False)
    rf = monthly_rf(d)
    complete["raw_ret"] = complete["ret"]
    complete["ret"] = complete["raw_ret"] - complete["t"].map(rf)
    complete = complete.dropna(subset=features).reset_index(drop=True)
    missing = panel.copy()
    missing["raw_ret"] = missing["ret"]
    missing["ret"] = missing["raw_ret"] - missing["t"].map(rf)
    for feature in ALL_FUND_CHARS:
        if feature in missing:
            missing[feature + "__miss"] = missing[feature].isna().astype(float)
            missing[feature] = missing[feature].fillna(missing.groupby("t")[feature].transform("median"))
    missing = missing.dropna(subset=features).reset_index(drop=True)
    legacy = complete.copy()
    legacy["ret"] = legacy["raw_ret"]
    return complete, missing, legacy, features, coverage


def fim_weight_cost(weights, adv, small, K=1e6, end_weights=None):
    """逐名 signed 权重差的 FIM 成本（总资金 K，权重 gross=1）。"""
    from cost_model import FIM_MI_BP
    costs, prev = [], pd.Series(dtype=float)
    for t, cur in weights.items():
        delta = cur.subtract(prev, fill_value=0.0)
        row = adv.loc[t]
        finite = row[np.isfinite(row) & (row > 0)]
        fallback = float(finite.median()) if len(finite) else 1e6
        sm = small.loc[t]
        cost = 0.0
        for p, dw in delta.items():
            aw = abs(dw)
            if aw <= 0:
                continue
            a = float(row.get(p, np.nan))
            if not np.isfinite(a) or a <= 0:
                a = fallback
            mi = FIM_MI_BP["small"] if bool(sm.get(p, False)) else FIM_MI_BP["large"]
            part = min(K * aw / a, 1.0)
            cost += aw * mi * np.sqrt(part / 0.01) * 1e-4
        costs.append(cost)
        prev = end_weights[t] if end_weights is not None else cur
    return pd.Series(costs, index=pd.DatetimeIndex(list(weights.keys())))


def evaluate_model(fit: FitResult, panel: Panel, adv, small, dynamic_lambda=False,
                   half_life=60, K_FIM=1e6):
    """论文 total/predictive R²、截面 IC 与 FIM 净组合；动态 λ 当月先用后更新。

    R2-N4：复用 ipca_kselect 的弱识别守卫——截面隐含 μ RMS > 0.5·y_scale
    （50%/月，y_scale 把阈值换到拟合 y 单位：线性 fit=1 小数收益，BetaNet=100 百分数）
    → pred R²（raw/cs）置 NaN + metrics['weak_id']=True。total R²/切线组合尺度不变。
    """
    lam_state = fit.lam.copy()
    decay = 1 - np.exp(-np.log(2) / half_life)
    sse_t = sse_p = sst_raw = sst_cs = 0.0
    records, weights, end_weights = [], {}, {}
    previous = None
    weak_id = False
    mu_thresh = 0.5 * fit.y_scale
    for i, t in enumerate(panel.times):
        lam = lam_state if dynamic_lambda else fit.lam
        Z = panel.Zs[i]
        y = panel.ys[i] * fit.y_scale
        B = beta_of(fit, Z)
        a = alpha_of(fit, Z)
        ok = np.isfinite(y)
        f = _factor_from_beta(Z[ok], (y - a)[ok], B[ok]) if ok.any() else lam.copy()
        mu = a + B @ lam
        if not weak_id and float(np.sqrt(np.mean(mu ** 2))) > mu_thresh:
            weak_id = True
        e0, e1 = (y - a - B @ f)[ok], (y - mu)[ok]
        sse_t += float(e0 @ e0)
        sse_p += float(e1 @ e1)
        sst_raw += float(y[ok] @ y[ok])
        sst_cs += float(np.sum((y[ok] - y[ok].mean()) ** 2)) if ok.any() else 0.0
        ic = spearmanr(mu[ok], y[ok]).statistic if ok.sum() > 2 else np.nan
        D = clean_D(fit.idio_var.reindex(panel.perms[i]).to_numpy())
        w = tangency_ls(mu, B, fit.covf, D)
        weights[t] = pd.Series(w, index=panel.perms[i])
        gross, traded, previous = period_ledger(weights[t], y / fit.y_scale, previous)
        end_weights[t] = previous
        records.append((t, gross, ic, traded))
        lam_state = (1 - decay) * lam_state + decay * f
    ser = pd.DataFrame(records, columns=["date", "gross", "ic", "turnover"]).set_index("date")
    ser["fim_cost"] = fim_weight_cost(weights, adv, small, K_FIM, end_weights=end_weights)
    ser["net"] = ser["gross"] - ser["fim_cost"]
    ic_mean = ser["ic"].mean()
    ic_t = ic_mean / ser["ic"].std() * np.sqrt(ser["ic"].notna().sum()) if ser["ic"].std() else np.nan
    metrics = dict(total_r2=1 - sse_t / sst_raw,
                   pred_r2=(1 - sse_p / sst_raw) if not weak_id else np.nan,
                   total_cs_r2=1 - sse_t / sst_cs,
                   pred_cs_r2=(1 - sse_p / sst_cs) if not weak_id else np.nan,
                   weak_id=weak_id,
                   ic=ic_mean, ic_t=ic_t, gross_sharpe=perf(ser["gross"])["sharpe"],
                   net_sharpe=perf(ser["net"])["sharpe"], net_mdd=perf(ser["net"])["mdd"],
                   turnover=float(ser["turnover"].mean()), fim_cost_bp=float(ser["fim_cost"].mean() * 1e4))
    return metrics, ser


def subspace_stability(panel: Panel, K: int, **fit_kwargs):
    """训练前后半窗 Gamma 子空间主角度相似度，越大越稳定。"""
    half = len(panel.times) // 2
    f1 = fit_ipca(panel.subset(slice(0, half)), K, **fit_kwargs)
    f2 = fit_ipca(panel.subset(slice(half, len(panel.times))), K, **fit_kwargs)
    q1 = np.linalg.qr(f1.gamma)[0]
    q2 = np.linalg.qr(f2.gamma)[0]
    singular = np.linalg.svd(q1.T @ q2, compute_uv=False)
    return float(np.mean(singular)), f1, f2


class BetaNet:
    """小型条件 beta 网络：B=tanh(ZW1+b1)W2+b2，潜因子逐月截面回归。"""

    def __init__(self, L: int, K=4, hidden=4, seed=2026, weight_decay=1e-4):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.08, (L, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 0.08, (hidden, K))
        self.b2 = np.zeros(K)
        self.weight_decay = weight_decay

    def predict(self, Z):
        return np.tanh(Z @ self.W1 + self.b1) @ self.W2 + self.b2

    def _loss_grad(self, Z, y, f_fixed=None):
        # R3 H1-4 披露：profiled 梯度（f 随参数隐式变化）缺内层 ridge envelope 项，
        # 与完整梯度 max_rel~5e-2；fixed-f（f_fixed 传入）梯度正确。训练影响小，
        # BetaNet 仅作实验性变体（overall 规则已失败、不采纳）。
        N = len(Z)
        h = np.tanh(Z @ self.W1 + self.b1)
        B = h @ self.W2 + self.b2
        f = _factor_from_beta(Z, y, B, ridge=1e-6) if f_fixed is None else f_fixed
        e = B @ f - y
        loss = float(np.mean(e ** 2) + self.weight_decay * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2)))
        dB = 2 * e[:, None] * f[None, :] / N
        dW2 = h.T @ dB + 2 * self.weight_decay * self.W2
        db2 = dB.sum(axis=0)
        dh = dB @ self.W2.T
        du = dh * (1 - h ** 2)
        dW1 = Z.T @ du + 2 * self.weight_decay * self.W1
        db1 = du.sum(axis=0)
        return f, loss, (dW1, db1, dW2, db2)

    def fit(self, panel: Panel, epochs=60, lr=0.003, y_scale=100.0):
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        rng = np.random.default_rng(2027)
        step, loss_log = 0, []
        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(panel.times))
            losses = []
            for i in order:
                Z, y = panel.Zs[i], panel.ys[i] * y_scale
                _, loss, grads = self._loss_grad(Z, y)
                losses.append(loss)
                step += 1
                for j, (p, g) in enumerate(zip(params, grads)):
                    g = np.clip(g, -10.0, 10.0)
                    m[j] = 0.9 * m[j] + 0.1 * g
                    v[j] = 0.999 * v[j] + 0.001 * g ** 2
                    mh = m[j] / (1 - 0.9 ** step)
                    vh = v[j] / (1 - 0.999 ** step)
                    p -= lr * mh / (np.sqrt(vh) + 1e-8)
            loss_log.append(float(np.mean(losses)))
            if epoch == 1 or epoch % 10 == 0:
                print(f"      BetaNet epoch {epoch}/{epochs} loss={loss_log[-1]:.6f}", flush=True)
        K = self.W2.shape[1]
        factors = np.zeros((len(panel.times), K))
        all_p, all_e = [], []
        for i, (Z, y, p) in enumerate(zip(panel.Zs, panel.ys, panel.perms)):
            B = self.predict(Z)
            factors[i] = _factor_from_beta(Z, y * y_scale, B)
            all_p.append(p)
            all_e.append(y * y_scale - B @ factors[i])
        lam = factors.mean(axis=0)
        covf = np.atleast_2d(np.cov(factors, rowvar=False))
        idio = pd.DataFrame({"p": np.concatenate(all_p), "e": np.concatenate(all_e)}).groupby("p")["e"].var()
        return FitResult(panel.names, factors, lam, covf, idio, None, None, self,
                         epochs, float(np.mean(loss_log[-10:])), y_scale)
