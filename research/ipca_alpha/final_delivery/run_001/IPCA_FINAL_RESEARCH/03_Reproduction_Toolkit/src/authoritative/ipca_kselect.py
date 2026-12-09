"""IPCA 因子数 K 选择：训练/验证/测试三段，验证集选 K，测试集诚实评估。

回答负责人："你做 IPCA 时预设因子数是多少？能否用恰当的训练/测试集找到最好的 K？"
  - 旧代码 K=4 硬编码（ipca_run.py / ipca_portfolio.py），从未调过。
  - 本脚本：K=1..L 网格（L=8 特征）。在 VALIDATION 上选 K（OOS 切线净夏普 + 预测 R²），
    在 TEST 上评估选中的 K*。**不在 test 上选 K**（否则=数据窥探）。

关键洞察（为什么 K 网格有意义）：
  μ_IPCA = β'λ = (Γ'z)'λ = z'(Γλ) = z'b，对特征 z 线性，b=Γλ 的秩 ≤ min(K,L)。
  K=L 时 Γ 方阵 → b 无约束 → μ 退化为常规 OLS/Fama-MacBeth。K 网格从秩1 插值到无约束，
  正好检验"低秩限制"是否带来样本外好处（IPCA 卖点是低秩条件【风险】载荷，不是更准的 μ）。

两个 OOS 判据（都用 train 拟合的 Γ）：
  1) 决策判据：验证集切线组合净夏普（max-Sharpe 多空，含成本）→ 选 K*。
  2) 风险模型判据：验证集【预测】R²（ŷ=ZΓ·λ_train，真 OOS）。另报 total R²
     （测试月实现 f 的横截面拟合度，KPS total 口径）——身份不同，绝不混用
     （审计 P0-5：旧版把 total 误标预测并用于 K*_R²，已修复；K*_R² 只用 pred）。
     交叉校验用独立 lstsq 实现（官方 predictOOS 对所有 K 有 np.diag 维度 bug）。

三段：[train_fit …… | val 36mo | test ……]。网格搜索本身是多重检验 → 见 deflated Sharpe
（Bailey-López de Prado 2014）；K* 的测试夏普是诚实 OOS 估计，但仍须过 AGENT.md §9 四关。

用法：py ipca_kselect.py [--univ 3000] [--splits 2015-01-01 2010-01-01] [--val 36] [--kmax 8]
结果（派生，无原始授权数据）-> results/ipca_kselect_*。中文标签。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from ipca import InstrumentedPCA
from ipca_portfolio import period_ledger, tangency_ls, clean_D, fm_ols_b, perf, CHARS, RESULTS
from factors import prepare
from factor_eval import forward_returns_delayed, COST
from characteristics import all_chars, build_panel, standardize
from labels_zh import zh
from walkforward_protocol import return_realization_dates


def fit_ipca(train, nm, K, max_iter):
    """在 train_fit 上拟合 IPCA(K)，返回 model/Γ/λ/cov_f/每股 idio 方差 Ds。"""
    pc, _ = pd.factorize(train["permno"], sort=True)
    tc, _ = pd.factorize(train["t"], sort=True)
    X = train[nm].to_numpy(float)
    y = train["ret"].to_numpy(float)
    idx = np.column_stack([pc, tc])
    model = InstrumentedPCA(n_factors=K, intercept=False, max_iter=max_iter)
    model.fit(X=X, y=y, indices=idx, data_type="portfolio", quiet=True)
    Gamma, Factors = model.get_factors()
    # R2-N6 同口径（ipca_full 已有）：非有限 Γ/F 显式失败 → run_split 捕获跳过该 K，
    # 绝不带 NaN 进 oos_eval 静默毒化 R²/组合。
    if not (np.isfinite(Gamma).all() and np.isfinite(Factors).all()):
        raise ValueError("Γ/F 含非有限值（病态拟合）")
    lam = Factors.mean(axis=1)
    covf = np.atleast_2d(np.cov(Factors))   # K=1 时 np.cov 返回 0 维标量，须升为 (1,1)
    fit = np.einsum("nk,kn->n", X @ Gamma, Factors[:, tc])
    eps = y - fit
    Ds = pd.DataFrame({"p": train["permno"].values, "e": eps}).groupby("p")["e"].var()
    return model, Gamma, lam, covf, Ds


def d_to_master(Ds, master, mpos):
    D = np.full(len(master), np.nan)
    for p, v in Ds.items():
        if p in mpos:
            D[mpos[p]] = v
    return clean_D(D)


def oos_eval(zsub, months, Gamma, lam, covf, D_master, mpos, nm, model=None,
             crosscheck=False):
    """逐月 OOS：切线组合收益/换手/集中度 + 两个身份不同的 R²（审计 P0-5 修复）。

    严格用 train 的 Γ/λ/cov_f/D。组合权重 mu=beta@lam_train 无前视。
      total R²：测试月截面用实现收益 y_t 重估因子 f_oos 再拟合 y_t —— 这是
                样本内横截面拟合度（风险模型解释力，KPS total R² 口径），
                【不是】预测力；旧版误标"预测R²"并用于 K*_R² 选择。
      pred R² ：ŷ = (ZΓ)·λ_train（训练期风险价格，E[f|train]），对实现 y_t 的
                真正样本外预测 R²。K*_R² 只用 pred。
    返回 (rets, to_mean, r2_total, r2_pred, concentration, weak_id)。
    weak_id=True 时 pred R²=NaN，且调用方必须把该 K 排除出 K* 决策（R2-N4：
    守卫既护指标也护决策；total R²/切线组合对 μ 尺度不变，不受影响）。
    """
    rets, tos, conc, used = [], [], [], []
    sse, sst = 0.0, 0.0
    sse_pred = 0.0
    prev = None
    checked = False
    # 弱识别守卫（R2-N4 重新校准）：K 接近 L 时 ALS 可落到病态解——Γ 虽单位化，
    # 因子均值 λ 爆至 ~12/月（K=14 实测），隐含 μ=z'(Γλ) 达 1200%/月。
    # 旧守卫 rms(Γλ)>0.5 等价于 ‖Γλ‖>0.5·√L（L=18 → 截面阈值 212%/月，松 √L 倍）；
    # gnorm 比在官方 Γ 正交归一下恒≡1＝死代码。现直接用【截面隐含 μ 的 RMS】>0.5
    # （50%/月，远超真实月收益量级；z 逐月标准化 → rms(z'b)≈‖b‖，无 √L 歧义），
    # 辅以 Γ'Z'ZΓ 条件数 >1e12 作病态兜底。正常 K（|λ|~0.004）rms(μ)~0.01-0.05 无误伤。
    weak_id = False
    for t in months:
        g = zsub[zsub["t"] == t]
        if len(g) < 100:
            continue
        p_t = g["permno"].to_numpy()
        it = np.array([mpos[p] for p in p_t])
        z_t = g[nm].to_numpy(float)
        y_t = g["ret"].to_numpy(float)
        # R2-N6：面板必须 complete-case（build_panel 保证）。NaN-Z 会毒化双 R²
        # 与组合权重——显式跳过+告警，绝不静默让 NaN 传播进 sse/sst。
        if not np.isfinite(z_t).all():
            print(f"    [警告] oos_eval {t.date()}: Z 含非有限值，跳过该月"
                  f"（面板应 complete-case，检查上游 build_panel）", flush=True)
            continue
        if np.isfinite(y_t).sum() < 50:
            # A target may still be formable near the data boundary, but its
            # delayed next-close outcome is not yet fully observed and cannot
            # enter validation or performance statistics.
            continue
        used.append(t)
        beta = z_t @ Gamma
        mu = beta @ lam
        if not weak_id and float(np.sqrt(np.mean(mu ** 2))) > 0.5:
            weak_id = True
        w = tangency_ls(mu, beta, covf, D_master[it])
        cur = pd.Series(w, index=p_t)
        gross, traded, prev = period_ledger(cur, y_t, prev)
        rets.append(gross)
        tos.append(traded)
        conc.append((float(np.abs(w).max()), float(1 / np.sum(w ** 2))))
        ZG = z_t @ Gamma
        ok = np.isfinite(y_t)
        # total R²（横截面拟合，实现 f）：f_oos 由同月 y_t 估 → 非预测。
        # R2-N6：NaN-y 置 0 进 Numer（ok 掩码只作用于 sse/sst），否则 Numer→f_oos→ypred
        # 全 NaN，ok 掩码也救不回 total R²。
        y0 = np.where(ok, y_t, 0.0)
        if not ok.any():
            continue
        Denom = ZG[ok].T @ ZG[ok]
        if not weak_id:
            try:
                cond = float(np.linalg.cond(Denom))
            except np.linalg.LinAlgError:
                cond = np.inf
            if not np.isfinite(cond) or cond > 1e12:
                weak_id = True
        Numer = Gamma.T @ (z_t.T @ y0)
        f_oos = np.linalg.solve(Denom + 1e-10 * np.eye(Gamma.shape[1]), Numer)
        ypred = ZG @ f_oos
        sse += float(np.sum((y_t[ok] - ypred[ok]) ** 2))
        sst += float(np.sum((y_t[ok] - y_t[ok].mean()) ** 2))
        # pred R²（真预测）：只用 train λ，绝不接触测试月 y_t
        ypred_pred = ZG @ lam
        sse_pred += float(np.sum((y_t[ok] - ypred_pred[ok]) ** 2))
        if crosscheck and not checked:
            checked = True
            # 独立交叉校验（审计 P1-P）：官方 predictOOS 对所有 K 都有 np.diag
            # 维度 bug（(N,K)@(K,1)→min(N,K) 元素），不可用作校验；旧版只打印
            # 长度从不 assert＝虚假保证。改用 lstsq（独立数值路径）逐元素比对。
            f_chk = np.linalg.lstsq(ZG[ok], y_t[ok], rcond=None)[0]
            y_chk = ZG[ok] @ f_chk
            assert len(y_chk) == int(ok.sum()), "交叉校验长度必须==N_ok"
            np.testing.assert_allclose(y_chk, ypred[ok], rtol=1e-6, atol=1e-8)
            print(f"    [R²交叉校验 {t.date()}] total ŷ 与 lstsq 独立实现逐元素一致"
                  f"（长度={len(y_chk)}）✓", flush=True)
    r = pd.Series(rets, index=pd.DatetimeIndex(used), name="ret")
    to_mean = pd.Series(tos, index=r.index, name="turnover")
    r2_total = 1 - sse / sst if sst > 0 else np.nan
    r2_pred = (1 - sse_pred / sst if sst > 0 else np.nan) if not weak_id else np.nan
    cm = np.mean(conc, axis=0) if conc else (np.nan, np.nan)
    return r, to_mean, r2_total, r2_pred, cm, weak_id


def baselines_test(test, months_test, d, chars):
    """测试月简单基线：等权/市值权/动量多空（毛+净，含实际换手）。"""
    keys = ["等权", "市值权", "动量多空"]
    series = {k: [] for k in keys}
    tos = {k: [] for k in keys}
    prev = {k: None for k in keys}
    used = []
    for t in months_test:
        g = test[test["t"] == t]
        if len(g) < 100:
            continue
        p_t = g["permno"].to_numpy()
        y_raw = g["ret"].to_numpy(float)
        if np.isfinite(y_raw).sum() < 50:
            continue
        used.append(t)
        y_t = np.nan_to_num(y_raw, nan=0.0)
        mc = d.mcap.loc[t].reindex(p_t).to_numpy(float)
        mom_t = chars["mom"].loc[t].reindex(p_t).to_numpy(float)
        q = pd.qcut(pd.Series(mom_t).rank(method="first"), 10, labels=False).to_numpy()
        wdict = {"等权": np.ones(len(g)) / len(g),
                 "市值权": mc / np.nansum(mc),
                 "动量多空": None}
        series["等权"].append(float(y_t.mean()))
        series["市值权"].append(float(wdict["市值权"] @ y_t))
        lw = np.where(q == 9, 1.0 / max((q == 9).sum(), 1), 0.0)
        sw = np.where(q == 0, -1.0 / max((q == 0).sum(), 1), 0.0)
        wdict["动量多空"] = lw + sw
        series["动量多空"].append(float(wdict["动量多空"] @ y_t))
        for k in keys:
            cur = pd.Series(wdict[k], index=p_t)
            _, traded, prev[k] = period_ledger(cur, y_t, prev[k])
            tos[k].append(traded)
    idx = pd.DatetimeIndex(used)
    rets = pd.DataFrame({k: pd.Series(v, index=idx) for k, v in series.items()})
    to_mean = {k: pd.Series(v, index=idx) for k, v in tos.items()}
    return rets, to_mean


def run_split(z, nm, master, mpos, d, chars, split, args):
    split_ts = pd.Timestamp(split)
    val_start = split_ts - pd.DateOffset(months=args.val)
    realised = return_realization_dates(d.rebal, d.close.index, lag=1)
    validation_decision = d.rebal[d.rebal >= val_start][0]
    test_decision = d.rebal[d.rebal >= split_ts][0]
    known_for_validation = z["t"].map(realised).le(validation_decision)
    known_for_test = z["t"].map(realised).le(test_decision)
    train_fit = z[(z["t"] < val_start) & known_for_validation].dropna(subset=["ret"]).reset_index(drop=True)
    val = z[(z["t"] >= val_start) & (z["t"] < split_ts) & known_for_test].reset_index(drop=True)
    test = z[z["t"] >= split_ts].reset_index(drop=True)
    months_val = sorted(val["t"].unique())
    months_test = sorted(test["t"].unique())
    tag = split.replace("-", "")
    print(f"\n========== 切分 {split}：train_fit {train_fit['t'].nunique()} 月 "
          f"(<{val_start.date()}) | val {len(months_val)} 月 | test {len(months_test)} 月 "
          f"==========", flush=True)
    b_ols = fm_ols_b(train_fit, nm)

    grid, test_rets, test_tos, models = [], {}, {}, {}
    for K in range(1, args.kmax + 1):
        try:
            model, Gamma, lam, covf, Ds = fit_ipca(train_fit, nm, K, args.max_iter)
        except Exception as e:
            print(f"  K={K} 拟合失败：{e}", flush=True)
            continue
        D_master = d_to_master(Ds, master, mpos)
        vr, vto, vr2t, vr2p, vcm, vweak = oos_eval(val, months_val, Gamma, lam, covf,
                                                  D_master, mpos, nm, model=model,
                                                  crosscheck=(K == 1))
        tr, tto, tr2t, tr2p, tcm, tweak = oos_eval(test, months_test, Gamma, lam, covf,
                                                  D_master, mpos, nm)
        vs, vns = perf(vr), perf(vr - 2 * COST * vto)
        ts, tns = perf(tr), perf(tr - 2 * COST * tto)
        grid.append(dict(K=K, val_sharpe=vs["sharpe"], val_netsharpe=vns["sharpe"],
                         val_total_r2=vr2t, val_pred_r2=vr2p, val_to=vto.mean(),
                         test_sharpe=ts["sharpe"], test_netsharpe=tns["sharpe"],
                         test_total_r2=tr2t, test_pred_r2=tr2p,
                         test_ann=ts["ann"], test_mdd=ts["mdd"],
                         test_to=tto.mean(), test_maxw=tcm[0], test_effN=tcm[1],
                         val_weak_id=vweak, test_weak_id=tweak))
        test_rets[K], test_tos[K] = tr, tto
        models[K] = (Gamma, lam, covf, D_master)
        print(f"  K={K}: 验证夏普 {vs['sharpe']:.3f}/净 {vns['sharpe']:.3f} "
              f"totalR² {vr2t:.4f}/predR² {vr2p:.4f} | 测试夏普 {ts['sharpe']:.3f}/净 {tns['sharpe']:.3f} "
              f"totalR² {tr2t:.4f}/predR² {tr2p:.4f}", flush=True)
    gdf = pd.DataFrame(grid).set_index("K")
    if gdf.empty:
        print("  所有 K 拟合失败，跳过。", flush=True)
        return
    # R2-N4/N5：K* 决策排除弱识别 K（守卫既护指标也护决策——弱识别 K 的切线净夏普
    # 对 μ 尺度不变、仍可有限，旧版可凭 val_netsharpe 当选）；全 NaN 时 idxmax 会
    # ValueError，notna 守卫（同 ipca_full:173）。
    elig = gdf["val_netsharpe"].notna() & ~gdf["val_weak_id"].astype(bool)
    Kstar = int(gdf.loc[elig, "val_netsharpe"].idxmax()) if elig.any() else None
    Kstar_r2 = (int(gdf["val_pred_r2"].idxmax())
                if gdf["val_pred_r2"].notna().any() else None)   # 只用 pred（P0-5）
    if Kstar is None:
        print("  [警告] 无弱识别-free 且验证净夏普有限的 K → 跳过该切分（R2-N4）", flush=True)
        return
    print(f"  → 验证集选 K*={Kstar}（净夏普，排除弱识别K）/ K*_R²={Kstar_r2}（预测R²）；"
          f"旧硬编码 K=4", flush=True)

    # 测试集诚实评估：K* vs K=4 vs OLS期望(同协方差) vs 基线
    base_rets, base_to = baselines_test(test, months_test, d, chars)
    choice = {}
    for K in sorted(set(k for k in [Kstar, Kstar_r2, 4] if k is not None)
                    & set(test_rets)):
        tr = test_rets[K]
        to = test_tos[K]
        choice[f"IPCA_K{K}"] = (tr, to)
    # OLS 期望 + IPCA(K*) 协方差（无约束 μ 对照，检验秩限制）
    if Kstar in models:
        Gamma, lam, covf, D_master = models[Kstar]
        ols_rets, ols_tos, used = [], [], []
        ledger_rows = []
        prev = None
        for t in months_test:
            g = test[test["t"] == t]
            if len(g) < 100:
                continue
            p_t = g["permno"].to_numpy()
            it = np.array([mpos[p] for p in p_t])
            z_t = g[nm].to_numpy(float)
            y_t = g["ret"].to_numpy(float)
            if np.isfinite(y_t).sum() < 50:
                continue
            used.append(t)
            beta = z_t @ Gamma
            w = tangency_ls(z_t @ b_ols, beta, covf, D_master[it])
            cur = pd.Series(w, index=p_t)
            gross, traded, prev = period_ledger(cur, y_t, prev)
            ols_rets.append(gross)
            ols_tos.append(traded)
        choice["OLS期望+IPCA协方差"] = (pd.Series(ols_rets, index=used), pd.Series(ols_tos, index=used))
    for k in base_rets:
        choice[k] = (base_rets[k], base_to[k])

    rows = []
    for name, (r, to) in choice.items():
        s, ns = perf(r), perf(r - 2 * COST * to)
        rows.append(dict(策略=name, 换手=to.mean(), **s,
                         **{f"净_{k}": v for k, v in ns.items()}))
    cdf = pd.DataFrame(rows).set_index("策略")
    print(f"\n===== 测试集诚实对比（切分 {split}，毛）=====", flush=True)
    print(zh(cdf[["ann", "sharpe", "mdd", "calmar", "换手"]]).round(3).to_string())
    print(f"\n===== 测试集诚实对比（含成本）=====", flush=True)
    netcols = [c for c in cdf.columns if c.startswith("净_")]
    print(zh(cdf[netcols].rename(columns=lambda c: c[2:])).round(3).to_string())

    # 输出
    gdf.to_csv(RESULTS / f"ipca_kselect_grid_{tag}.csv")
    cdf.to_csv(RESULTS / f"ipca_kselect_choice_{tag}.csv")
    ret_df = pd.DataFrame({name: r for name, (r, _) in choice.items()})
    pd.DataFrame({name: to for name, (_, to) in choice.items()}).to_csv(RESULTS / f"ipca_kselect_turnover_{tag}.csv")
    ret_df.to_csv(RESULTS / f"ipca_kselect_returns_{tag}.csv")
    pd.Series({"Kstar_valsharpe": Kstar, "Kstar_valr2": Kstar_r2,
               "val_months": len(months_val), "test_months": len(months_test),
               "train_months": train_fit["t"].nunique()},
              name="choice").to_csv(RESULTS / f"ipca_kselect_meta_{tag}.csv")

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    ax[0].plot(gdf.index, gdf["val_netsharpe"], "o-", label="验证净夏普（选K）")
    ax[0].plot(gdf.index, gdf["test_netsharpe"], "s--", label="测试净夏普（诚实）")
    ax[0].axvline(Kstar, color="tab:green", ls=":", label=f"K*={Kstar}")
    ax[0].axvline(4, color="grey", ls=":", label="旧K=4")
    ax[0].set_xlabel("因子数 K"); ax[0].set_ylabel("净夏普"); ax[0].legend(fontsize=8)
    ax[0].set_title(f"K 网格（切分 {split}）")
    ax[1].plot(gdf.index, gdf["val_pred_r2"], "o-", label="验证预测R²（选K*_R²）")
    ax[1].plot(gdf.index, gdf["test_pred_r2"], "s--", label="测试预测R²")
    ax[1].plot(gdf.index, gdf["val_total_r2"], "^:", label="验证totalR²（横截面拟合，非预测）")
    if Kstar_r2 is not None:
        ax[1].axvline(Kstar_r2, color="tab:green", ls=":", label=f"K*_R²={Kstar_r2}")
    ax[1].set_xlabel("因子数 K"); ax[1].set_ylabel("R²"); ax[1].legend(fontsize=8)
    ax[1].set_title("预测 R²（风险模型判据）vs total R²")
    for name, color in [(f"IPCA_K{Kstar}", "tab:blue"), ("IPCA_K4", "tab:orange"),
                        ("市值权", "tab:green"), ("动量多空", "tab:red")]:
        if name in ret_df:
            c = (1 + ret_df[name].dropna()).cumprod()
            ax[2].plot(c.index, c.values, label=name, color=color)
    ax[2].set_yscale("log"); ax[2].legend(fontsize=8)
    ax[2].set_title("测试集累计净值（毛，log）")
    fig.tight_layout()
    fig.savefig(RESULTS / f"ipca_kselect_{tag}.png", dpi=110)
    plt.close(fig)
    print(f"  已存 results/ipca_kselect_*_{tag}.*", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--splits", nargs="+", default=["2015-01-01", "2010-01-01"])
    ap.add_argument("--val", type=int, default=36)
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--max-iter", type=int, default=100)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("[1/2] 准备 PIT 面板（一次性，供所有切分复用）...", flush=True)
    d = prepare(top_univ=args.univ)
    fwd = forward_returns_delayed(d)
    chars = all_chars(d)
    panel, complete, nm, cov = build_panel(d, fwd, {k: chars[k] for k in CHARS},
                                           impute_fund=True)
    z = standardize(complete, nm)
    master = np.sort(z["permno"].unique())
    mpos = {p: i for i, p in enumerate(master)}
    print(f"    {len(master)} 股 / {z['t'].nunique()} 月 / L={len(nm)} / "
          f"K 网格 1..{args.kmax}", flush=True)

    print("[2/2] 逐切分 K 网格 ...", flush=True)
    for split in args.splits:
        run_split(z, nm, master, mpos, d, chars, split, args)
    print(f"\n全部完成，结果在 {RESULTS}")


if __name__ == "__main__":
    main()
