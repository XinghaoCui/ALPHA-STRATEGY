"""完整 IPCA 流水线（L=18 扩展面板）+ K=1..18 全网格扫描。

背景（研究问题）：IPCA (Kelly-Pruitt-Su 2019) r_{i,t+1}=z_{i,t}'Γ f_{t+1}+ε，
β=Γ'z，μ=β'λ=z'(Γλ)=z'b，b=Γλ 秩 ≤ min(K,L)。K=L 时 Γ 方阵 → b 无约束 →
退化为 OLS/Fama-MacBeth。先前 L=8 面板只扫了 K=1..8（K=8 奇异失败），结论：
K=4 非最优、K* 跨切分不稳、OOS R² 全负、IPCA 输简单基线。本脚本回答：
**把面板扩到 L=18 并扫满 K=1..18，结论是否改变？**

判据 = 样本外（OOS）夏普/回撤/净收益 + OOS 预测 R²，不看样本内 R²。
三段切分 [train_fit (< split−36mo) | val 36mo | test (≥ split)]，
**只在验证集选 K**（净夏普 → K*；预测 R² → K*_R²），测试集诚实评估。

复用已验证函数（不重造轮子）：
  ipca_kselect.fit_ipca / d_to_master / oos_eval / baselines_test
  ipca_portfolio.tangency_ls / fm_ols_b / perf / RESULTS
  characteristics.all_chars_ext / build_panel / standardize
OOS R² 分报 total（测试月实现 f 的横截面拟合）与 pred（train λ 真预测），K*_R² 只用
pred（审计 P0-5）。交叉校验用独立 lstsq 实现：包 predictOOS 对所有 K 都有 np.diag
维度 bug（(N,K)@(K,1)→min(N,K) 元素），旧注释"仅 K=1 安全"误诊，已更正（审计 P1-P）。

稳健性：每个 K 的拟合+评估整体 try/except；高 K 时 Γ 近方阵、cov_f 近奇异，
失败记录后继续。cov_f 病态（cond>1e10 或非有限）时在本脚本内加 tiny ridge
（cov_f + 1e-8·I）再评估（不改 ipca_portfolio.py）。

成本：单边 COST（默认10bp，factor_eval.COST），净 = 毛 − 2·COST·月换手。tot_ret 含退市。
严格无前视：Γ/λ/cov_f/D/b_ols 全部只用 train_fit；z 为 PIT 滞后特征逐月截面标准化。

网格搜索 = 多重检验 → K* 的测试夏普须打 deflated Sharpe 折扣
（Bailey-López de Prado 2014），并过 AGENT.md 第 9 节四关。

用法：PYTHONIOENCODING=utf-8 py ipca_full.py [--univ 3000] [--kmax 18]
      [--val 36] [--max-iter 100] [--splits 2015-01-01 2010-01-01]
输出（仅派生汇总）-> results/ipca_full_*_{20150101,20100101}.{csv,png}。中文标签。
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from ipca_kselect import fit_ipca, d_to_master, oos_eval, baselines_test
from ipca_portfolio import period_ledger, tangency_ls, fm_ols_b, perf, RESULTS
from factors import prepare
from factor_eval import forward_returns_delayed, COST
from characteristics import all_chars_ext, build_panel, standardize
from labels_zh import zh
from walkforward_protocol import return_realization_dates

RIDGE = 1e-8          # cov_f 病态时的小岭（仅本脚本内，不改 ipca_portfolio）
COND_THRESH = 1e10    # cov_f 条件数阈值


def covf_stable(covf, K):
    """cov_f 病态/非有限 → 加 tiny ridge。返回 (cov_f_used, 是否加岭)。"""
    if not np.isfinite(covf).all():
        return covf + RIDGE * np.eye(K), True
    try:
        cond = np.linalg.cond(covf)
    except np.linalg.LinAlgError:
        cond = np.inf
    if not np.isfinite(cond) or cond > COND_THRESH:
        return covf + RIDGE * np.eye(K), True
    return covf, False


def load_net_leg(directory, tag, name, cost):
    gross = pd.read_csv(directory / f"ipca_full_returns_{tag}.csv", index_col=0, parse_dates=True)[name]
    turnover = pd.read_csv(directory / f"ipca_full_turnover_{tag}.csv", index_col=0, parse_dates=True)[name]
    if not gross.index.equals(turnover.index) or not gross.notna().equals(turnover.notna()):
        raise ValueError("IPCA holdings months differ from gross return months")
    return gross - 2 * cost * turnover


def eval_segments(val, months_val, test, months_test, Gamma, lam, cf,
                  D_master, mpos, nm, model, crosscheck):
    """val + test 两段 OOS 评估（切线组合 + total/pred 两个 R² + 弱识别标记），
    全部用 train 参数。"""
    vr, vto, vr2t, vr2p, vcm, vweak = oos_eval(val, months_val, Gamma, lam, cf, D_master,
                                               mpos, nm, model=model, crosscheck=crosscheck)
    tr, tto, tr2t, tr2p, tcm, tweak = oos_eval(test, months_test, Gamma, lam, cf, D_master,
                                               mpos, nm)
    return vr, vto, vr2t, vr2p, vcm, tr, tto, tr2t, tr2p, tcm, vweak, tweak


def net_perf(r, to):
    """毛 + 净（净 = 毛 − 2·COST·平均月换手，与 ipca_kselect 同口径）。"""
    drag = 2 * COST * to
    return perf(r), perf(r - drag)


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
    b_ols = fm_ols_b(train_fit, nm)          # 无约束 Fama-MacBeth b（仅 train_fit）

    grid, test_rets, test_tos, models = [], {}, {}, {}
    failed, ridge_used = {}, []
    t_split = time.time()
    for K in range(1, args.kmax + 1):
        t0 = time.time()
        # --- 拟合（高 K 可能奇异失败）---
        try:
            model, Gamma, lam, covf, Ds = fit_ipca(train_fit, nm, K, args.max_iter)
            if not (np.isfinite(Gamma).all() and np.isfinite(lam).all()
                    and np.isfinite(covf).all()):
                raise ValueError("Γ/λ/cov_f 含非有限值")
            Factors = model.get_factors()[1]
            D_master = d_to_master(Ds, master, mpos)
        except Exception as e:
            failed[K] = f"拟合失败 {type(e).__name__}: {e}"
            print(f"  K={K} 拟合失败：{type(e).__name__}: {e}（跳过，继续）", flush=True)
            continue
        # --- 评估（cov_f 病态 → 本脚本内加岭重试一次）---
        cf, ridged = covf_stable(covf, K)
        try:
            vr, vto, vr2t, vr2p, vcm, tr, tto, tr2t, tr2p, tcm, vweak, tweak = eval_segments(
                val, months_val, test, months_test, Gamma, lam, cf,
                D_master, mpos, nm, model, crosscheck=(K == 1))
        except Exception as e1:
            try:
                cf = covf + RIDGE * np.eye(K)
                ridged = True
                vr, vto, vr2t, vr2p, vcm, tr, tto, tr2t, tr2p, tcm, vweak, tweak = eval_segments(
                    val, months_val, test, months_test, Gamma, lam, cf,
                    D_master, mpos, nm, model, crosscheck=False)
                print(f"  K={K} 原 cov_f 评估异常（{type(e1).__name__}: {e1}），"
                      f"加岭 {RIDGE:g}·I 后成功", flush=True)
            except Exception as e2:
                failed[K] = f"评估失败 {type(e2).__name__}: {e2}"
                print(f"  K={K} 评估失败（加岭后仍异常）：{type(e2).__name__}: {e2}"
                      f"（跳过，继续）", flush=True)
                continue
        if ridged:
            ridge_used.append(K)
        vs, vns = net_perf(vr, vto)
        ts, tns = net_perf(tr, tto)
        row = dict(K=K, val_sharpe=vs["sharpe"], val_netsharpe=vns["sharpe"],
                   val_total_r2=vr2t, val_pred_r2=vr2p, val_to=vto.mean(),
                   test_sharpe=ts["sharpe"], test_netsharpe=tns["sharpe"],
                   test_total_r2=tr2t, test_pred_r2=tr2p,
                   test_ann=ts["ann"], test_mdd=ts["mdd"],
                   test_to=tto.mean(), test_maxw=tcm[0], test_effN=tcm[1],
                   val_weak_id=vweak, test_weak_id=tweak)
        bad = [k for k, v in row.items()
               if k != "K" and not isinstance(v, bool) and not np.isfinite(v)]
        if bad:
            print(f"  K={K} 警告：非有限值列 {bad}", flush=True)
        grid.append(row)
        test_rets[K], test_tos[K] = tr, tto
        models[K] = (Gamma, lam, cf, D_master, Factors)
        print(f"  K={K}: 验证夏普 {vs['sharpe']:.3f}/净 {vns['sharpe']:.3f} "
              f"totalR² {vr2t:.4f}/predR² {vr2p:.4f} | 测试夏普 {ts['sharpe']:.3f}/净 {tns['sharpe']:.3f} "
              f"totalR² {tr2t:.4f}/predR² {tr2p:.4f} | 换手 {tto.mean():.3f} | 用时 {time.time()-t0:.0f}s"
              f"{' [cov_f加岭]' if ridged else ''}", flush=True)

    gdf = pd.DataFrame(grid).set_index("K")
    if gdf.empty:
        print("  所有 K 均失败，跳过该切分。", flush=True)
        return None
    print(f"\n===== K 网格（切分 {split}，L={len(nm)}）=====", flush=True)
    print(zh(gdf).round(3).to_string(), flush=True)
    if failed:
        print(f"  失败 K：{failed}", flush=True)
    if ridge_used:
        print(f"  cov_f 加岭 K：{ridge_used}", flush=True)

    # --- 只在验证集选 K（R2-N4：排除弱识别 K——守卫既护指标也护决策）---
    elig = gdf["val_netsharpe"].notna() & ~gdf["val_weak_id"].astype(bool)
    Kstar = int(gdf.loc[elig, "val_netsharpe"].idxmax()) if elig.any() else None
    Kstar_r2 = int(gdf["val_pred_r2"].idxmax()) if gdf["val_pred_r2"].notna().any() else None
    print(f"  → 验证集选 K*={Kstar}（净夏普，排除弱识别K）/ K*_R²={Kstar_r2}（预测R²）；"
          f"参考 K=4（旧硬编码）", flush=True)

    # --- 测试集诚实对比：K* / K*_R² / K=4 / OLS期望+IPCA(K*)协方差 / 基线 ---
    base_rets, base_to = baselines_test(test, months_test, d, chars)
    choice = {}
    for K in sorted(set([k for k in [Kstar, Kstar_r2, 4] if k is not None])
                    & set(test_rets)):
        choice[f"IPCA_K{K}"] = (test_rets[K], test_tos[K])
    if Kstar is not None and Kstar in models:
        Gamma, lam, cf, D_master, _ = models[Kstar]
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
            beta = z_t @ Gamma
            w = tangency_ls(z_t @ b_ols, beta, cf, D_master[it])
            cur = pd.Series(w, index=p_t)
            if np.isfinite(y_t).sum() >= 50:
                used.append(t)
                gross, traded, prev = period_ledger(cur, y_t, prev)
                ols_rets.append(gross)
                ols_tos.append(traded)
                end_weight = prev.reindex(p_t).to_numpy()
            else:
                end_weight = np.full(len(p_t), np.nan)
            ledger_rows.append(pd.DataFrame({"date": t, "permno": p_t, "target_weight": w,
                                             "end_weight": end_weight}))
        if ledger_rows:
            pd.concat(ledger_rows, ignore_index=True).to_csv(RESULTS / f"ipca_full_ols_holdings_{tag}.csv", index=False)
        choice["OLS期望+IPCA协方差"] = (pd.Series(ols_rets, index=used), pd.Series(ols_tos, index=used))
    for k in base_rets:
        choice[k] = (base_rets[k], base_to[k])

    rows = []
    for name, (r, to) in choice.items():
        s, ns = net_perf(r, to)
        rows.append(dict(策略=name, 换手=to.mean(), **s,
                         **{f"净_{k}": v for k, v in ns.items()}))
    cdf = pd.DataFrame(rows).set_index("策略")
    print(f"\n===== 测试集诚实对比（切分 {split}，毛）=====", flush=True)
    print(zh(cdf[["ann", "sharpe", "mdd", "calmar", "换手"]]).round(3).to_string(),
          flush=True)
    print(f"\n===== 测试集诚实对比（含成本，净=毛−2×{COST*1e4:.0f}bp×换手）=====", flush=True)
    netcols = [c for c in cdf.columns if c.startswith("净_")]
    print(zh(cdf[netcols].rename(columns=lambda c: c[2:])).round(3).to_string(),
          flush=True)

    # --- K* 风险模型诊断：Gamma 载荷 + 因子夏普（训练窗，样本内，仅诊断）---
    if Kstar is not None and Kstar in models:
        Gamma, lam, cf, D_master, Factors = models[Kstar]
        fnames = [f"F{k+1}" for k in range(Kstar)]
        g_gamma = pd.DataFrame(Gamma, index=nm, columns=fnames)
        fstats = pd.DataFrame({"ann": Factors.mean(1) * 12,
                               "vol": Factors.std(1) * np.sqrt(12)})
        fstats["sharpe"] = fstats["ann"] / fstats["vol"]
        fstats.index = fnames
        g_gamma.to_csv(RESULTS / f"ipca_full_gamma_{tag}.csv")
        fstats.to_csv(RESULTS / f"ipca_full_factorstats_{tag}.csv")
        print(f"\n===== K*={Kstar} 训练窗 Gamma（特征→载荷，样本内诊断）=====", flush=True)
        print(zh(g_gamma).round(3).to_string(), flush=True)
        print(f"\n===== K*={Kstar} 训练窗因子统计（样本内诊断）=====", flush=True)
        print(zh(fstats).round(3).to_string(), flush=True)

    # --- 输出 CSV ---
    gdf.to_csv(RESULTS / f"ipca_full_grid_{tag}.csv")
    cdf.to_csv(RESULTS / f"ipca_full_choice_{tag}.csv")
    ret_df = pd.DataFrame({name: r for name, (r, _) in choice.items()})
    pd.DataFrame({name: to for name, (_, to) in choice.items()}).to_csv(RESULTS / f"ipca_full_turnover_{tag}.csv")
    ret_df.to_csv(RESULTS / f"ipca_full_returns_{tag}.csv")
    meta = pd.Series({"Kstar_valsharpe": Kstar, "Kstar_valr2": Kstar_r2,
                      "val_months": len(months_val), "test_months": len(months_test),
                      "train_months": train_fit["t"].nunique(), "L": len(nm),
                      "failed_K": ",".join(map(str, sorted(failed))) if failed else "无",
                      "ridge_K": ",".join(map(str, ridge_used)) if ridge_used else "无"},
                     name="choice")
    meta.to_csv(RESULTS / f"ipca_full_meta_{tag}.csv")

    # --- 图（3 面板，中文）---
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    ax[0].plot(gdf.index, gdf["val_netsharpe"], "o-", label="验证净夏普（选K）")
    ax[0].plot(gdf.index, gdf["test_netsharpe"], "s--", label="测试净夏普（诚实）")
    if Kstar is not None:
        ax[0].axvline(Kstar, color="tab:green", ls=":", label=f"K*={Kstar}")
    ax[0].axvline(4, color="grey", ls=":", label="参考K=4")
    ax[0].set_xlabel("因子数 K"); ax[0].set_ylabel("净夏普")
    ax[0].legend(fontsize=8); ax[0].set_title(f"K 网格：净夏普（切分 {split}，L=18）")
    ax[1].plot(gdf.index, gdf["val_pred_r2"], "o-", label="验证预测R²（选K*_R²）")
    ax[1].plot(gdf.index, gdf["test_pred_r2"], "s--", label="测试预测R²")
    ax[1].plot(gdf.index, gdf["val_total_r2"], "^:", label="验证totalR²（横截面拟合，非预测）")
    if Kstar_r2 is not None:
        ax[1].axvline(Kstar_r2, color="tab:green", ls=":", label=f"K*_R²={Kstar_r2}")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_xlabel("因子数 K"); ax[1].set_ylabel("R²")
    ax[1].legend(fontsize=8); ax[1].set_title("预测 R² vs total R²（身份分报）")
    plot_names = [(f"IPCA_K{Kstar}", "tab:blue"), ("OLS期望+IPCA协方差", "tab:orange"),
                  ("市值权", "tab:green"), ("动量多空", "tab:red")]
    for name, color in plot_names:
        if name in choice:
            r, to = choice[name]
            net = r - 2 * COST * to
            c = (1 + net.dropna()).cumprod()
            ax[2].plot(c.index, c.values, label=name, color=color)
    ax[2].set_yscale("log"); ax[2].legend(fontsize=8)
    ax[2].set_title("测试集累计净值（含成本，log）")
    fig.tight_layout()
    fig.savefig(RESULTS / f"ipca_full_{tag}.png", dpi=110)
    plt.close(fig)

    # --- 数值有限性检查 + 与旧 L=8 基线的 sanity 锚 ---
    n_bad_grid = int((~np.isfinite(gdf.to_numpy(float))).sum())
    n_bad_choice = int((~np.isfinite(cdf.to_numpy(float))).sum())
    print(f"\n  [有限性检查] grid 非有限值 {n_bad_grid} 个 / choice 非有限值 "
          f"{n_bad_choice} 个（失败 K 已剔除）", flush=True)
    prev_path = RESULTS / f"ipca_kselect_choice_{tag}.csv"
    if prev_path.exists():
        prev = pd.read_csv(prev_path, index_col=0)
        for k in ["等权", "市值权", "动量多空"]:
            if k in prev.index and k in cdf.index:
                new, old = cdf.loc[k, "净_sharpe"], prev.loc[k, "净_sharpe"]
                print(f"  [sanity锚] {k} 净夏普：本次L=18 {new:.4f} vs 旧L=8 "
                      f"{old:.4f}（差 {new-old:+.2e}；基线不依赖L，样本应一致）",
                      flush=True)
    print(f"  已存 results/ipca_full_*_{tag}.*（切分用时 {time.time()-t_split:.0f}s）",
          flush=True)

    return dict(split=split, Kstar=Kstar, Kstar_r2=Kstar_r2,
                failed=sorted(failed), ridge=ridge_used,
                r2_val=(float(gdf["val_pred_r2"].min()), float(gdf["val_pred_r2"].max())),
                r2_test=(float(gdf["test_pred_r2"].min()), float(gdf["test_pred_r2"].max())),
                r2_total_val=(float(gdf["val_total_r2"].min()), float(gdf["val_total_r2"].max())),
                r2_total_test=(float(gdf["test_total_r2"].min()), float(gdf["test_total_r2"].max())),
                choice=cdf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--splits", nargs="+", default=["2015-01-01", "2010-01-01"])
    ap.add_argument("--val", type=int, default=36)
    ap.add_argument("--kmax", type=int, default=18)
    ap.add_argument("--max-iter", type=int, default=100)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    print("[1/2] 准备 L=18 PIT 面板（一次性，供所有切分复用）...", flush=True)
    d = prepare(top_univ=args.univ)
    fwd = forward_returns_delayed(d)
    chars = all_chars_ext(d)
    panel, complete, nm, cov = build_panel(d, fwd, chars, impute_fund=True)
    z = standardize(complete, nm)
    master = np.sort(z["permno"].unique())
    mpos = {p: i for i, p in enumerate(master)}
    print(f"    L={len(nm)} 特征：{nm}", flush=True)
    print(f"    {len(master)} 股 / {z['t'].nunique()} 月 / "
          f"panel {len(panel)} 股-月 → complete {len(complete)} 股-月 / "
          f"K 网格 1..{args.kmax}", flush=True)
    covdf = pd.DataFrame({"coverage": pd.Series(cov)})
    print("    原始覆盖率（插补前，universe 内）：", flush=True)
    print(zh(covdf).round(3).to_string(), flush=True)

    print(f"\n[2/2] 逐切分 K 网格（{args.splits}）...", flush=True)
    summaries = []
    for split in args.splits:
        s = run_split(z, nm, master, mpos, d, chars, split, args)
        if s is not None:
            summaries.append(s)

    # --- 跨切分中文总结 ---
    print("\n========== 跨切分总结（L=18，K=1..%d）==========" % args.kmax, flush=True)
    for s in summaries:
        cdf = s["choice"]
        ipca_cols = [i for i in cdf.index if str(i).startswith("IPCA_K")]
        best_ipca = cdf.loc[ipca_cols, "净_sharpe"].idxmax() if ipca_cols else "无"
        best_net = cdf.loc[best_ipca, "净_sharpe"] if ipca_cols else np.nan
        ols_net = cdf.loc["OLS期望+IPCA协方差", "净_sharpe"] if "OLS期望+IPCA协方差" in cdf.index else np.nan
        vw = cdf.loc["市值权", "净_sharpe"] if "市值权" in cdf.index else np.nan
        mom = cdf.loc["动量多空", "净_sharpe"] if "动量多空" in cdf.index else np.nan
        print(f"  切分 {s['split']}：K*={s['Kstar']}（验证净夏普）/ "
              f"K*_R²={s['Kstar_r2']}（验证R²）；失败K={s['failed'] or '无'}；"
              f"加岭K={s['ridge'] or '无'}", flush=True)
        print(f"    验证R²范围 [{s['r2_val'][0]:.4f}, {s['r2_val'][1]:.4f}] / "
              f"测试R²范围 [{s['r2_test'][0]:.4f}, {s['r2_test'][1]:.4f}]", flush=True)
        print(f"    测试净夏普：IPCA最佳({best_ipca}) {best_net:.3f} / "
              f"OLS期望+IPCA协方差 {ols_net:.3f} / 市值权 {vw:.3f} / "
              f"动量多空 {mom:.3f}", flush=True)
    print("  提醒：K 网格=多重检验，K* 测试夏普须过 deflated Sharpe"
          "（Bailey-López de Prado 2014）与 AGENT.md 第9节四关。", flush=True)
    print(f"\n全部完成，总用时 {time.time()-t_all:.0f}s，结果在 {RESULTS}", flush=True)


if __name__ == "__main__":
    main()
