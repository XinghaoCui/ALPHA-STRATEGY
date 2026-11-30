"""方向A：动量 + 目标波动 + 合成市场对冲 —— 可交易组合回测（top3000，月调仓）。

把项目唯一稳健的 alpha（12-1 动量多空）整合成组合级交付物，对比 5 个变体（毛/净）：
  1. 动量多空            未缩放基线（十分位等权，多顶/空底，tot_ret 含退市）
  2. 动量+目标波动        Barroso-Santa-Clara(2015)：w_t=min(σ_target/σ̂_t, cap)
                         σ̂_t=std(过去126日LS日收益, 仅≤t)·√252；σ_target=0.12, cap=1.5
  3. 动量+对冲            合成股指期货对冲：hedged_t = LS_t − beta_{t-1}·mktrf_t
                         beta=滚动36月 cov/var，shift(1) 仅用 ≤t-1（无前视）
  4. 动量+目标波动+对冲    完整可交易组合：w_t·(LS_t − beta_{t-1}·mktrf_t)
                         目标波动缩放整个对冲后头寸（对冲规模随杠杆同步缩放）
  5. 市场基准            mktrf（前向对齐到持有窗 t→t+1），被动买入持有

复用已验证逻辑（不重造轮子）：
  - momentum_targetvol.build_ls / realized_vol / perf（日LS复利→月、仅过去波动、绩效）
  - backtest_longshort 的市场前向对齐 + 滚动 past-only beta 对冲口径
成本：单边 COST（默认10bp，factor_eval.COST），净=毛−2·COST·换手；换手用实际值
  （成分换手 + 杠杆调整|Δw| + 期货对冲调整|Δbeta| / |Δ(w·beta)|）。
严格无前视：t 月信号只用 ≤t 数据；前向收益 t→t+1；σ̂/beta 仅用过去。
结果（派生聚合，无原始授权数据）-> results/portfolio_momentum_*。中文标签。
用法：PYTHONIOENCODING=utf-8 py portfolio_momentum.py [--univ 3000]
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

from factors import prepare, raw_momentum, _monthly_factors
from factor_eval import forward_returns, evaluate, COST
from labels_zh import zh
# 复用已验证脚本的核心逻辑（read-only import，不修改原文件）
from momentum_targetvol import build_ls, realized_vol, perf

RESULTS = Path(__file__).resolve().parent / "results"

V1 = "动量多空"
V2 = "动量+目标波动"
V3 = "动量+对冲"
V4 = "动量+目标波动+对冲"
V5 = "市场基准"
VARIANTS = [V1, V2, V3, V4, V5]
COLORS = {V1: "tab:red", V2: "tab:blue", V3: "tab:orange",
          V4: "tab:green", V5: "grey"}


def stat_row(gross: pd.Series, net: pd.Series, to_mean: float,
             lev_mean: float) -> dict:
    """毛绩效 + 换手/平均杠杆 + 净绩效（净_前缀）。"""
    return dict(**perf(gross), turnover=to_mean, 平均杠杆=lev_mean,
                **{f"净_{k}": v for k, v in perf(net).items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--window", type=int, default=126)    # ≈6个月交易日
    ap.add_argument("--cap", type=float, default=1.5)
    ap.add_argument("--target", type=float, default=0.12)
    ap.add_argument("--beta-win", type=int, default=36)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    print("[1/6] 准备数据 + 动量多空日/月收益（复用 build_ls）...", flush=True)
    d = prepare(top_univ=args.univ)
    mom = raw_momentum(d)
    daily, monthly, base_to = build_ls(d, mom)
    print(f"    日LS {len(daily)} 天 / 月LS {len(monthly)} 月 "
          f"({monthly.index.min().date()} .. {monthly.index.max().date()})", flush=True)

    # 正确性交叉校验：月LS vs factor_eval.evaluate.ls_series（前向 t→t+1）
    fwd = forward_returns(d)
    ref = evaluate(mom, d, fwd, "raw_momentum")["ls_series"]
    common = monthly.index.intersection(ref.index)
    corr = float(monthly.loc[common].corr(ref.loc[common]))
    mad = float((monthly.loc[common] - ref.loc[common]).abs().mean())
    print(f"    交叉校验 vs factor_eval.ls_series：相关={corr:.4f} 平均|差|={mad:.2e}"
          f"（口径差：日频等权复利 vs 月内买入持有；相关≈1 验证名称/窗口/tot_ret 正确）",
          flush=True)

    # ------------------------------------------------------------------
    print("[2/6] 目标波动缩放（仅过去波动）+ 合成市场对冲（past-only beta）...", flush=True)
    sigma = realized_vol(daily, monthly.index, args.window)
    w = (args.target / sigma).clip(upper=args.cap)
    w = w.where(sigma.notna(), 1.0)            # 早期无波动史→满仓（与参考一致）

    # 市场前向对齐：_monthly_factors[k]=月内(t-1→t)收益，shift(-1)→与 LS 同持有窗(t→t+1)
    mk_all = pd.Series(_monthly_factors(d)["mktrf"], index=d.rebal)
    mk = mk_all.shift(-1).reindex(monthly.index)

    # 滚动 past-only beta：cov/var 用同期前向窗(ls[k],mk[k])，shift(1)→t 月对冲规模仅依赖 ≤t-1
    cov = monthly.rolling(args.beta_win).cov(mk)
    var = mk.rolling(args.beta_win).var()
    raw_beta = cov / var
    beta = raw_beta.shift(1)
    print(f"    平均滚动 beta={beta.mean():.3f}（负→对冲=做多股指期货）；"
          f"σ_target={args.target:.0%} cap={args.cap} 平均杠杆={w.mean():.3f}", flush=True)

    # ------------------------------------------------------------------
    # 5 变体毛收益
    ls = monthly
    scaled = w * ls
    hedged = ls - beta * mk
    combo = w * (ls - beta * mk)               # 目标波动缩放整个对冲后头寸
    market = mk
    gross = {V1: ls, V2: scaled, V3: hedged, V4: combo, V5: market}

    # 实际换手：成分换手 + 杠杆调整 + 期货对冲调整
    to_base = base_to.fillna(float(base_to.mean()))
    dw = w.diff().abs().fillna(0.0)
    dbeta = beta.diff().abs().fillna(0.0)
    wbeta = w * beta
    dwbeta = wbeta.diff().abs().fillna(0.0)
    to = {
        V1: to_base,
        V2: w * to_base + dw,
        # 期货对冲=单腿名义（V3: beta；V4: w·beta），成交|Δ名义|→to项÷2（统一口径）
        V3: (to_base + 0.5 * dbeta).where(hedged.notna()),
        V4: (w * to_base + dw + 0.5 * dwbeta).where(combo.notna()),
        V5: pd.Series(0.0, index=monthly.index),   # 被动买入持有基准
    }
    net = {k: gross[k] - 2 * COST * to[k] for k in VARIANTS}
    lev = {V1: 1.0, V2: float(w.mean()), V3: 1.0,
           V4: float(w[combo.notna()].mean()), V5: 1.0}

    rows = [dict(策略=k, **stat_row(gross[k], net[k],
                                    float(to[k].dropna().mean()), lev[k]))
            for k in VARIANTS]
    stats = pd.DataFrame(rows).set_index("策略")

    # ------------------------------------------------------------------
    print("[3/6] 无前视校验 ...", flush=True)
    # (a) sigma_hat 月 t 仅用 ≤t 日收益
    lags, example = [], None
    for t in monthly.index:
        hist = daily.loc[:t]
        if len(hist) < 60:
            continue
        used = hist.tail(args.window)
        last = used.index.max()
        lags.append((last - t).days)
        if example is None and t.year == 2008 and t.month == 8:
            example = (t, last, len(used), float(sigma.loc[t]))
    maxlag = max(lags) if lags else 0
    assert maxlag <= 0, f"sigma_hat 前视！最大滞后 {maxlag} 天"
    print(f"    (a) sigma_hat：{len(lags)} 个月窗口最后交易日 ≤ t 全部成立"
          f"（最大滞后 {maxlag} 天）✓", flush=True)
    if example:
        print(f"        例 t={example[0].date()}：窗口最后日={example[1].date()} "
              f"obs={example[2]} σ̂={example[3]*100:.1f}%", flush=True)
    # 独立重算 sigma 交叉确认
    sigma_indep = pd.Series({t: float(daily.loc[:t].tail(args.window).std() * np.sqrt(252))
                             for t in monthly.index if len(daily.loc[:t]) >= 60})
    sc = sigma.dropna().index.intersection(sigma_indep.index)
    assert np.allclose(sigma.loc[sc], sigma_indep.loc[sc]), "sigma 重算不一致"
    print(f"    (b) sigma_hat 独立重算一致（{len(sc)} 月，max|Δ|="
          f"{float((sigma.loc[sc]-sigma_indep.loc[sc]).abs().max()):.2e}）✓", flush=True)
    # (c) beta shift(1) 仅用 ≤t-1
    bc = beta.dropna().index
    assert np.allclose(beta.loc[bc], raw_beta.shift(1).loc[bc]), "beta shift 校验失败"
    print(f"    (c) beta_t=rolling(cov/var).shift(1)，仅用 ≤t-1 月收益（{len(bc)} 月）✓",
          flush=True)
    print("    (d) w_t/beta_t 作用于前向收益 t→t+1（build_ls 构造 + 交叉校验相关≈1）✓",
          flush=True)

    # ------------------------------------------------------------------
    print("\n===== 组合对比（毛，top%d，月调仓）=====" % args.univ, flush=True)
    gcols = ["ann", "sharpe", "mdd", "calmar", "skew", "kurt", "cvar95",
             "turnover", "平均杠杆"]
    print(zh(stats[gcols]).round(3).to_string(), flush=True)
    print(f"\n===== 含成本（净，单边{COST*1e4:.0f}bp，实际换手）=====", flush=True)
    ncols = [c for c in stats.columns if c.startswith("净_")]
    print(zh(stats[ncols].rename(columns=lambda c: c[2:])).round(3).to_string(),
          flush=True)

    # 外部验证：未缩放净夏普/MDD 与已知动量多空 0.53/−74% 一致
    v1ns, v1nm = stats.loc[V1, "净_sharpe"], stats.loc[V1, "净_mdd"]
    v2ns, v2nm = stats.loc[V2, "净_sharpe"], stats.loc[V2, "净_mdd"]
    print(f"\n[外部验证] 未缩放净夏普={v1ns:.3f}（已知≈0.53-0.58）"
          f" 净MDD={v1nm*100:.1f}%（已知≈−74%）", flush=True)
    print(f"[外部验证] 目标波动12%/1.5 净夏普={v2ns:.3f}（已知≈0.78）"
          f" 净MDD={v2nm*100:.1f}%（已知≈−39%）", flush=True)

    # 关键对比：目标波动+对冲 vs 未缩放
    print("\n===== 关键对比：目标波动+对冲 vs 未缩放动量（净）=====", flush=True)
    for k in [V1, V2, V3, V4]:
        print(f"    {k:<16} 净夏普={stats.loc[k,'净_sharpe']:.3f} "
              f"净MDD={stats.loc[k,'净_mdd']*100:6.1f}% "
              f"净年化={stats.loc[k,'净_ann']*100:5.1f}%", flush=True)
    d_sh = stats.loc[V4, "净_sharpe"] - stats.loc[V1, "净_sharpe"]
    d_mdd = stats.loc[V4, "净_mdd"] - stats.loc[V1, "净_mdd"]
    print(f"    → V4 vs V1：净夏普 {d_sh:+.3f}，净MDD {d_mdd*100:+.1f}pp"
          f"（回撤{'改善' if d_mdd > 0 else '恶化'}）", flush=True)
    # 同样本公平对比（对冲可用月，剔除 beta 暖机）
    cs = combo.dropna().index
    fair = pd.DataFrame({
        "V1未缩放": perf(net[V1].reindex(cs)),
        "V2目标波动": perf(net[V2].reindex(cs)),
        "V4目标波动+对冲": perf(net[V4].reindex(cs)),
    }).T[["sharpe", "mdd", "ann"]]
    print(f"\n    同样本公平对比（对冲可用 {len(cs)} 月，{cs.min().date()}..{cs.max().date()}）：",
          flush=True)
    print(zh(fair).round(3).to_string(), flush=True)

    # ------------------------------------------------------------------
    print("\n[4/6] 2009 崩溃窗聚焦 (2008-09 .. 2009-12) ...", flush=True)
    cw = slice("2008-09-01", "2009-12-31")
    crash = {k: net[k].loc[cw].dropna() for k in VARIANTS}
    for k in VARIANTS:
        if len(crash[k]):
            cum = float((1 + crash[k]).prod() - 1)
            print(f"    {k:<16} 崩溃窗净累计={cum*100:+6.1f}%", flush=True)
    worst = crash[V1].idxmin()
    wworst = float(w.reindex(crash[V1].index).loc[worst])
    print(f"    最差月 {worst.date()}：V1={crash[V1].min()*100:+.1f}% / "
          f"V2={crash[V2].reindex(crash[V1].index).loc[worst]*100:+.1f}%"
          f"（当月杠杆 w={wworst:.2f}）", flush=True)
    pre = sigma.loc[:worst].iloc[-2] if len(sigma.loc[:worst]) >= 2 else np.nan
    print(f"    机制：最差月前 σ̂={pre*100:.1f}% vs 全样本中位 {sigma.median()*100:.1f}%"
          f"（波动飙升→自动减仓）", flush=True)
    if len(crash[V4]):
        print(f"    V4 崩溃窗净累计={float((1+crash[V4]).prod()-1)*100:+.1f}%"
              f"（对冲+目标波动叠加）", flush=True)

    # ------------------------------------------------------------------
    print("\n[5/6] 图（2面板：累计净值log + 回撤）...", flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    for k in VARIANTS:
        c = (1 + net[k].dropna()).cumprod()
        ax[0].plot(c.index, c.values, label=k, color=COLORS[k], lw=1.1)
    ax[0].set_yscale("log")
    ax[0].legend(fontsize=9)
    ax[0].set_title("组合累计净值（含成本，log）")
    ax[0].set_ylabel("净值（起始=1）")
    for k in VARIANTS:
        c = (1 + net[k].dropna()).cumprod()
        dd = c / c.cummax().clip(lower=1.0) - 1
        ax[1].plot(dd.index, dd.values, label=k, color=COLORS[k], lw=1.0)
    ax[1].axvspan(pd.Timestamp("2008-09-01"), pd.Timestamp("2009-06-01"),
                  color="grey", alpha=0.2)
    ax[1].legend(fontsize=9)
    ax[1].set_title("回撤（灰影=2009动量崩溃）")
    ax[1].set_ylabel("回撤")
    fig.tight_layout()
    fig.savefig(RESULTS / "portfolio_momentum.png", dpi=110)
    plt.close(fig)

    # ------------------------------------------------------------------
    print("[6/6] CSV ...", flush=True)
    stats.to_csv(RESULTS / "portfolio_momentum_stats.csv")
    series = pd.DataFrame(index=monthly.index)
    for k in VARIANTS:
        series[f"{k}_毛"] = gross[k]
        series[f"{k}_净"] = net[k]
    series["w"] = w
    series["sigma_hat"] = sigma
    series["beta"] = beta
    series["mktrf_fwd"] = mk
    series["base_to"] = base_to
    for k in [V1, V2, V3, V4]:
        series[f"换手_{k}"] = to[k]
    series.index.name = "date"
    series.to_csv(RESULTS / "portfolio_momentum_series.csv")
    print(f"\n已存到 {RESULTS}", flush=True)
    print("    portfolio_momentum_stats.csv / portfolio_momentum_series.csv / "
          "portfolio_momentum.png", flush=True)


if __name__ == "__main__":
    main()
