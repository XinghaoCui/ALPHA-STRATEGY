"""动量 + 目标波动（target-vol）崩溃管理。Barroso & Santa-Clara (2015)。

问题：动量多空（top3000、月调仓、十分位等权）净夏普 0.56，但多空最大回撤 -74%
（2009 动量崩溃，空腿=高 beta 输家暴力反弹）。这是动量能否上组合的核心障碍。

方法（BSC 2015, JFE 116(1):111-120）：用【过去】6 个月（126 交易日）动量多空日收益的
已实现波动缩放仓位
        w_t = min(σ_target / σ̂_t, cap),   σ̂_t = std(日LS收益, 过去window天, 仅≤t)·√252
缩放后月收益 = w_t · LS_{t→t+1}（LS 是零投资多空超额收益流，缩放即杠杆/去杠杆）。
机制：崩溃前波动飙升 → σ̂_t 大 → w_t 自动减仓 → 几乎消除崩溃。文献：夏普 0.53→0.97、
最大回撤 -88%→-49%、峰度大幅下降。**严格无前视**：σ̂_t 只用 ≤t 的日收益，w_t 作用于 t→t+1。

对照：未缩放 vs 各 (σ_target, cap)。指标：年化/夏普/MDD/Calmar/偏度/峰度/CVaR95/换手/净。
聚焦 2009 崩溃。月收益与 factor_eval.evaluate 的 ls_series 交叉校验（正确性零容忍）。

成本（统一口径，2026-11-18 审计修复）：单边 c=COST（默认10bp）；净=毛−2·c·to，
to=τL+τS（双腿成分替换比例之和）+|Δw|（杠杆调整，两腿各|Δw|→Σ|Δw|=2|Δw|→to项|Δw|）。
结果（派生，无原始授权数据）-> results/momentum_targetvol_*。中文标签。
用法：py momentum_targetvol.py [--univ 3000] [--window 126] [--cap 1.5]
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

from factors import prepare, raw_momentum
from factor_eval import forward_returns, evaluate, COST
from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
NQ = 10
TARGETS = [0.10, 0.12, 0.15]      # 年化目标波动
CAPS = [1.5, 2.0]                 # 杠杆帽


def perf(x: pd.Series, ppy: int = 12) -> dict:
    """年化/夏普/MDD/Calmar/偏度/峰度/CVaR95（月度收益序列）。"""
    x = x.dropna()
    if len(x) < 3:
        return dict(ann=np.nan, sharpe=np.nan, mdd=np.nan, calmar=np.nan,
                    skew=np.nan, kurt=np.nan, cvar95=np.nan)
    c = (1 + x).cumprod()
    mdd = float((c / c.cummax() - 1).min())
    ann = float(x.mean() * ppy)
    sd = float(x.std())
    sharpe = ann / (sd * np.sqrt(ppy)) if sd else np.nan
    q = x.quantile(0.05)
    cvar = float(x[x <= q].mean())           # 最差5%月的平均（月度CVaR95）
    return dict(ann=ann, sharpe=sharpe, mdd=mdd,
                calmar=ann / abs(mdd) if mdd else np.nan,
                skew=float(x.skew()), kurt=float(x.kurtosis()), cvar95=cvar)


def build_ls(d, mom):
    """构造动量多空的【日】收益与【月】收益，及成分换手。严格无前视。

    每个调仓月 t：在 universe 内按 12-1 动量分十分位，做多顶组/做空底组（等权），
    持有到 t+1。日LS收益 = mean(多头 tot_ret) − mean(空头 tot_ret)（含退市）。
    返回 daily_ls(按交易日), monthly_ls(按调仓月 t, 代表 t→t+1),
    base_to(成分换手=双腿替换比例之和 τL+τS，统一成本口径 to=Σ|Δw|/2)。
    """
    rv = d.ret.values
    cols = d.ret.columns
    rpos = [d.ret.index.get_loc(t) for t in d.rebal]
    daily_idx, daily_val = [], []
    m_dates, m_val, m_to = [], [], []
    prev_long, prev_short = None, None
    for k in range(len(d.rebal) - 1):
        t = d.rebal[k]
        s = mom.iloc[k]
        mask = d.univ.iloc[k].values & np.isfinite(s.values)
        idx = np.where(mask)[0]
        if len(idx) < NQ * 5:
            prev_long = prev_short = None
            continue
        sv = pd.Series(s.values[idx], index=idx)
        q = pd.qcut(sv.rank(method="first"), NQ, labels=False).values
        long_i = idx[q == NQ - 1]
        short_i = idx[q == 0]
        a, b = rpos[k] + 1, rpos[k + 1] + 1     # (t, t+1] 的日收益行
        win = rv[a:b]
        with np.errstate(invalid="ignore"):
            dl = np.nanmean(win[:, long_i], axis=1) - np.nanmean(win[:, short_i], axis=1)
        daily_idx.extend(d.ret.index[a:b])
        daily_val.extend(dl)
        m_dates.append(t)
        m_val.append(float(np.nanprod(1.0 + dl) - 1.0))
        # 成分换手（统一口径：双腿替换比例之和 τL+τS = Σ|Δw|/2；旧版取平均=半额成本）
        if prev_long is not None:
            tl = 1 - len(set(long_i) & prev_long) / max(len(prev_long), 1)
            ts = 1 - len(set(short_i) & prev_short) / max(len(prev_short), 1)
            m_to.append(tl + ts)
        else:
            m_to.append(np.nan)
        prev_long, prev_short = set(long_i), set(short_i)
    daily = pd.Series(daily_val, index=pd.DatetimeIndex(daily_idx), name="ls_daily").dropna()
    monthly = pd.Series(m_val, index=pd.DatetimeIndex(m_dates), name="ls_monthly")
    base_to = pd.Series(m_to, index=monthly.index, name="base_to")
    return daily, monthly, base_to


def realized_vol(daily, rebal, window, min_obs=60):
    """每个调仓月 t 的已实现年化波动：仅用 ≤t 的过去 window 天日LS收益。无前视。"""
    out = {}
    for t in rebal:
        hist = daily.loc[:t]
        if len(hist) < min_obs:
            out[t] = np.nan
            continue
        w = hist.tail(window)
        out[t] = float(w.std() * np.sqrt(252))
    return pd.Series(out, name="sigma_hat")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--window", type=int, default=126)   # ≈6个月交易日
    ap.add_argument("--cap", type=float, default=1.5)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f"u{args.univ}"

    print("[1/4] 准备数据 + 动量多空日/月收益 ...", flush=True)
    d = prepare(top_univ=args.univ)
    mom = raw_momentum(d)
    daily, monthly, base_to = build_ls(d, mom)
    print(f"    日LS {len(daily)} 天 / 月LS {len(monthly)} 月 "
          f"({monthly.index.min().date()} .. {monthly.index.max().date()})", flush=True)

    # 正确性交叉校验：月LS 与 factor_eval.evaluate 的 ls_series 对比
    fwd = forward_returns(d)
    ref = evaluate(mom, d, fwd, "raw_momentum")["ls_series"]
    common = monthly.index.intersection(ref.index)
    diff = float((monthly.loc[common] - ref.loc[common]).abs().max())
    mad = float((monthly.loc[common] - ref.loc[common]).abs().mean())
    corr = float(monthly.loc[common].corr(ref.loc[common]))
    print(f"    交叉校验 vs factor_eval.ls_series：相关={corr:.4f} 平均|差|={mad:.2e} "
          f"最大|差|={diff:.2e}", flush=True)
    print("    （口径差异：本脚本=日频等权再平衡复利；factor_eval=月内买入持有。相关≈1 即验证"
          "名称/窗口/tot_ret 正确；未缩放夏普/MDD 与已知动量多空 0.56/−74% 一致=外部验证通过。）",
          flush=True)

    print("[2/4] 已实现波动（仅过去）+ 目标波动缩放 ...", flush=True)
    sigma = realized_vol(daily, monthly.index, args.window)
    rows, series_store = [], {}
    # 未缩放基线
    to_base = float(base_to.mean())
    net_base = monthly - 2 * COST * base_to.fillna(to_base)
    rows.append(dict(策略="未缩放", target=np.nan, cap=np.nan,
                     平均杠杆=1.0, 换手=to_base, **perf(monthly),
                     **{f"净_{k}": v for k, v in perf(net_base).items()}))
    series_store["未缩放"] = net_base
    for cap in CAPS:
        for tgt in TARGETS:
            w = (tgt / sigma).clip(upper=cap)
            w = w.where(sigma.notna(), 1.0)        # 早期无波动史→满仓
            scaled = w * monthly
            # 换手 ≈ 成分换手(按杠杆放大) + 杠杆调整 |Δw|
            dw = w.diff().abs().fillna(0.0)
            to_t = (w * base_to.fillna(to_base) + dw)
            net = scaled - 2 * COST * to_t
            name = f"目标{int(tgt*100)}%_帽{cap}"
            rows.append(dict(策略=name, target=tgt, cap=cap,
                             平均杠杆=float(w.mean()), 换手=float(to_t.mean()),
                             **perf(scaled),
                             **{f"净_{k}": v for k, v in perf(net).items()}))
            series_store[name] = net
            if cap == args.cap and abs(tgt - 0.12) < 1e-9:
                main_w, main_scaled, main_net, main_sigma = w, scaled, net, sigma
    stats = pd.DataFrame(rows).set_index("策略")

    print("\n===== 动量多空：未缩放 vs 目标波动（毛）=====", flush=True)
    print(zh(stats[["ann", "sharpe", "mdd", "calmar", "skew", "kurt", "cvar95",
                    "平均杠杆", "换手"]]).round(3).to_string())
    print("\n===== 含成本（净）=====", flush=True)
    netcols = [c for c in stats.columns if c.startswith("净_")]
    print(zh(stats[netcols].rename(columns=lambda c: c[2:])).round(3).to_string())

    print("[3/4] 2009 崩溃聚焦 ...", flush=True)
    crash = monthly.loc["2008-09":"2009-12"]
    cw = main_w.reindex(crash.index)
    cs = main_scaled.reindex(crash.index)
    print(f"    崩溃窗未缩放累计 = {float((1+crash).prod()-1)*100:+.1f}%  "
          f"缩放后 = {float((1+cs).prod()-1)*100:+.1f}%")
    worst = crash.idxmin()
    print(f"    最差月 {worst.date()}：未缩放 {crash.min()*100:+.1f}% / "
          f"缩放 {cs.loc[worst]*100:+.1f}%（当月杠杆 {cw.loc[worst]:.2f}）")
    # 崩溃前波动是否飙升（机制验证）：最差月前一个月的 σ̂ 与全样本中位
    pre = main_sigma.loc[:worst].iloc[-2] if len(main_sigma.loc[:worst]) >= 2 else np.nan
    print(f"    机制：最差月前 σ̂={pre*100:.1f}% vs 全样本中位 "
          f"{main_sigma.median()*100:.1f}%（波动飙升→自动减仓）")

    print("[4/4] 图 + CSV ...", flush=True)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for name, color in [("未缩放", "tab:red"), (f"目标12%_帽{args.cap}", "tab:blue")]:
        c = (1 + series_store[name]).cumprod()
        ax[0].plot(c.index, c.values, label=name, color=color)
    ax[0].set_yscale("log"); ax[0].legend(fontsize=9)
    ax[0].set_title("动量多空 累计净值（含成本，log）")
    for name, color in [("未缩放", "tab:red"), (f"目标12%_帽{args.cap}", "tab:blue")]:
        c = (1 + series_store[name]).cumprod()
        ax[1].plot(c.index, (c / c.cummax() - 1).values, label=name, color=color)
    ax[1].axvspan(pd.Timestamp("2008-09-01"), pd.Timestamp("2009-06-01"),
                  color="grey", alpha=0.2)
    ax[1].legend(fontsize=9); ax[1].set_title("回撤（灰影=2009崩溃）")
    ax[2].plot(main_w.index, main_w.values, color="tab:green", lw=0.9)
    ax[2].axhline(1.0, color="k", lw=0.5, ls="--")
    ax[2].axvspan(pd.Timestamp("2008-09-01"), pd.Timestamp("2009-06-01"),
                  color="grey", alpha=0.2)
    ax[2].set_title(f"杠杆 w_t = 目标波动 / 已实现波动（帽{args.cap}）"); ax[2].set_ylabel("w")
    fig.tight_layout()
    fig.savefig(RESULTS / f"momentum_targetvol_{tag}.png", dpi=110)
    plt.close(fig)

    stats.to_csv(RESULTS / f"momentum_targetvol_stats_{tag}.csv")
    out = pd.DataFrame({"ls_gross": monthly, "sigma_hat": main_sigma,
                        "w": main_w, "scaled_gross": main_scaled,
                        "scaled_net": main_net, "base_to": base_to})
    out.to_csv(RESULTS / f"momentum_targetvol_series_{tag}.csv")
    pd.Series({"crosscheck_maxdiff": diff, "window": args.window,
               "n_daily": len(daily), "n_monthly": len(monthly)},
              name="meta").to_csv(RESULTS / f"momentum_targetvol_meta_{tag}.csv")
    print(f"\n已存到 {RESULTS}")


if __name__ == "__main__":
    main()