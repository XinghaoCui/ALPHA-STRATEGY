"""单因子检验流水线。

对每个截面因子输出：RankIC / ICIR / t 值、十分组（等权+市值权）单调性、
多空价差（年化、夏普、含成本）、市值中性化后的 IC、顶部组合换手率。
Comomentum 作为时间序列拥挤度，单独做动量择时评估（高拥挤→减仓）。

用法：py factor_eval.py [--start 2000-01-01] [--end 2025-12-31]
结果存 output/（仅本地，gitignore）。
"""
from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from factors import (prepare, raw_momentum, residual_momentum,
                     residual_momentum_monthly, comomentum,
                     ps_liquidity_beta, short_term_reversal)

OUT = Path(__file__).resolve().parent / "output"
# 单边比例成本（整体当滑点）。负责人 2026-11-16：「以后回测如果我不说默认滑点10bp」
# → 默认 0.0010（单边 10bp）替代旧 0.0015。历史已提交结果均 @15bp（见 results/ 旧 CSV
# 与 slippage_sensitivity_*）；无滑点=0bp(毛)。
# 【全项目统一成本口径】（2026-11-18 审计 P0-1 修复）：
#   多空两腿各名义 1，τL/τS=各腿成分替换比例 → 总成交 Σ|Δw| = 2(τL+τS)，
#   单边成本 c 的全成本 = c·Σ|Δw| = 2c·(τL+τS)。
#   约定换手 to ≡ τL+τS = Σ|Δw|/2（双腿替换比例之和），净 = 毛 − 2·c·to。
#   evaluate/build_ls/core_net/FIM平价/日频引擎全部同此口径（test_cost_convention.py 回归）。
#   旧版 evaluate 仅计多头腿、build_ls 取多空平均 → 系统性少扣约一半，已修复。
COST = 0.0010          # 单边 10bp（新默认；旧参照 15bp=0.0015）
NQ = 10


def forward_returns(d) -> pd.DataFrame:
    """每个调仓日 t 的下月收益（t→次月末），tot_ret 复利，含退市。"""
    fwd = pd.DataFrame(np.nan, index=d.rebal, columns=d.ret.columns)
    rv = d.ret.values
    rpos = [d.ret.index.get_loc(t) for t in d.rebal]
    for k in range(len(d.rebal) - 1):
        a, b = rpos[k], rpos[k + 1]
        win = rv[a + 1:b + 1]
        fr = np.nanprod(1.0 + win, axis=0) - 1.0
        cnt = (~np.isnan(win)).sum(0)
        fr[cnt == 0] = np.nan
        fwd.iloc[k] = fr
    return fwd


def forward_returns_next_close(d, execution_lag: int = 1,
                               missing_policy: str = "nan") -> pd.DataFrame:
    """Monthly holding-window return for a close-finalized target.

    A target formed at close ``t`` executes at close ``t + execution_lag`` and
    first earns the next session's return. It is held through the next formation
    month-end. With ``execution_lag=1`` the window is ``t+2 .. next_month_end``;
    the next execution day's old-inventory carry belongs to the following month.
    ``missing_policy='nan'`` leaves all-NaN windows missing; ``'bridge'`` maps
    them to zero cash-bridge returns; ``'raise'`` rejects them.
    """
    if int(execution_lag) != execution_lag or execution_lag < 0:
        raise ValueError("execution_lag must be a non-negative integer")
    if missing_policy not in ("nan", "bridge", "raise"):
        raise ValueError("missing_policy must be 'nan', 'bridge' or 'raise'")
    execution_lag = int(execution_lag)
    fwd = pd.DataFrame(np.nan, index=d.rebal, columns=d.ret.columns)
    values = d.ret.values
    locations = [d.ret.index.get_loc(t) for t in d.rebal]
    for k in range(len(d.rebal) - 1):
        start = locations[k] + execution_lag + 1
        stop = locations[k + 1] + 1
        if stop > len(values):
            continue
        if start >= stop:
            raise ValueError(f"insufficient next-close holding window at {d.rebal[k]}")
        window = values[start:stop]
        result = np.nanprod(1.0 + window, axis=0) - 1.0
        count = (~np.isnan(window)).sum(0)
        missing = count == 0
        if missing_policy == "raise" and missing.any():
            raise ValueError(f"all-NaN next-close label window at {d.rebal[k]}")
        if missing_policy == "bridge":
            result[missing] = 0.0
        else:
            result[missing] = np.nan
        fwd.iloc[k] = result
    return fwd


def forward_returns_delayed(d, execution_lag: int = 1) -> pd.DataFrame:
    """Per-stock return after a close-finalized signal can actually execute.

    With ``execution_lag=1`` a target formed at close ``t`` trades at the next
    trading-day close. It first earns ``tot_ret`` on the following row and exits
    at the close one session after the next formation. The final formation may
    have no fully observed outcome and remains NaN. This label is intended for
    model fitting and validation under the same execution clock as the ledger.
    """
    if execution_lag < 1:
        raise ValueError("Delayed execution requires at least one trading session")
    fwd = pd.DataFrame(np.nan, index=d.rebal, columns=d.ret.columns)
    values = d.ret.values
    locations = [d.ret.index.get_loc(t) for t in d.rebal]
    for k in range(len(d.rebal) - 1):
        start = locations[k] + execution_lag + 1
        stop = locations[k + 1] + execution_lag + 1
        if stop > len(values):
            continue
        window = values[start:stop]
        result = np.nanprod(1.0 + window, axis=0) - 1.0
        count = (~np.isnan(window)).sum(0)
        result[count == 0] = np.nan
        fwd.iloc[k] = result
    return fwd


def monthly_rf(d) -> pd.Series:
    rf = d.ff["rf"].values
    rpos = [d.ret.index.get_loc(t) for t in d.rebal]
    out = {}
    for k in range(len(d.rebal) - 1):
        a, b = rpos[k], rpos[k + 1]
        out[d.rebal[k]] = np.nanprod(1.0 + rf[a + 1:b + 1]) - 1.0
    return pd.Series(out, name="rf_fwd")


def _leg_to(new: set, prev: set) -> float:
    """单腿换手贡献 = Σ|Δw|/2（等权目标权重差，统一口径）。
    进入 1/n_new、退出 1/n_prev、留仓 |1/n_new−1/n_prev|；恒规模时 = 名替换比例。"""
    n_new, n_prev = len(new), len(prev)
    if n_new == 0 and n_prev == 0:
        return 0.0
    w_new = 1.0 / n_new if n_new else 0.0
    w_old = 1.0 / n_prev if n_prev else 0.0
    enter, exit_, ret = new - prev, prev - new, new & prev
    return 0.5 * (len(enter) * w_new + len(exit_) * w_old + len(ret) * abs(w_new - w_old))


def evaluate(sig, d, fwd, name, cost=COST, nq=NQ, ppy=12,
             pit_selection=False, fwd_fallback=None):
    """ppy = rebalance periods per year (12 monthly, 52 weekly) for annualization.

    换手 to = τL+τS（多/空腿成分替换比例之和 = Σ|Δw|/2），净 = 毛 − 2·cost·to
    （统一成本口径，见模块头部）。首月建仓成本不计（与历史口径一致，to 从第2月起）。

    pit_selection=True（提示词 Section 二·1 修正）：分组前仅 dropna(信号,市值)（≤t），
      不再按【下月】收益可得性筛股（消除 C1-7 建仓前视）；缺失未来收益按明文规则
      fwd_fallback（tot_ret 含退市）→ 再缺失记 0（现金）。默认 False 保基线可比。

    已披露近似（R3 P2，负责人认可标注、不改行为以免破坏基线可比性）：
      * C1-7：分组前 dropna(f) 用【下月】收益可得性筛股——轻度前视，会剔除早退市者
        略美化（量级小，全项目历史口径一致）；严格无前视版 pit_selection=True。
      * B1-4：净收益用标量均值换手（net=ls−2c·mean(to)），故 net.std()==ls.std()，
        净夏普=毛夏普−常数拖动（非逐月换手净）；逐月净见 build_ls/core_net。
      * C1-9：首月建仓按均值换手近似（非逐名建仓成本）。
    """
    ics, ics_neu, ls_list, to_list = [], [], [], []
    dates = []
    dec_ew, dec_vw = [], []
    prev_long = None
    prev_short = None
    # The last rebalance has no subsequent holding interval in the dataset.
    sample = sig.index.intersection(d.rebal[:-1]) if pit_selection else sig.index
    for t in sample:
        s = sig.loc[t]
        f = fwd.loc[t]
        m = d.mcap.loc[t]
        if pit_selection:
            # 修正：仅 ≤t 信号+市值选股；缺失未来收益回退 fallback（含退市）→ 现金 0。
            fb = fwd_fallback.loc[t] if fwd_fallback is not None else pd.Series(np.nan, index=s.index)
            f = f.where(f.notna(), fb).fillna(0.0)
            df = pd.DataFrame({"s": s, "f": f, "m": m}).dropna(subset=["s", "m"])
        else:
            df = pd.DataFrame({"s": s, "f": f, "m": m}).dropna(subset=["s", "f", "m"])
        df = df[df["m"] > 0]
        if len(df) < nq * 5:
            # R2-N5-B1/E1-6：跳月必须重置 prev（与 build_ls/ls_names 同口径）——
            # 旧版保留陈旧 prev，跨缺口月按名替换计换手 → 与 build_ls 的 NaN 均值分裂。
            prev_long = prev_short = None
            continue
        dates.append(t)
        ics.append(df["s"].corr(df["f"], method="spearman"))
        # 市值中性：截面回归 s ~ 1 + log(mcap)，取残差
        X = np.column_stack([np.ones(len(df)), np.log(df["m"].values)])
        beta = np.linalg.lstsq(X, df["s"].values, rcond=None)[0]
        s_neu = df["s"].values - X @ beta
        ics_neu.append(pd.Series(s_neu, index=df.index).corr(df["f"], method="spearman"))
        # 十分组
        q = pd.qcut(df["s"].rank(method="first"), nq, labels=False)
        df["q"] = q
        ew = df.groupby("q")["f"].mean()
        df["wf"] = df["f"] * df["m"]
        vw = df.groupby("q")["wf"].sum() / df.groupby("q")["m"].sum()
        dec_ew.append(ew)
        dec_vw.append(vw)
        ls_list.append(ew.iloc[-1] - ew.iloc[0])
        long_names = set(df.index[df["q"] == nq - 1])
        short_names = set(df.index[df["q"] == 0])
        if prev_long is not None:
            # 全权重差/2（R2-P1-1 修复）：进入|Δw|=1/n_new、退出=1/n_prev、
            # 留仓=|1/n_new−1/n_prev|。恒腿规模时退化为 τL+τS；变规模月不再漏稀释。
            to_list.append(_leg_to(long_names, prev_long) + _leg_to(short_names, prev_short))
        prev_long, prev_short = long_names, short_names

    ic = pd.Series(ics, index=pd.DatetimeIndex(dates), name="IC")
    ic_neu = pd.Series(ics_neu, index=pd.DatetimeIndex(dates), name="IC_neu")
    ls = pd.Series(ls_list, index=pd.DatetimeIndex(dates), name="LS")
    dec_ew_m = pd.DataFrame(dec_ew).mean()
    dec_vw_m = pd.DataFrame(dec_vw).mean()
    to = float(np.mean(to_list)) if to_list else np.nan

    def icstat(x):
        mu, sd = x.mean(), x.std()
        return dict(mean=mu, std=sd, icir=mu / sd if sd else np.nan,
                    tstat=mu / sd * np.sqrt(len(x)) if sd else np.nan,
                    pos=float((x > 0).mean()))

    net = ls - 2 * cost * to
    res = dict(
        name=name, n_months=len(ic),
        ic=icstat(ic), ic_neutral=icstat(ic_neu),
        ls_ann=ls.mean() * ppy, ls_sharpe=ls.mean() / ls.std() * np.sqrt(ppy) if ls.std() else np.nan,
        ls_tstat=ls.mean() / ls.std() * np.sqrt(len(ls)) if ls.std() else np.nan,
        net_ann=net.mean() * ppy, net_sharpe=net.mean() / net.std() * np.sqrt(ppy) if net.std() else np.nan,
        turnover=to, decile_ew_ann=(dec_ew_m * ppy), decile_vw_ann=(dec_vw_m * ppy),
        ic_series=ic, ls_series=ls, net_series=net,
    )
    return res


def _mdd(curve):
    peak = curve.cummax().clip(lower=1.0)
    return float((curve / peak - 1).min())


def comomentum_timing(d, fwd, mom_sig, comom, cost=COST):
    """动量多空 + comomentum 择时（高拥挤减仓）。阈值用滚动中位数，无前视。"""
    # 动量多空月收益（顶/底十分位等权）
    ls = {}
    for t in mom_sig.index:
        s = mom_sig.loc[t].dropna()
        f = fwd.loc[t]
        if len(s) < NQ * 5:
            continue
        q = pd.qcut(s.rank(method="first"), NQ, labels=False)
        df = pd.DataFrame({"q": q, "f": f.reindex(s.index)})
        ew = df.groupby("q")["f"].mean()
        ls[t] = ew.iloc[-1] - ew.iloc[0]
    ls = pd.Series(ls, name="momLS").dropna()
    rf = monthly_rf(d)
    cm = comom.reindex(ls.index)
    thr = cm.rolling(60, min_periods=24).median()
    weight = (cm <= thr).astype(float)            # 低拥挤满仓，高拥挤空仓
    timed = weight * ls + (1 - weight) * rf.reindex(ls.index)
    # 统一成本口径：动量多空每腿月换手≈50% → to=τL+τS≈1.0，成本=2c·to。
    mom_to = 1.0
    net_ls = ls - 2 * cost * mom_to
    # 稳态投入月按 weight 承担成分换手成本；overlay 切换时长/空腿各调整 |Δweight|
    # 名义 → Σ|Δw|=2|Δweight| → 成本 2c|Δweight|（与净收益同口径）。
    net_timed = (timed - 2 * cost * mom_to * weight
                 - 2 * cost * weight.diff().abs().fillna(0))

    def perf(x):
        c = (1 + x).cumprod()
        return dict(ann=x.mean() * 12, sharpe=x.mean() / x.std() * np.sqrt(12) if x.std() else np.nan,
                    mdd=_mdd(c))

    lo = ls[cm <= cm.median()]
    hi = ls[cm > cm.median()]
    return dict(
        corr_comom_nextLS=float(cm.corr(ls)),
        low_comom_LS_ann=lo.mean() * 12, high_comom_LS_ann=hi.mean() * 12,
        always_on=perf(net_ls), timed=perf(net_timed),
        ls_series=ls, timed_series=net_timed, comom=cm, weight=weight,
    )


def plot_factor(res, path):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    dec = res["decile_ew_ann"]
    ax[0].bar(range(1, NQ + 1), dec.values, color="steelblue")
    ax[0].set_title(f"{res['name']}: decile ann. return (EW)")
    ax[0].set_xlabel("decile (low→high)"); ax[0].set_ylabel("annualized")
    ax[0].axhline(0, color="k", lw=0.5)
    ls_c = (1 + res["ls_series"]).cumprod()
    net_c = (1 + res["net_series"]).cumprod()
    ax[1].plot(ls_c.index, ls_c.values, label="gross LS")
    ax[1].plot(net_c.index, net_c.values, label="net LS")
    ax[1].set_yscale("log"); ax[1].legend(); ax[1].set_title("Long-short cumulative (log)")
    ic_c = res["ic_series"].cumsum()
    ax[2].plot(ic_c.index, ic_c.values, color="darkgreen")
    ax[2].set_title(f"Cumulative RankIC (mean={res['ic']['mean']:.3f})")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--univ", type=int, default=1000, help="市值 top-N 股票池")
    args = ap.parse_args()
    global OUT
    OUT = Path(__file__).resolve().parent / "output" / f"univ{args.univ}"
    OUT.mkdir(parents=True, exist_ok=True)

    print("[1/4] 准备数据 ...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    fwd = forward_returns(d)
    print(f"    {len(d.rebal)} 个调仓月，universe=top{args.univ}，平均 {d.univ.sum(axis=1).mean():.0f} 只", flush=True)

    print("[2/4] 构造因子 ...", flush=True)
    mom = raw_momentum(d)
    rev = short_term_reversal(d)
    rm = residual_momentum(d)
    rmm = residual_momentum_monthly(d)
    psb = ps_liquidity_beta(d)
    cm = comomentum(d)

    print("[3/4] 检验 ...", flush=True)
    results = [evaluate(rev, d, fwd, "short_term_reversal"),
               evaluate(mom, d, fwd, "raw_momentum"),
               evaluate(rm, d, fwd, "residual_momentum"),
               evaluate(rmm, d, fwd, "residual_momentum_monthly"),
               evaluate(psb, d, fwd, "ps_liquidity_beta")]
    timing = comomentum_timing(d, fwd, mom, cm)

    rows = []
    for r in results:
        rows.append(dict(
            factor=r["name"], months=r["n_months"],
            IC=r["ic"]["mean"], ICIR=r["ic"]["icir"], IC_t=r["ic"]["tstat"],
            IC_neu=r["ic_neutral"]["mean"], ICIR_neu=r["ic_neutral"]["icir"],
            LS_ann=r["ls_ann"], LS_sharpe=r["ls_sharpe"],
            net_ann=r["net_ann"], net_sharpe=r["net_sharpe"], turnover=r["turnover"],
        ))
        plot_factor(r, OUT / f"factor_{r['name']}.png")
        r["decile_ew_ann"].to_csv(OUT / f"deciles_{r['name']}.csv")
    summary = pd.DataFrame(rows).set_index("factor")
    summary.to_csv(OUT / "factor_summary.csv")
    # R3：top3000 跑同时刷新报告读取的 T0 canonical 文件（旧 t0_factor_summary.csv 无脚本
    # 写入＝陈旧 orphan；现由本流水线统一生成，与 alpha4 同 universe/同 evaluate 口径）。
    if args.univ == 3000:
        _res = Path(__file__).resolve().parent / "results"
        _res.mkdir(parents=True, exist_ok=True)
        summary.to_csv(_res / "t0_factor_summary.csv")
        copyfile(OUT / "factor_raw_momentum.png", _res / "t0_raw_momentum.png")
        print(f"    [T0] 已刷新 results/t0_factor_summary.csv（top3000，修复后口径）")

    print("\n===== 截面因子检验（成本后，月调仓，top1000 池）=====")
    print(summary.round(3).to_string())
    print("\n十分组年化收益（等权，D1→D10）:")
    for r in results:
        print(f"  {r['name']}: " + " ".join(f"{v*100:+.1f}" for v in r["decile_ew_ann"].values))

    print("\n===== Comomentum 动量择时 =====")
    print(f"  corr(comomentum, 下月动量LS) = {timing['corr_comom_nextLS']:+.3f}")
    print(f"  低拥挤月动量LS年化 {timing['low_comom_LS_ann']*100:+.1f}%  vs  高拥挤月 {timing['high_comom_LS_ann']*100:+.1f}%")
    ao, tm = timing["always_on"], timing["timed"]
    print(f"  始终持有动量: 年化 {ao['ann']*100:+.1f}% 夏普 {ao['sharpe']:.2f} 回撤 {ao['mdd']*100:.1f}%")
    print(f"  拥挤择时后  : 年化 {tm['ann']*100:+.1f}% 夏普 {tm['sharpe']:.2f} 回撤 {tm['mdd']*100:.1f}%")
    pd.DataFrame({"comom": timing["comom"], "momLS": timing["ls_series"],
                  "timed": timing["timed_series"]}).to_csv(OUT / "comomentum_timing.csv")

    print(f"\n[4/4] 结果已存到 {OUT}")


if __name__ == "__main__":
    main()
