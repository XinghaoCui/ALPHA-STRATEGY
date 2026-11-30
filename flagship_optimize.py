"""旗舰权重优化（负责人 2026-11-17 指令②③，任务 #94/#95）：组合优化方法探索
信号层 mom/intra=0.5/0.5 与资本层 核心/小盘腿=0.8/0.2 能否更好。

哲学（负责人 2026-11-17）：别因过拟合顾虑拒试——风险平价/均值-方差/动态载荷都试，
用【滚动样本外】保可信；容量从宽（资金体量小、10bp 合理），小盘腿配比大胆上扫。

两层 × 两类方法（诚实区分）：
  A 信号层（核心内部 mom/intra 复合权重）：
    A1 静态网格 wm∈{0.3..0.7}（全样本描述性，非 OOS，明确标注）；
    A2 滚动择优：每月用过去36/60月净夏普选网格权重（shift(1) 只用≤t−1）＝walk-forward；
    A3 滚动 IC 加权：wm ∝ max(过去24月平均IC, 0)，clip[0.2,0.8]，shift(1)；
    A4 信号级逆波动（风险平价）：wm = σ_intra/(σ_mom+σ_intra)，滚动36月，shift(1)。
  B 资本层（核心 net + 小盘腿 net 的混合权重 w_s）：
    B1 静态上扫 w_s∈{0..0.6}（全样本描述性；容量从宽，30%+ 不再一票否决）；
    B2 风险平价（两资产 ERC=逆波动精确解）：w_s = σ_c/(σ_c+σ_s)，滚动36月，shift(1)；
    B3 滚动最大夏普（均值-方差切线，Ledoit-Wolf 收缩协方差 + μ 向均值收缩 δ=0.5，
       权重和=1，w_s clip[0,0.6]），窗36/60月，只用≤t−1；
    B4 滚动夏普比例：w_s ∝ max(过去24月夏普,0)，clip[0,0.6]，shift(1)。
  动态资本权重换仓成本：comb_net = (1−w)·core_net + w·sleeve_net − 2·c·|Δw|。

判据：动态方法一律报【OOS 窗（热身期满后）】与固定 0.2 先验同窗对比的 Δ净夏普；
静态网格只作描述性参考（负责人知情：全样本挑权重=事后选择）。另报 2016+ 子时段。
严格无前视：所有滚动估计 shift(1)（只用≤t−1 已实现收益）；信号 z 仅当月截面；
σ̂/β 沿用已验证口径；tot_ret 含退市。成本默认单边 10bp（另列 15bp 参照）。
内存卫生：op/cl 用完即 del；重中间框 del+gc；单进程串行。
结果（派生聚合，无原始授权数据）-> results/flagship_opt_*。中文标签。
用法：PYTHONIOENCODING=utf-8 py flagship_optimize.py [--univ 3000]
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from sklearn.covariance import LedoitWolf

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import forward_returns, evaluate, COST
from characteristics_alpha import _monthly_from_daily
from momentum_targetvol import build_ls, realized_vol, perf
from portfolio_multifactor import zscore_frame, hedge_series
from overnight_smallcap_leg import rank_band, net_sharpe
from portfolio_multifactor_strategy import build_intra_mom, core_net
from labels_zh import zh

RESULTS = Path(__file__).resolve().parent / "results"
PRIMARY_BAND = (1000, 3000)
WM_GRID = [0.3, 0.4, 0.5, 0.6, 0.7]          # 信号层 mom 权重（intra=1−wm）
WS_STATIC = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]   # 资本层小盘腿权重（容量从宽上扫）
WS_CAP = 0.6                                  # 动态资本权重上限（先验，非事后挑）
COST_REF = 0.0015                             # 15bp 参照
SQRT12 = np.sqrt(12.0)


def rolling_sharpe(x: pd.Series, win: int, minp: int | None = None) -> pd.Series:
    mu = x.rolling(win, min_periods=minp or win).mean()
    sd = x.rolling(win, min_periods=minp or win).std()
    return (mu / sd * SQRT12).shift(1)        # 只用 ≤t−1 → 作用于 t→t+1


def monthly_ic(z: pd.DataFrame, fwd: pd.DataFrame, univ: pd.DataFrame) -> pd.Series:
    """逐月截面 RankIC（z 信号 vs 下月 tot_ret 复利前向收益）。仅当月截面，无前视。"""
    out = {}
    zv, fv, uv = z.values, fwd.values, univ.values
    for k, t in enumerate(z.index):
        m = uv[k] & np.isfinite(zv[k]) & np.isfinite(fv[k])
        if m.sum() < 50:
            out[t] = np.nan
            continue
        out[t] = pd.Series(zv[k][m]).corr(pd.Series(fv[k][m]), method="spearman")
    return pd.Series(out, name="IC")


def dyn_composite(zm: pd.DataFrame, zi: pd.DataFrame, wm: pd.Series) -> pd.DataFrame:
    """时变权重复合：comp[t] = wm_t·z_mom[t] + (1−wm_t)·z_intra[t]（intra 缺失补0，
    mom 缺失保留 NaN→剔除该股，与旗舰 C1 同口径）。wm 已 shift(1) 无前视。"""
    comp = pd.DataFrame(np.nan, index=zm.index, columns=zm.columns)
    wv = wm.reindex(zm.index).fillna(0.5).values
    mv, iv = zm.values, zi.fillna(0.0).values
    for k in range(len(zm.index)):
        comp.iloc[k] = wv[k] * mv[k] + (1.0 - wv[k]) * iv[k]
    return comp


def blend(core: pd.Series, sleeve: pd.Series, ws: pd.Series, cost: float,
          charge_rebal: bool) -> pd.Series:
    idx = core.index.intersection(sleeve.index)
    w = ws.reindex(idx).fillna(0.2)
    comb = (1.0 - w) * core.reindex(idx) + w * sleeve.reindex(idx)
    if charge_rebal:
        comb = comb - 2.0 * cost * w.diff().abs().fillna(0.0)
    return comb


def perf_row(name: str, s: pd.Series, **extra) -> dict:
    p = perf(s)
    return dict(方案=name, **{f"净_{k}": v for k, v in p.items()},
                净夏普2016起=perf(s.loc["2016-01-01":])["sharpe"], **extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--window", type=int, default=126)
    ap.add_argument("--cap", type=float, default=1.5)
    ap.add_argument("--target", type=float, default=0.12)
    ap.add_argument("--beta-win", type=int, default=36)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f"u{args.univ}"
    c10 = COST

    print("[1/7] 准备数据 + 裁活跃列 + 日频 open/close 只载一次 ...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    active = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active],
                   d.dollarvol[active], d.ff, d.rebal, d.univ[active])
    print(f"    {len(d.rebal)} 月, top{args.univ}; 活跃列 {len(active)}", flush=True)
    px = load_crsp(columns=["permno", "date", "adjopen", "adjclose"],
                   start=args.start, end=args.end, float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    cl = px.pivot(index="date", columns="permno", values="adjclose").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    cl = cl.reindex(index=d.close.index, columns=d.close.columns)

    print("[2/7] 成分：mom/intra z 帧 + 隔夜小盘腿 + IC/独立LS ...", flush=True)
    mom = raw_momentum(d)
    intra = build_intra_mom(d, op, cl)
    zm = zscore_frame(mom, d.univ)
    zi = zscore_frame(intra, d.univ)
    del mom, intra; gc.collect()
    # 隔夜反转小盘腿（与旗舰同口径）
    with np.errstate(divide="ignore", invalid="ignore"):
        on = op / cl.shift(1) - 1.0
    on_m = _monthly_from_daily(d, on)
    onv = on_m.values
    on_mom = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j in range(len(d.rebal)):
        if j < 13:
            continue
        block = onv[j - 12:j]
        cnt = (~np.isnan(block)).sum(0)
        cum = np.nanprod(1.0 + block, axis=0) - 1.0
        cum[cnt < 8] = np.nan
        on_mom.iloc[j] = np.where(d.univ.iloc[j].values, cum, np.nan)
    oriented_on = -on_mom
    del on_m, on, on_mom; gc.collect()
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    opv = op.values
    fo = np.full((len(d.rebal), opv.shape[1]), np.nan, dtype=np.float32)
    for k in range(len(d.rebal) - 1):
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        if b >= opv.shape[0]:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            fo[k] = opv[b] / opv[a] - 1.0
    fwd_open = pd.DataFrame(fo, index=d.rebal, columns=d.close.columns)
    del fo, op, cl, opv; gc.collect()          # 日频面板用完即释放
    band = rank_band(d, d.rebal, *PRIMARY_BAND, top=args.univ)
    sleeve_r = evaluate(oriented_on.where(band), d, fwd_open, "小盘隔夜腿")
    sleeve_ls, sleeve_to = sleeve_r["ls_series"], sleeve_r["turnover"]
    sleeve10 = sleeve_ls - 2 * c10 * sleeve_to
    sleeve15 = sleeve_ls - 2 * COST_REF * sleeve_to
    del oriented_on, band, sleeve_r; gc.collect()
    print(f"    小盘腿 standalone 净夏普@10bp={net_sharpe(sleeve_ls, sleeve_to, c10):+.3f}"
          f" 换手={sleeve_to:.3f}", flush=True)
    # IC 与独立因子 LS（供 A3/A4 动态权重）
    fwd = forward_returns(d)
    ic_m = monthly_ic(zm, fwd, d.univ)
    ic_i = monthly_ic(zi, fwd, d.univ)
    _, ls_m, _ = build_ls(d, zm)
    _, ls_i, _ = build_ls(d, zi)
    del fwd; gc.collect()

    print("[3/7] A1 信号层静态网格（全样本描述性）+ sanity ...", flush=True)
    sig_rows, grid_net = [], {}
    for wm in WM_GRID:
        comp = wm * zm + (1.0 - wm) * zi.fillna(0.0)
        net = core_net(d, comp, args, c10)
        grid_net[f"wm{wm:.1f}"] = net
        sig_rows.append(perf_row(f"A1静态 wm={wm:.1f}", net, 类型="静态描述性"))
        print(f"    wm={wm:.1f} 核心净夏普@10bp={perf(net)['sharpe']:.4f}", flush=True)
        del comp, net; gc.collect()
    grid_df = pd.DataFrame(grid_net)
    # sanity 对齐旗舰 stats 口径：核心净收益在 核心∩小盘腿 共同月窗上评估
    # 锚点改读同批重跑的 portfolio_mf_strategy_stats（审计 P1-I：不硬编码旧口径数字）
    _mfs = pd.read_csv(RESULTS / f"portfolio_mf_strategy_stats_{tag}.csv", index_col=[0, 1, 2])
    _c1_anchor = float(_mfs.loc[("C1动量+日内", "10bp默认", 0.0), "净夏普"])
    common0 = grid_df["wm0.5"].index.intersection(sleeve10.index)
    base = perf(grid_df["wm0.5"].reindex(common0))["sharpe"]
    print(f"    [sanity] wm=0.5 核心净夏普(共同窗)={base:.4f}（旗舰 C1 基线 {_c1_anchor:.4f}）", flush=True)
    assert abs(base - _c1_anchor) < 0.01, "sanity 失败：C1 核心基线不对齐"
    core10 = grid_df["wm0.5"]                     # 旗舰核心（资本层用）
    core15 = core_net(d, 0.5 * zm + 0.5 * zi.fillna(0.0), args, COST_REF)

    print("[4/7] A2/A3/A4 信号层动态权重（滚动 OOS，shift(1)）...", flush=True)
    sig_series = {"A1静态0.5": core10}
    # A2 滚动择优（过去36/60月净夏普 argmax 选网格权重）
    for win in (36, 60):
        mu = grid_df.rolling(win).mean()
        sd = grid_df.rolling(win).std()
        tr = (mu / sd * SQRT12).shift(1)
        # pandas 3.0 idxmax 遇全 NA 行会抛错 → numpy 带守卫 argmax
        tv = tr.values
        valid = np.isfinite(tv).any(1)
        am = np.where(valid, np.nanargmax(np.where(np.isfinite(tv), tv, -np.inf), axis=1),
                      grid_df.columns.get_loc("wm0.5"))
        sel = pd.Series(grid_df.columns[am], index=grid_df.index)
        cols = grid_df.columns.get_indexer(sel)
        s = pd.Series(grid_df.values[np.arange(len(grid_df)), cols], index=grid_df.index)
        nm = f"A2滚动择优{win}月"
        sig_series[nm] = s
        sig_rows.append(perf_row(nm, s, 类型="滚动OOS",
                                 平均wm=float(sel.str.slice(2).astype(float).mean())))
        print(f"    {nm} 核心净夏普={perf(s)['sharpe']:.4f}", flush=True)
    # A3 滚动 IC 加权
    icm = ic_m.rolling(24, min_periods=12).mean().shift(1).clip(lower=0.0)
    ici = ic_i.rolling(24, min_periods=12).mean().shift(1).clip(lower=0.0)
    tot = icm + ici
    wm_ic = (icm / tot).where(tot > 0, 0.5).clip(0.2, 0.8)
    s = core_net(d, dyn_composite(zm, zi, wm_ic), args, c10)
    sig_series["A3滚动IC加权24月"] = s
    sig_rows.append(perf_row("A3滚动IC加权24月", s, 类型="滚动OOS", 平均wm=float(wm_ic.mean())))
    print(f"    A3滚动IC加权 核心净夏普={perf(s)['sharpe']:.4f} 平均wm={wm_ic.mean():.3f}", flush=True)
    # A4 信号级逆波动（风险平价）
    sm = ls_m.rolling(36, min_periods=24).std().shift(1)
    si = ls_i.rolling(36, min_periods=24).std().shift(1)
    wm_iv = (si / (sm + si)).clip(0.2, 0.8)
    s = core_net(d, dyn_composite(zm, zi, wm_iv), args, c10)
    sig_series["A4信号逆波动36月"] = s
    sig_rows.append(perf_row("A4信号逆波动36月", s, 类型="滚动OOS", 平均wm=float(wm_iv.mean())))
    print(f"    A4信号逆波动 核心净夏普={perf(s)['sharpe']:.4f} 平均wm={wm_iv.mean():.3f}", flush=True)
    del ls_m, ls_i, sm, si; gc.collect()

    print("[5/7] B1 资本层静态上扫（容量从宽；全样本描述性）...", flush=True)
    cap_rows, cap_static = [], {}
    for ws in WS_STATIC:
        comb = blend(core10, sleeve10, pd.Series(ws, index=core10.index), c10, False)
        cap_static[ws] = comb
        cap_rows.append(perf_row(f"B1静态 w_s={ws:.1f}", comb, 类型="静态描述性", 核心="C1"))
        print(f"    w_s={ws:.1f} 组合净夏普@10bp={perf(comb)['sharpe']:.4f} "
              f"净MDD={perf(comb)['mdd']*100:.1f}%", flush=True)
    for ws in (0.2, 0.3, 0.4, 0.5):
        comb = blend(core15, sleeve15, pd.Series(ws, index=core15.index), COST_REF, False)
        cap_rows.append(perf_row(f"B1静态15bp w_s={ws:.1f}", comb, 类型="静态描述性@15bp", 核心="C1"))
    # A4 核心静态拼腿（供 flagship_revisit 跨脚本 sanity 锚点，单一事实来源）
    coreA4 = sig_series["A4信号逆波动36月"]
    for ws in (0.2, 0.3):
        combA4 = blend(coreA4, sleeve10, pd.Series(ws, index=coreA4.index), c10, False)
        cap_rows.append(perf_row(f"A4静态 w_s={ws:.1f}", combA4, 类型="静态描述性", 核心="A4"))
    flag20 = perf(cap_static[0.2])["sharpe"]
    _flag_anchor = float(_mfs.loc[("C1动量+日内", "10bp默认", 0.2), "净夏普"])
    print(f"    [sanity] w_s=0.2 旗舰净夏普={flag20:.4f}（基线 {_flag_anchor:.4f}）", flush=True)
    assert abs(flag20 - _flag_anchor) < 0.01, "sanity 失败：旗舰基线不对齐"

    print("[6/7] B2/B3/B4 资本层动态权重（滚动 OOS + 换仓成本）...", flush=True)
    idx = core10.index.intersection(sleeve10.index)
    ca, sa = core10.reindex(idx), sleeve10.reindex(idx)
    two = pd.DataFrame({"core": ca, "sleeve": sa})
    ws_store, cap_dyn = {}, {}
    # B2 风险平价（两资产 ERC=逆波动）
    sc = ca.rolling(36, min_periods=24).std().shift(1)
    ss = sa.rolling(36, min_periods=24).std().shift(1)
    ws_store["B2风险平价36月"] = (sc / (sc + ss)).clip(0.0, WS_CAP).fillna(0.2)
    # B3 滚动最大夏普（Ledoit-Wolf + μ 收缩 δ=0.5，切线权重和=1）
    for win in (36, 60):
        wts = np.full(len(idx), 0.2)
        X = two.values
        for k in range(win, len(idx)):
            hist = X[k - win:k]                 # 只用 ≤t−1 的已实现月收益
            hist = hist[np.isfinite(hist).all(1)]   # 早期 NaN 月剔除
            if len(hist) < 24:
                continue
            mu = hist.mean(0)
            mu = 0.5 * mu + 0.5 * mu.mean()     # μ 向均值收缩
            cov = LedoitWolf().fit(hist).covariance_
            try:
                raw = np.linalg.solve(cov, mu)
            except np.linalg.LinAlgError:
                continue
            den = raw.sum()
            if den <= 0:
                continue
            w = raw / den
            wts[k] = float(np.clip(w[1], 0.0, WS_CAP))
        ws_store[f"B3最大夏普{win}月"] = pd.Series(wts, index=idx)
    # B4 滚动夏普比例
    shc = rolling_sharpe(ca, 24, 12).clip(lower=0.0)
    shs = rolling_sharpe(sa, 24, 12).clip(lower=0.0)
    tot = shc + shs
    ws_store["B4夏普比例24月"] = (shs / tot).where(tot > 0, 0.2).clip(0.0, WS_CAP).fillna(0.2)
    # OOS 窗＝热身期满（36月）后；固定 0.2 同窗对比
    oos_start = idx[36]
    fixed_oos = perf(blend(ca, sa, pd.Series(0.2, index=idx), c10, False).loc[oos_start:])
    for nm, ws in ws_store.items():
        comb = blend(ca, sa, ws, c10, True)
        cap_dyn[nm] = comb
        p_full, p_oos = perf(comb), perf(comb.loc[oos_start:])
        cap_rows.append(dict(方案=nm, 类型="滚动OOS", 核心="C1",
                             **{f"净_{k}": v for k, v in p_full.items()},
                             净夏普2016起=perf(comb.loc["2016-01-01":])["sharpe"],
                             OOS净夏普=p_oos["sharpe"], OOS净MDD=p_oos["mdd"],
                             OOSΔvs固定20=p_oos["sharpe"] - fixed_oos["sharpe"],
                             平均w_s=float(ws.loc[oos_start:].mean()),
                             w_s最大=float(ws.max())))
        print(f"    {nm} 全样本净夏普={p_full['sharpe']:.4f} "
              f"OOS({oos_start.date()}起)={p_oos['sharpe']:.4f} "
              f"Δvs固定20%={p_oos['sharpe']-fixed_oos['sharpe']:+.4f} "
              f"平均w_s={ws.loc[oos_start:].mean():.3f}", flush=True)
    cap_rows.append(dict(方案="固定20%先验(OOS同窗)", 类型="基线", 核心="C1",
                         **{f"净_{k}": v for k, v in fixed_oos.items()},
                         OOS净夏普=fixed_oos["sharpe"], OOS净MDD=fixed_oos["mdd"],
                         OOSΔvs固定20=0.0, 平均w_s=0.2, w_s最大=0.2))

    # Select on the first half of common post-warmup dates and evaluate once on the rest.
    candidates = {nm: v for nm, v in sig_series.items() if nm != "A1静态0.5"}
    common = pd.concat([*candidates.values(), *cap_dyn.values()], axis=1).loc[oos_start:].dropna().index
    if len(common) < 24:
        raise ValueError("选择窗与留出窗各至少需要12个共同月份")
    split = len(common) // 2
    select_dates, test_dates = common[:split], common[split:]
    best_sig = max(candidates, key=lambda nm: perf(candidates[nm].loc[select_dates])["sharpe"])
    best_cap = max(cap_dyn, key=lambda nm: perf(cap_dyn[nm].loc[select_dates])["sharpe"])
    best_core = sig_series[best_sig]
    ws_best = ws_store[best_cap]
    final = blend(best_core, sleeve10, ws_best, c10, True)
    p_final = perf(final)
    p_final_oos = perf(final.loc[test_dates])
    print(f"    [候选旗舰2] {best_sig} × {best_cap}：全样本净夏普={p_final['sharpe']:.4f} "
          f"OOS={p_final_oos['sharpe']:.4f} 净MDD={p_final['mdd']*100:.1f}% "
          f"vs 旗舰{flag20:.4f} Δ={p_final['sharpe']-flag20:+.4f}", flush=True)
    sig_series["候选旗舰2"] = final
    cap_dyn["候选旗舰2"] = final

    fig, ax = plt.subplots(2, 2, figsize=(16, 10))
    for nm, color in [("A1静态0.5", "tab:red"), ("A2滚动择优36月", "tab:orange"),
                      ("A3滚动IC加权24月", "tab:blue"), ("A4信号逆波动36月", "tab:green")]:
        s = sig_series[nm].dropna()
        c = (1 + s).cumprod()
        ax[0, 0].plot(c.index, c.values, label=nm, color=color, lw=1.0)
    ax[0, 0].set_yscale("log"); ax[0, 0].legend(fontsize=8)
    ax[0, 0].set_title("A 信号层：核心累计净值（@10bp，log）")
    wss = sorted(cap_static)
    shp = [perf(cap_static[w])["sharpe"] for w in wss]
    ax[0, 1].plot(wss, shp, "o-", color="tab:blue")
    ax[0, 1].axvline(0.2, color="red", ls="--", lw=1, label="20%先验")
    ax[0, 1].set_xlabel("小盘腿资本权重 w_s"); ax[0, 1].set_ylabel("全样本净夏普")
    ax[0, 1].legend(fontsize=8)
    ax[0, 1].set_title("B1 资本层静态上扫（描述性，容量从宽）")
    for nm, color in [("B2风险平价36月", "tab:green"), ("B3最大夏普36月", "tab:purple"),
                      ("B4夏普比例24月", "tab:orange")]:
        s = cap_dyn[nm].dropna()
        c = (1 + s).cumprod()
        ax[1, 0].plot(c.index, c.values, label=nm, color=color, lw=1.0)
    s = cap_static[0.2].dropna(); c = (1 + s).cumprod()
    ax[1, 0].plot(c.index, c.values, label="固定20%先验", color="tab:red", lw=1.2)
    s = final.dropna(); c = (1 + s).cumprod()
    ax[1, 0].plot(c.index, c.values, label="候选旗舰2", color="k", lw=1.2, ls="--")
    ax[1, 0].set_yscale("log"); ax[1, 0].legend(fontsize=8)
    ax[1, 0].set_title("B 资本层动态 vs 固定（@10bp，log）")
    for nm, color in [("B2风险平价36月", "tab:green"), ("B3最大夏普36月", "tab:purple"),
                      ("B4夏普比例24月", "tab:orange")]:
        ax[1, 1].plot(ws_store[nm].index, ws_store[nm].values, label=nm, color=color, lw=0.9)
    ax[1, 1].axhline(0.2, color="red", ls="--", lw=1)
    ax[1, 1].set_ylim(-0.02, 0.65); ax[1, 1].legend(fontsize=8)
    ax[1, 1].set_title("动态小盘腿权重 w_s（滚动 OOS，帽0.6）")
    fig.tight_layout()
    fig.savefig(RESULTS / f"flagship_opt_{tag}.png", dpi=110)
    plt.close(fig)

    pd.DataFrame(sig_rows).set_index("方案").to_csv(RESULTS / f"flagship_opt_signal_{tag}.csv")
    pd.DataFrame(cap_rows).set_index("方案").to_csv(RESULTS / f"flagship_opt_capital_{tag}.csv")
    out = pd.DataFrame({**{f"sig_{k}": v for k, v in sig_series.items()},
                        **{f"cap_{k}": v for k, v in cap_dyn.items()},
                        **{f"ws_{k}": v for k, v in ws_store.items()},
                        "core10": core10, "sleeve10": sleeve10,
                        "wm_ic": wm_ic, "wm_iv": wm_iv})
    out.index.name = "date"
    out.to_csv(RESULTS / f"flagship_opt_series_{tag}.csv")
    meta = pd.Series({
        "sanity_C1核心10bp": base, "sanity_旗舰20pct10bp": flag20,
        "OOS起点": str(oos_start.date()),
        "信号层OOS最优": best_sig, "资本层OOS最优": best_cap,
        "选择截止": str(select_dates[-1].date()), "候选留出起点": str(test_dates[0].date()),
        "候选旗舰2全样本净夏普": p_final["sharpe"],
        "候选旗舰2OOS净夏普": p_final_oos["sharpe"],
        "候选旗舰2净MDD": p_final["mdd"],
        "候选旗舰2Δvs旗舰": p_final["sharpe"] - flag20,
        "固定20pctOOS净夏普": perf(blend(ca, sa, pd.Series(0.2, index=idx), c10, False).loc[test_dates])["sharpe"],
    }, name="value")
    meta.to_csv(RESULTS / f"flagship_opt_meta_{tag}.csv")
    print(f"\n已存到 {RESULTS}: flagship_opt_signal_{tag}.csv / _capital_{tag}.csv /"
          f" _series_{tag}.csv / _meta_{tag}.csv / _{tag}.png", flush=True)
    del grid_df, grid_net, sig_series, cap_dyn, cap_static, ws_store, out
    del zm, zi, d, core10, core15, sleeve10, sleeve15, ca, sa, two
    gc.collect()


if __name__ == "__main__":
    main()
