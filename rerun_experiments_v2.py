"""综合重跑 v2（提示词 Phase 3-5，负责人「把所有需要重跑的都重跑」）。

一次加载数据复用，统一 flat10bp 成本口径（net=gross−2·C10·to，to=Σ|Δw|/2）：
  A. WQ40 信号衰减（实验1，最高优先）：月调 / 固定季末调仓 / 三相错季度各1/3。
     信号形成后第1/2/3月毛收益 + 换手节省 + 净夏普。固定方向/权重/池。
  B. 腿部贡献阶梯（Q2）：12-1动量 → +波动对冲(方向A) → B2核心 → B2+小盘 → B2+WQ40 → 旗舰。
     配对区块自助（block=6月,B=2000）净夏普差 vs 简单动量 CI。
  C. 空头价值（实验3）：多空核心 vs 高分多头+指数对冲（可比事前波动/beta）。
  D. Fix1 选股消融（敏感性）：小盘/WQ40 旧 vs pit_selection，旗舰传播。
用法：py rerun_experiments_v2.py  （重活，后台）
"""
from __future__ import annotations
import gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum, _monthly_factors
from factor_eval import forward_returns, _leg_to, COST
from characteristics_alpha import _monthly_from_daily
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4
from momentum_targetvol import build_ls, realized_vol
from portfolio_multifactor import zscore_frame, hedge_series
from portfolio_multifactor_strategy import build_intra_mom
from overnight_smallcap_leg import rank_band
from sota_additions import iv3_weights
from execution_capacity import ls_names2, core_overlay
import flagship_optimize as fo

R = Path(__file__).resolve().parent / "results"
C10 = 0.0010
NQ = 10


def sharpe(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(12)) if len(x) > 2 and x.std() > 0 else float("nan")


def net(gross, to):
    g = pd.Series(gross).dropna()
    t = pd.Series(to).reindex(g.index).fillna(0.0)
    return g - 2 * C10 * t


def block_bootstrap_diff(a, b, block=6, B=2000, seed=20261119):
    """配对区块自助：a-b 净夏普差的 95% CI（同月配对，区块重采样）。"""
    a = pd.Series(a).dropna(); b = pd.Series(b).dropna()
    idx = a.index.intersection(b.index)
    a, b = a.loc[idx].values, b.loc[idx].values
    n = len(a)
    if n < block * 2:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    diffs = []
    nblocks = int(np.ceil(n / block))
    for _ in range(B):
        starts = rng.integers(0, n - block + 1, nblocks)
        ia = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        sa = a[ia].mean() / a[ia].std() * np.sqrt(12) if a[ia].std() > 0 else 0
        sb = b[ia].mean() / b[ia].std() * np.sqrt(12) if b[ia].std() > 0 else 0
        diffs.append(sa - sb)
    diffs = np.array(diffs)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 50)), float(np.percentile(diffs, 97.5))


def decile_names(sig_row, mcap_row, mask_row, columns):
    idx = np.where(mask_row & np.isfinite(sig_row))[0]
    if len(idx) < NQ * 5:
        return None, None
    sv = pd.Series(sig_row[idx], index=idx)
    q = pd.qcut(sv.rank(method="first"), NQ, labels=False).values
    return set(columns[idx[q == NQ - 1]]), set(columns[idx[q == 0]])


def main():
    print("[1/5] 数据 + 信号 ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act],
                   d.ff, d.rebal, d.univ[act])
    args = SimpleNamespace(window=126, cap=1.5, target=0.12, beta_win=36)
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    fos = pd.read_csv(R / "flagship_opt_series_u3000.csv", index_col=0, parse_dates=True)
    wm_iv = fos["wm_iv"]; del fos; gc.collect()
    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    del g3; gc.collect()
    _, ls_m, _ = build_ls(d, zm); _, ls_i, _ = build_ls(d, zi); _, ls_h, _ = build_ls(d, zh52)
    w3 = iv3_weights({"m": ls_m, "i": ls_i, "h": ls_h}, 36, 0.6)
    compB2 = zm.mul(w3["m"], axis=0) + zi.fillna(0).mul(w3["i"], axis=0) + zh52.fillna(0).mul(w3["h"], axis=0)
    compA4 = fo.dyn_composite(zm, zi, wm_iv)
    # 小盘隔夜信号 + fwd_open
    with np.errstate(divide="ignore", invalid="ignore"):
        on = op / d.close.shift(1) - 1.0
    on_m = _monthly_from_daily(d, on); onv = on_m.values
    on_mom = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j in range(len(d.rebal)):
        if j < 13:
            continue
        block = onv[j - 12:j]; cnt = (~np.isnan(block)).sum(0)
        cum = np.nanprod(1.0 + block, axis=0) - 1.0; cum[cnt < 8] = np.nan
        on_mom.iloc[j] = np.where(d.univ.iloc[j].values, cum, np.nan)
    band = rank_band(d, d.rebal, 1000, 3000, top=3000)
    sigS = (-on_mom).where(band)
    rpos = [d.close.index.get_loc(t) for t in d.rebal]; opv = op.values
    fo_arr = np.full((len(d.rebal), opv.shape[1]), np.nan, dtype=np.float32)
    for k in range(len(d.rebal) - 1):
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        if b >= opv.shape[0]:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            fo_arr[k] = opv[b] / opv[a] - 1.0
    fwd_open = pd.DataFrame(fo_arr, index=d.rebal, columns=d.close.columns)
    g4 = all_chars_alpha4(d); w40 = g4["wq_alpha40"].where(d.univ)
    fwd40 = forward_returns(d)
    del g4, on, on_m, on_mom, onv, opv, fo_arr, ls_m, ls_i, ls_h, w3; gc.collect()

    # ---------- A. WQ40 衰减 ----------
    print("[2/5] A. WQ40 信号衰减（月调/季末/相错季度）...", flush=True)
    rebal = d.rebal
    months = rebal.month
    # 每个形成月 k 的多空名单 + 第1/2/3月毛收益
    namesL, namesS = [], []
    H = np.full((len(rebal), 3), np.nan)
    mc = d.mcap
    for k in range(len(rebal) - 3):
        mask_k = d.univ.iloc[k].values & np.isfinite(w40.iloc[k].values)
        L, S = decile_names(w40.iloc[k].values, mc.iloc[k].values, mask_k, d.close.columns.values)
        namesL.append(L); namesS.append(S)
        if L is None:
            continue
        li = d.close.columns.get_indexer(list(L)); si = d.close.columns.get_indexer(list(S))
        for h in range(3):
            mr = fwd40.iloc[k + h].values
            H[k, h] = np.nanmean(mr[li]) - np.nanmean(mr[si])
    # 月调：每月第1月收益；换手=名替换
    to_month = []
    prevL = prevS = None
    for k in range(len(rebal)):
        L = namesL[k] if k < len(namesL) else None
        S = namesS[k] if k < len(namesS) else None
        if L is None or prevL is None:
            to_month.append(0.0 if L is None else np.nan)
        else:
            to_month.append(_leg_to(L, prevL) + _leg_to(S, prevS))
        if L is not None:
            prevL, prevS = L, S
    gross_month = pd.Series(H[:, 0], index=rebal)
    to_month = pd.Series(to_month, index=rebal)
    # 季末调仓：3/6/9/12月形成，持有3月
    qend = [k for k in range(len(rebal) - 3) if months[k] % 3 == 0 and namesL[k] is not None]
    gross_q = pd.Series(np.nan, index=rebal); to_q = pd.Series(0.0, index=rebal)
    prevL = prevS = None
    for k in qend:
        L, S = namesL[k], namesS[k]
        tq = (_leg_to(L, prevL) + _leg_to(S, prevS)) if prevL is not None else 0.0
        for h in range(3):
            if k + h < len(rebal):
                gross_q.iloc[k + h] = H[k, h]      # 逐月真实 horizon 收益（非几何平滑，避免方差伪影）
                to_q.iloc[k + h] = tq / 3.0
        prevL, prevS = L, S
    # 相错季度各1/3：月m = (H[m,1]+H[m-1,2]+H[m-2,3])/3
    gross_stag = pd.Series(np.nan, index=rebal)
    for m in range(2, len(rebal)):
        vals = [H[m, 0], H[m - 1, 1], H[m - 2, 2]]
        if all(np.isfinite(v) for v in vals):
            gross_stag.iloc[m] = np.mean(vals)
    to_stag = to_month / 3.0   # 每月只换1/3
    rowsA = []
    for nm, g, t in [("月调", gross_month, to_month), ("季末调仓", gross_q, to_q), ("相错季度各1/3", gross_stag, to_stag)]:
        n = net(g, t)
        rowsA.append(dict(变体=nm, 毛夏普=sharpe(g), 净夏普=sharpe(n), 月均换手=float(pd.Series(t).mean()),
                          净年化=float(n.mean() * 12)))
    # 衰减：第1/2/3月毛收益（形成后）
    decay = dict(第1月=float(np.nanmean(H[:, 0])), 第2月=float(np.nanmean(H[:, 1])), 第3月=float(np.nanmean(H[:, 2])))
    pd.DataFrame(rowsA).to_csv(R / "exp_wq40_decay.csv", index=False)
    print(pd.DataFrame(rowsA).round(4).to_string(index=False), flush=True)
    print("  形成后毛收益衰减:", {k: round(v, 5) for k, v in decay.items()}, flush=True)

    # ---------- B. 腿部阶梯 ----------
    print("[3/5] B. 腿部贡献阶梯 + 配对自助 ...", flush=True)
    monthlyM, changedM, dailyM = ls_names2(d, zm, with_daily=True)
    coreM_g, levM = core_overlay(dailyM, monthlyM, d, args)
    monthlyB, changedB, dailyB = ls_names2(d, compB2, with_daily=True)
    coreB2_g, levB = core_overlay(dailyB, monthlyB, d, args)
    resS_old = ls_names2(d, sigS, stock_monthly=fwd_open)
    resW_old = ls_names2(d, w40, stock_monthly=fwd40)
    resS_pit = ls_names2(d, sigS, stock_monthly=fwd_open, pit_selection=True, fallback_monthly=fwd40)
    resW_pit = ls_names2(d, w40, stock_monthly=fwd40, pit_selection=True, fallback_monthly=fwd40)
    # 腿毛收益（月内买入持有，自洽）
    gS = resS_old[0]; gW = resW_old[0]
    toS = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in resS_old[1]], index=gS.index)
    toW = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in resW_old[1]], index=gW.index)
    # 核心净（逐月换手）：用 changedB 计 to
    toB = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in changedB], index=monthlyB.index)
    # 方向A核心净 = coreM_g（已overlay）− 成本（核心换手 toM）
    toM = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in changedM], index=monthlyM.index)
    # 阶梯（资本权重混合，flat10bp；核心净=overlay毛−2c·to_core·lev近似）
    idx = coreB2_g.dropna().index
    def align(x):
        return pd.Series(x).reindex(idx)
    coreB2_net = coreB2_g - 2 * C10 * align(toB).fillna(0) * align(levB).fillna(1)
    coreM_net = coreM_g.reindex(idx) - 2 * C10 * align(toM).fillna(0) * align(levM).fillna(1)
    gS_n = net(gS, toS).reindex(idx); gW_n = net(gW, toW).reindex(idx)
    # 纯动量多空（无overlay）净
    mom_ls = monthlyM.reindex(idx); mom_net = mom_ls - 2 * C10 * align(toM).fillna(0)
    ladder = {
        "12-1动量多空": mom_net,
        "+波动对冲(方向A)": coreM_net,
        "B2核心": coreB2_net,
        "B2+小盘24%": 0.76 * coreB2_net + 0.24 * gS_n,
        "B2+WQ40_20%": 0.80 * coreB2_net + 0.20 * gW_n,
        "旗舰56/24/20": 0.56 * coreB2_net + 0.24 * gS_n + 0.20 * gW_n,
    }
    rowsB = []
    base = ladder["+波动对冲(方向A)"]
    for nm, s in ladder.items():
        lo, med, hi = block_bootstrap_diff(s, base)
        rowsB.append(dict( rung=nm, 净夏普=sharpe(s), 净年化=float(s.mean() * 12),
                           vs方向A_Δ夏普=sharpe(s) - sharpe(base), CI_lo=lo, CI_med=med, CI_hi=hi))
    pd.DataFrame(rowsB).to_csv(R / "exp_leg_ladder.csv", index=False)
    print(pd.DataFrame(rowsB).round(4).to_string(index=False), flush=True)

    # ---------- C. 空头价值 ----------
    print("[4/5] C. 空头价值（多空 vs 多头+指数对冲）...", flush=True)
    # 多头-only：核心多头腿 + 指数对冲（beta对冲使可比）。用 monthlyB 多/空分解近似：
    # 多空核心 gross = coreB2_g；多头+对冲 = (多头腿收益 − beta_long·mk)·lev。
    # 简化：用核心 monthly 的多头半侧 vs 完整。这里用 hedge_series 的 mk。
    mk, beta = hedge_series(monthlyB, d, args.beta_win)
    # 多头腿月收益（重建多头-only decile）
    long_only = []
    for k in range(len(rebal) - 1):
        mask_k = d.univ.iloc[k].values & np.isfinite(compB2.iloc[k].values)
        L, S = decile_names(compB2.iloc[k].values, mc.iloc[k].values, mask_k, d.close.columns.values)
        if L is None:
            long_only.append(np.nan); continue
        li = d.close.columns.get_indexer(list(L))
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        win = d.ret.values[a:b]
        long_only.append(float(np.nanprod(1.0 + np.nanmean(win[:, li], axis=1)) - 1.0))
    long_only = pd.Series(long_only, index=rebal[:len(long_only)]).reindex(monthlyB.index)
    # 多头+指数对冲：lev 使波动可比核心，beta 对冲
    lev_lo = (args.target / long_only.rolling(126, min_periods=60).std().reindex(monthlyB.index)).clip(upper=args.cap).fillna(1.0)
    long_hedged = (long_only - beta * mk.reindex(monthlyB.index)) * lev_lo
    rowsC = []
    for nm, s in [("多空核心(B2)", coreB2_g.reindex(idx)), ("多头+指数对冲", long_hedged.reindex(idx))]:
        rowsC.append(dict(变体=nm, 毛夏普=sharpe(s), 净夏普=sharpe(s - 2 * C10 * align(toB).fillna(0) * align(levB).fillna(1))))
    pd.DataFrame(rowsC).to_csv(R / "exp_short_value.csv", index=False)
    print(pd.DataFrame(rowsC).round(4).to_string(index=False), flush=True)
    print("  （借券费盈亏平衡/代理误差需逐名空头分解，staged 下一步）", flush=True)

    # ---------- D. Fix1 选股消融 ----------
    print("[5/5] D. Fix1 选股消融（旗舰传播，敏感性）...", flush=True)
    gS_pit = resS_pit[0]; gW_pit = resW_pit[0]
    toS_pit = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in resS_pit[1]], index=gS_pit.index)
    toW_pit = pd.Series([_leg_to(c[0], c[1]) + _leg_to(c[2], c[3]) for c in resW_pit[1]], index=gW_pit.index)
    gS_pit_n = net(gS_pit, toS_pit).reindex(idx); gW_pit_n = net(gW_pit, toW_pit).reindex(idx)
    flag_old = 0.56 * coreB2_net + 0.24 * gS_n + 0.20 * gW_n
    flag_pit = 0.56 * coreB2_net + 0.24 * gS_pit_n + 0.20 * gW_pit_n
    rowsD = [dict(版本="旧选股", 旗舰净夏普=sharpe(flag_old)),
             dict(版本="Fix1选股", 旗舰净夏普=sharpe(flag_pit)),
             dict(版本="Δ", 旗舰净夏普=sharpe(flag_pit) - sharpe(flag_old))]
    pd.DataFrame(rowsD).to_csv(R / "exp_fix1_ablation.csv", index=False)
    print(pd.DataFrame(rowsD).round(4).to_string(index=False), flush=True)
    print("\n已存 results/exp_wq40_decay.csv / exp_leg_ladder.csv / exp_short_value.csv / exp_fix1_ablation.csv", flush=True)


if __name__ == "__main__":
    main()