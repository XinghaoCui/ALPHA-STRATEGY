"""方案二 · 执行/容量/成本工程（FIM 口径，负责人 2026-11-18 指令）。

V0：B2 核心 + 隔夜小盘 + wq40，56/24/20，沿用 batch-10 的单腿 $1M FIM 口径。
V1：事先指定的一档缓冲带——十分位入场，跌出两端二十分位才退出；持仓数保持稳定。
V2：wq40 季末调仓、季内沿用旧信号，毛收益与成本都按实际持仓重算。
V3：ADV≥$1M、价格≥$5、stale≤20%，核心与两腿的毛收益和成本都按新 universe 重算。
V4：按当月实际多空持仓 ADV 计算参与率，中位数 1% 容量帽；另用总资金 $1M、
    逐名目标权重差（含资本权重变化）计算精确 FIM 成本。V0T 是同口径固定权重基线。

重要纠错：首版 V1/V2/V3 错把旧基线毛收益套到新成本上，且 V1 持仓逐月收缩；
首版 V4 用整个 size band 而非实际持仓估算参与率。这些结果已全部作废。
用法：PYTHONIOENCODING=utf-8 py execution_capacity.py
"""
from __future__ import annotations

import gc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from data_loader import load_crsp
from factors import FactorData, prepare, raw_momentum
from factor_eval import forward_returns, evaluate
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4
from characteristics_alpha import _monthly_from_daily
from momentum_targetvol import build_ls, realized_vol, perf
from portfolio_multifactor import zscore_frame, hedge_series
from portfolio_multifactor_strategy import build_intra_mom, core_net
from flagship_optimize import dyn_composite
from overnight_smallcap_leg import rank_band, raw_price_panel
from sota_additions import iv3_weights
from rerun_sota_costv2 import (cost_series, adv_median, FIM_MI_BP, OPEN_PREMIUM_BP,
                               ADV_MED_FALLBACK, C10, core_cost_inputs)

R = Path(__file__).resolve().parent / "results"
NQ = 10
K_MAIN = 1e6


def ls_names2(d, sig, mask=None, banding=False, with_daily=False, stock_monthly=None,
              pit_selection=False, fallback_monthly=None):
    """十分位等权 LS，返回毛收益和真实持仓变化；banding 为 10% 入场/20% 退出。

    stock_monthly 可传入 open→open 个股月收益；否则用 d.ret 生成 close→close 收益。
    with_daily=True 时额外返回日收益，供核心 target-vol 覆盖层使用。

    pit_selection=True（提示词 Section 二·1 修正）：选股宇宙仅按 ≤t 信号+市值（不再按
      未来月收益可得性筛股，消除建仓前视）；缺失未来收益按明文规则回退——
      fallback_monthly（tot_ret 含退市现金流）→ 再缺失记 0（现金回收）。默认 False 保基线。
    """
    if stock_monthly is not None and with_daily:
        raise ValueError("个股月收益模式不支持 with_daily")
    rv = d.ret.values
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    if mask is None:
        # evaluate 不额外叠 d.univ；信号自身已经含 universe。V3 会显式传自定义 mask。
        mask = (d.univ if stock_monthly is None else
                pd.DataFrame(True, index=d.rebal, columns=d.close.columns))
    m_dates, m_val, changed = [], [], []
    daily_idx, daily_val = [], []
    prevL = prevS = None
    columns = d.close.columns.values
    for k in range(len(d.rebal) - 1):
        s = sig.iloc[k]
        if stock_monthly is None:
            mask_k = mask.iloc[k].values & np.isfinite(s.values)
        else:
            # 严格复现 evaluate 的 dropna：按调仓日标签取市值（mcap 可为日频）。
            mc = d.mcap.loc[d.rebal[k]].values
            if pit_selection:
                # 修正：仅 ≤t 信号+市值选股，不按未来月收益可得性筛（消除建仓前视）。
                mask_k = (mask.iloc[k].values & s.notna().values & pd.notna(mc) & (mc > 0))
            else:
                mask_k = (mask.iloc[k].values & s.notna().values
                          & stock_monthly.iloc[k].notna().values & pd.notna(mc) & (mc > 0))
        idx = np.where(mask_k)[0]
        if len(idx) < NQ * 5:
            prevL = prevS = None
            continue
        sv = pd.Series(s.values[idx], index=idx)
        q = pd.qcut(sv.rank(method="first"), NQ, labels=False).values
        targetL = list(columns[idx[q == NQ - 1]])
        targetS = list(columns[idx[q == 0]])
        if banding and prevL is not None:
            names = columns[idx]
            decile = pd.Series(q, index=names)
            score = pd.Series(s.values[idx], index=names)

            def buffered(target, previous, is_long):
                # 已持仓只有越过一个完整十分位缓冲边界才退出；新仓仍须进入目标十分位。
                keep = [n for n in sorted(previous) if n in decile.index and
                        ((decile.loc[n] >= 8) if is_long else (decile.loc[n] <= 1))]
                selected = list(keep)
                for n in target:
                    if n not in selected:
                        selected.append(n)
                    if len(selected) >= len(target):
                        break
                if len(selected) > len(target):
                    selected.sort(key=lambda n: score.loc[n], reverse=is_long)
                    selected = selected[:len(target)]
                return selected

            li_l = buffered(targetL, prevL, True)
            si_l = buffered(targetS, prevS, False)
        else:
            li_l, si_l = targetL, targetS
        li = d.close.columns.get_indexer(li_l)
        si = d.close.columns.get_indexer(si_l)
        if stock_monthly is None:
            a, b = rpos[k] + 1, rpos[k + 1] + 1
            win = rv[a:b]
            with np.errstate(invalid="ignore"):
                dl = np.nanmean(win[:, li], axis=1) - np.nanmean(win[:, si], axis=1)
            mret = float(np.nanprod(1.0 + dl) - 1.0)
            if with_daily:
                daily_idx.extend(d.ret.index[a:b])
                daily_val.extend(dl)
        else:
            mr = stock_monthly.iloc[k].values
            if pit_selection:
                # 缺失退出价 → fallback（tot_ret 含退市现金流）→ 再缺失记 0（现金回收）。
                if fallback_monthly is not None:
                    fb = fallback_monthly.iloc[k].values
                    mr = np.where(np.isfinite(mr), mr, np.where(np.isfinite(fb), fb, 0.0))
                else:
                    mr = np.where(np.isfinite(mr), mr, 0.0)
            with np.errstate(invalid="ignore"):
                mret = float(np.nanmean(mr[li]) - np.nanmean(mr[si]))
        m_dates.append(d.rebal[k])
        m_val.append(mret)
        newL, newS = set(li_l), set(si_l)
        changed.append((newL, prevL if prevL is not None else set(),
                        newS, prevS if prevS is not None else set()))
        prevL, prevS = newL, newS
    monthly = pd.Series(m_val, index=pd.DatetimeIndex(m_dates), name="ls_monthly")
    if with_daily:
        daily = pd.Series(daily_val, index=pd.DatetimeIndex(daily_idx), name="ls_daily").dropna()
        return monthly, changed, daily
    return monthly, changed


def core_overlay(daily, monthly, d, args):
    """与 core_net(c=0) 相同的 target-vol + 合成对冲；同时返回股票腿杠杆。"""
    sigma = realized_vol(daily, monthly.index, args.window)
    lev = (args.target / sigma).clip(upper=args.cap).where(sigma.notna(), 1.0)
    mk, beta = hedge_series(monthly, d, args.beta_win)
    gross = (monthly - beta * mk) * lev
    return gross.dropna(), lev


def core_result(d, sig, args, mask=None, banding=False):
    monthly, changed, daily = ls_names2(d, sig, mask=mask, banding=banding, with_daily=True)
    gross, lev = core_overlay(daily, monthly, d, args)
    return (monthly, changed), gross, lev


def fim_cost(d, result, K, open_premium):
    return cost_series(d, result[1], K, open_premium, dates=result[0].index)


def fim_core_cost(d, result, lev, args, K):
    """核心 FIM 成本（审计 P1-C 修复）：成分随 lev 缩放 + 杠杆变化 overlay +
    期货对冲单腿（平价 C10）。返回 (cost, to_full)，to_full=lev·base_to+dw+0.5·dwbeta。"""
    _, beta = hedge_series(result[0], d, args.beta_win)
    lev_a = lev.reindex(result[0].index).fillna(1.0)
    lv, dwv, dwbv = core_cost_inputs(lev_a, beta.reindex(result[0].index))
    return cost_series(d, result[1], K, False, dates=result[0].index,
                       lev=lv, dw=dwv, dwbeta=dwbv)


def _mean(s, idx):
    return float(s.reindex(idx).mean())


def _positions(result):
    """逐月实际多空持仓（直接取名集，无累积漂移），供容量与精确权重成本使用。"""
    for date, (newL, prevL, newS, prevS) in zip(result[0].index, result[1]):
        yield date, set(newL), set(newS)


def assert_evaluate_names(result, sig, fwd, d):
    """逐月强断言当前持仓与 factor_eval.evaluate 完全相同（不用收益容差代替）。"""
    for date, long_now, short_now in _positions(result):
        df = pd.DataFrame({"s": sig.loc[date], "f": fwd.loc[date], "m": d.mcap.loc[date]}).dropna()
        df = df[df["m"] > 0]
        df["q"] = pd.qcut(df["s"].rank(method="first"), NQ, labels=False)
        ref_long = set(df.index[df["q"] == NQ - 1])
        ref_short = set(df.index[df["q"] == 0])
        if long_now != ref_long or short_now != ref_short:
            raise AssertionError(f"{date.date()} 持仓与 evaluate 不一致："
                                 f"L {len(long_now)}/{len(ref_long)} S {len(short_now)}/{len(ref_short)}")


def participation_curve(d, result, adv, K):
    """单位资本权重下的实际持仓参与率；cap50 使逐月中位参与率等于 1%。"""
    records = []
    for date, long_now, short_now in _positions(result):
        row = adv.loc[date]
        finite = row[np.isfinite(row) & (row > 0)]
        fallback = float(finite.median()) if len(finite) else ADV_MED_FALLBACK
        vals = []
        for names in (long_now, short_now):
            n = max(len(names), 1)
            for name in names:
                a = float(row.get(name, np.nan))
                if not np.isfinite(a) or a <= 0:
                    a = fallback
                vals.append((K / n) / a)
        vals = np.asarray(vals, dtype=float)
        p50 = float(np.median(vals)) if len(vals) else np.nan
        p90 = float(np.quantile(vals, 0.90)) if len(vals) else np.nan
        records.append((date, p50, p90, min(0.60, 0.01 / p50) if p50 > 0 else 0.60))
    return pd.DataFrame(records, columns=["date", "p50_unit", "p90_unit", "cap50"]).set_index("date")


def exact_weight_cost(d, result, capital_weight, K, open_premium, adv, small):
    """总资金 K 下按逐名目标权重差计费，捕捉换股与资本权重变化。

    多头权重为正、空头为负；Q=K·|Δw|，组合成本=Σ|Δw|·FIM(Q/ADV)。
    与旧 cost_series 相同，不额外计入月内漂移（保持项目既有口径）。
    换手按统一口径 to=Σ|Δw|/2 返回（与 cost_series/evaluate 可比）。
    """
    previous = {}
    costs, turnovers = [], []
    for date, long_now, short_now in _positions(result):
        w = float(capital_weight.reindex([date]).fillna(0.0).iloc[0])
        current = {n: w / len(long_now) for n in long_now} if long_now else {}
        if short_now:
            current.update({n: -w / len(short_now) for n in short_now})
        adv_row = adv.loc[date]
        finite = adv_row[np.isfinite(adv_row) & (adv_row > 0)]
        fallback = float(finite.median()) if len(finite) else ADV_MED_FALLBACK
        sm_row = small.loc[date]
        cost = 0.0
        turnover = 0.0
        for name in set(previous) | set(current):
            dw = current.get(name, 0.0) - previous.get(name, 0.0)
            aw = abs(dw)
            if aw <= 0:
                continue
            a = float(adv_row.get(name, np.nan))
            if not np.isfinite(a) or a <= 0:
                a = fallback
            mi = FIM_MI_BP["small"] if bool(sm_row.get(name, False)) else FIM_MI_BP["large"]
            part = min(K * aw / a, 1.0)
            cost += aw * mi * np.sqrt(part / 0.01) * 1e-4
            if open_premium:
                cost += aw * OPEN_PREMIUM_BP * 1e-4
            turnover += aw
        costs.append(cost)
        turnovers.append(turnover / 2.0)      # 统一口径 to=Σ|Δw|/2
        previous = current
    idx = result[0].index
    return pd.Series(costs, index=idx), pd.Series(turnovers, index=idx)


def _selftest_execution() -> None:
    """不依赖 CRSP 的持仓、缓冲带与资本权重变化数值闸门。"""
    dates = pd.DatetimeIndex(["2020-01-31", "2020-02-28", "2020-03-31"])
    cols = pd.Index([101, 102], name="permno")
    monthly = pd.Series([0.0, 0.0, 0.0], index=dates)
    changed = [({101}, set(), {102}, set()),
               ({101}, {101}, {102}, {102}),
               ({102}, {101}, {101}, {102})]  # 第三月多空互换（名集格式）
    result = (monthly, changed)
    adv = pd.DataFrame(1e6, index=dates, columns=cols)
    small = pd.DataFrame(False, index=dates, columns=cols)
    weights = pd.Series([0.2, 0.4, 0.4], index=dates)
    cost, turnover = exact_weight_cost(None, result, weights, 1e6, False, adv, small)
    one_leg = 0.2 * FIM_MI_BP["large"] * np.sqrt(0.2 / 0.01) * 1e-4
    flip_leg = 0.8 * FIM_MI_BP["large"] * np.sqrt(0.8 / 0.01) * 1e-4  # +0.4→−0.4，交易0.8
    np.testing.assert_allclose(cost.values, [2 * one_leg, 2 * one_leg, 2 * flip_leg], rtol=1e-12)
    np.testing.assert_allclose(turnover.values, [0.2, 0.2, 0.8], rtol=1e-12)  # to=Σ|Δw|/2
    part = participation_curve(None, result, adv, 1e6)
    np.testing.assert_allclose(part[["p50_unit", "p90_unit"]].values, 1.0, rtol=1e-12)
    np.testing.assert_allclose(part["cap50"].values, 0.01, rtol=1e-12)

    rebal = pd.bdate_range("2020-01-31", periods=4)
    tickers = pd.Index(np.arange(1000, 1100), name="permno")
    close = pd.DataFrame(10.0, index=rebal, columns=tickers)
    ret = pd.DataFrame(0.0, index=rebal, columns=tickers)
    univ = pd.DataFrame(True, index=rebal, columns=tickers)
    toy = SimpleNamespace(close=close, ret=ret, rebal=rebal, univ=univ, mcap=close.copy())
    base = np.arange(100, dtype=float)
    sig = pd.DataFrame([np.roll(base, 5 * k) for k in range(4)], index=rebal, columns=tickers)
    stock_monthly = pd.DataFrame(0.0, index=rebal, columns=tickers)
    plain = ls_names2(toy, sig, stock_monthly=stock_monthly)
    buffered = ls_names2(toy, sig, banding=True, stock_monthly=stock_monthly)
    assert all(len(nL) == 10 and len(nS) == 10 for nL, pL, nS, pS in buffered[1])

    def _to_mean(res):
        vals = []
        for newL, prevL, newS, prevS in res[1][1:]:
            t = 0.0
            for new, prev in ((newL, prevL), (newS, prevS)):
                n_new, n_prev = len(new), len(prev)
                w_new = 1.0 / n_new if n_new else 0.0
                w_old = 1.0 / n_prev if n_prev else 0.0
                t += 0.5 * (len(new - prev) * w_new + len(prev - new) * w_old
                            + len(new & prev) * abs(w_new - w_old))
            vals.append(t)
        return float(np.mean(vals))

    assert _to_mean(buffered) < _to_mean(plain)
    # 信号已含自身 universe 时，不得再叠加一个可能不同的 d.univ；严格对齐 evaluate。
    toy.univ.iloc[:, :10] = False
    aligned = ls_names2(toy, sig, stock_monthly=stock_monthly)
    df = pd.DataFrame({"s": sig.iloc[0], "f": stock_monthly.iloc[0], "m": toy.mcap.iloc[0]}).dropna()
    df = df[df["m"] > 0]
    df["q"] = pd.qcut(df["s"].rank(method="first"), NQ, labels=False)
    assert aligned[1][0][0] == set(df.index[df["q"] == 9])
    assert aligned[1][0][2] == set(df.index[df["q"] == 0])
    # mcap 为日频时不能用第 k 行；前置无效日若误取会使全部候选被错误剔除。
    extra = pd.bdate_range(rebal[0] - pd.Timedelta(days=5), periods=3)
    mcap_daily = pd.concat([pd.DataFrame(0.0, index=extra, columns=tickers), toy.mcap])
    toy.mcap = mcap_daily
    aligned_daily = ls_names2(toy, sig, stock_monthly=stock_monthly)
    assert aligned_daily[1][0][0] == aligned[1][0][0]
    assert aligned_daily[1][0][2] == aligned[1][0][2]
    print("    execution 数值自测：PASS（权重计费/参与率/缓冲带/evaluate股票池/日频市值）", flush=True)


def main():
    _selftest_execution()
    print("[1/6] 数据 + B2 核心 + 两腿（只构造一次）...", flush=True)
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act],
                   d.ff, d.rebal, d.univ[act])
    args = SimpleNamespace(window=126, cap=1.5, target=0.12, beta_win=36)
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    del px
    gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    fo = pd.read_csv(R / "flagship_opt_series_u3000.csv", index_col=0, parse_dates=True)
    wm_iv = fo["wm_iv"]
    del fo
    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
    compA4 = dyn_composite(zm, zi, wm_iv)  # 保留 A4 构造的复现路径；B2 另加 high52w。
    del compA4
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    del g3
    gc.collect()
    _, ls_m, _ = build_ls(d, zm)
    _, ls_i, _ = build_ls(d, zi)
    _, ls_h, _ = build_ls(d, zh52)
    w3 = iv3_weights({"m": ls_m, "i": ls_i, "h": ls_h}, 36, 0.6)
    compB2 = zm.mul(w3["m"], axis=0) + zi.fillna(0.0).mul(w3["i"], axis=0) \
        + zh52.fillna(0.0).mul(w3["h"], axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        on = op / d.close.shift(1) - 1.0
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
    band = rank_band(d, d.rebal, 1000, 3000, top=3000)
    rpos = [d.close.index.get_loc(t) for t in d.rebal]
    opv = op.values
    fo_arr = np.full((len(d.rebal), opv.shape[1]), np.nan, dtype=np.float32)
    for k in range(len(d.rebal) - 1):
        a, b = rpos[k] + 1, rpos[k + 1] + 1
        if b >= opv.shape[0]:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            fo_arr[k] = opv[b] / opv[a] - 1.0
    fwd_open = pd.DataFrame(fo_arr, index=d.rebal, columns=d.close.columns)
    g4 = all_chars_alpha4(d)
    w40 = g4["wq_alpha40"].where(d.univ)
    del g4, on, on_m, on_mom, onv, opv, fo_arr, wm_iv, ls_m, ls_i, ls_h, w3
    gc.collect()

    print("[2/6] V0 + 数值复现闸门 ...", flush=True)
    resB, coreB2_g, levB = core_result(d, compB2, args)
    _, ref_monthly, _ = build_ls(d, compB2)
    pd.testing.assert_series_equal(resB[0], ref_monthly, check_names=False, check_dtype=False,
                                   rtol=1e-12, atol=1e-12)
    ref_core = core_net(d, compB2, args, 0.0).dropna()
    pd.testing.assert_series_equal(coreB2_g, ref_core.reindex(coreB2_g.index),
                                   check_names=False, check_dtype=False, rtol=1e-10, atol=1e-12)
    resS = ls_names2(d, oriented_on.where(band), stock_monthly=fwd_open)
    sleeve_eval = evaluate(oriented_on.where(band), d, fwd_open, "小盘隔夜腿")
    sleeve_g = sleeve_eval["ls_series"]
    assert_evaluate_names(resS, oriented_on.where(band), fwd_open, d)
    pd.testing.assert_series_equal(resS[0], sleeve_g.reindex(resS[0].index),
                                   check_names=False, check_dtype=False, rtol=1e-5, atol=1e-7)
    fwd40 = forward_returns(d)
    resW = ls_names2(d, w40, stock_monthly=fwd40)
    r40 = evaluate(w40, d, fwd40, "wq40_raw")
    ls40 = r40["ls_series"]
    assert_evaluate_names(resW, w40, fwd40, d)
    pd.testing.assert_series_equal(resW[0], ls40.reindex(resW[0].index),
                                   check_names=False, check_dtype=False, rtol=1e-5, atol=1e-7)
    print("    全样本逐月持仓强一致 + 收益/覆盖层复现：PASS（float32 容差）", flush=True)

    ccB, toB = fim_core_cost(d, resB, levB, args, K_MAIN)
    cs, tos = fim_cost(d, resS, K_MAIN, True)
    cw, tow = fim_cost(d, resW, K_MAIN, False)
    ncB = coreB2_g - ccB.reindex(coreB2_g.index).fillna(0.0)
    ns = sleeve_g - cs.reindex(sleeve_g.index).fillna(0.0)
    nw = ls40 - cw.reindex(ls40.index).fillna(0.0)
    idx2010 = ls40.loc["2010-01-01":].index
    rows = []

    def mix(ws, core=ncB, sl=ns, wq=nw):
        return (1 - ws - 0.2) * core.reindex(idx2010) + ws * sl.reindex(idx2010) \
            + 0.20 * wq.reindex(idx2010)

    def add(name, net, cost_bp, turnover, convention="单腿$1M近似",
            part_med=np.nan, part_p90=np.nan, cap_share=np.nan):
        rows.append(dict(变体=name, FIM净夏普=perf(net)["sharpe"], FIM净MDD=perf(net)["mdd"],
                         净夏普2016起=perf(net.loc["2016-01-01":])["sharpe"],
                         净夏普2021起=perf(net.loc["2021-01-01":])["sharpe"],
                         净夏普2016_2020=perf(net.loc["2016-01-01":"2020-12-31"])["sharpe"],
                         FIM有效单边成本bp=cost_bp, 平均换手=turnover,
                         参与率中位=part_med, 参与率P90=part_p90,
                         容量帽触发月占比=cap_share, 成本口径=convention))

    def leg_cost_turnover(cb, sb, wb, tb, tsb, twb, weights=(0.56, 0.24, 0.20)):
        ws = weights
        cost = sum(w * _mean(s, idx2010) for w, s in zip(ws, (cb, sb, wb))) * 1e4
        turnover = sum(w * _mean(s, idx2010) for w, s in zip(ws, (tb, tsb, twb)))
        return float(cost), float(turnover)

    v0cost, v0to = leg_cost_turnover(ccB, cs, cw, toB, tos, tow)
    add("V0 基线(B2 56/24/20)", mix(0.24), v0cost, v0to)
    print(f"    V0: {rows[-1]['FIM净夏普']:.4f}", flush=True)

    print("[3/6] V1 真缓冲带 + V2 季末调仓（毛收益与成本同步重算）...", flush=True)
    resB_band, coreB_band_g, levB_band = core_result(d, compB2, args, banding=True)
    resW_band = ls_names2(d, w40, banding=True, stock_monthly=fwd40)
    ccB_band, toB_band = fim_core_cost(d, resB_band, levB_band, args, K_MAIN)
    cw_band, tow_band = fim_cost(d, resW_band, K_MAIN, False)
    assert _mean(toB_band, idx2010) < _mean(toB, idx2010), "核心 banding 未降低换手"
    assert _mean(tow_band, idx2010) < _mean(tow, idx2010), "wq40 banding 未降低换手"
    ncB_band = coreB_band_g - ccB_band.reindex(coreB_band_g.index).fillna(0.0)
    nw_band = resW_band[0] - cw_band.reindex(resW_band[0].index).fillna(0.0)
    v1net = 0.56 * ncB_band.reindex(idx2010) + 0.24 * ns.reindex(idx2010) \
        + 0.20 * nw_band.reindex(idx2010)
    v1cost, v1to = leg_cost_turnover(ccB_band, cs, cw_band, toB_band, tos, tow_band)
    add("V1 banding(核心+wq40)", v1net, v1cost, v1to)
    print(f"    V1: {rows[-1]['FIM净夏普']:.4f}；核心/wq换手均下降：PASS", flush=True)

    from characteristics_alpha2 import hold_quarterly
    w40q = hold_quarterly(w40, d)
    resW_q = ls_names2(d, w40q, stock_monthly=fwd40)
    cw_q, tow_q = fim_cost(d, resW_q, K_MAIN, False)
    assert _mean(tow_q, idx2010) < _mean(tow, idx2010), "季末调仓未降低 wq40 换手"
    nw_q = resW_q[0] - cw_q.reindex(resW_q[0].index).fillna(0.0)
    v2net = 0.56 * ncB.reindex(idx2010) + 0.24 * ns.reindex(idx2010) \
        + 0.20 * nw_q.reindex(idx2010)
    v2cost, v2to = leg_cost_turnover(ccB, cs, cw_q, toB, tos, tow_q)
    add("V2 wq40季末调仓", v2net, v2cost, v2to)
    print(f"    V2: {rows[-1]['FIM净夏普']:.4f}；wq换手下降：PASS", flush=True)

    print("[4/6] V3 流动性筛选（新 universe 全量重算）...", flush=True)
    adv = adv_median(d)
    price_ok = raw_price_panel(d).abs() >= 5.0   # 原始价门槛（审计 P1-M：adjclose 含未来因子）
    stale = (d.ret.abs() < 1e-12).rolling(21, min_periods=10).mean() > 0.20
    liq_m = ((adv >= 1e6) & price_ok.reindex(d.rebal) & (~stale.reindex(d.rebal))).fillna(False)
    liquid_univ = d.univ & liq_m
    resB_liq, coreB_liq_g, levB_liq = core_result(d, compB2, args, mask=liquid_univ)
    resS_liq = ls_names2(d, oriented_on.where(band & liq_m), mask=liquid_univ,
                         stock_monthly=fwd_open)
    resW_liq = ls_names2(d, w40, mask=liquid_univ, stock_monthly=fwd40)
    ccB_liq, toB_liq = fim_core_cost(d, resB_liq, levB_liq, args, K_MAIN)
    cs_liq, tos_liq = fim_cost(d, resS_liq, K_MAIN, True)
    cw_liq, tow_liq = fim_cost(d, resW_liq, K_MAIN, False)
    ncB_liq = coreB_liq_g - ccB_liq.reindex(coreB_liq_g.index).fillna(0.0)
    ns_liq = resS_liq[0] - cs_liq.reindex(resS_liq[0].index).fillna(0.0)
    nw_liq = resW_liq[0] - cw_liq.reindex(resW_liq[0].index).fillna(0.0)
    v3net = 0.56 * ncB_liq.reindex(idx2010) + 0.24 * ns_liq.reindex(idx2010) \
        + 0.20 * nw_liq.reindex(idx2010)
    v3cost, v3to = leg_cost_turnover(ccB_liq, cs_liq, cw_liq, toB_liq, tos_liq, tow_liq)
    add("V3 流动性筛选(ADV≥$1M+价≥5+stale≤20%)", v3net, v3cost, v3to)
    print(f"    V3: {rows[-1]['FIM净夏普']:.4f}", flush=True)

    print("[5/6] V0T/V4 总资金精确权重成本 + 实际持仓参与率 ...", flush=True)
    small = rank_band(d, d.rebal, 1000, 3000, top=3000)
    partS = participation_curve(d, resS, adv, K_MAIN)
    partW = participation_curve(d, resW, adv, K_MAIN)

    def exact_variant(name, ws_eff, wq_eff, cap_target=np.nan):
        ws_eff = ws_eff.reindex(resS[0].index).fillna(0.0)
        wq_eff = wq_eff.reindex(resW[0].index).fillna(0.0)
        core_eff = 1.0 - ws_eff.reindex(resB[0].index).fillna(0.0) \
            - wq_eff.reindex(resB[0].index).fillna(0.0)
        gross = core_eff * coreB2_g.reindex(resB[0].index) \
            + ws_eff.reindex(resB[0].index) * sleeve_g.reindex(resB[0].index) \
            + wq_eff.reindex(resB[0].index) * ls40.reindex(resB[0].index)
        cb, tb = exact_weight_cost(d, resB, core_eff * levB.reindex(resB[0].index).fillna(1.0),
                                   K_MAIN, False, adv, small)
        sb, ts = exact_weight_cost(d, resS, ws_eff, K_MAIN, True, adv, small)
        wb, tw = exact_weight_cost(d, resW, wq_eff, K_MAIN, False, adv, small)
        # 期货对冲单腿交易 |Δ(core_eff·lev·beta)|，平价单边 C10（P1-C 补齐对冲腿）
        _, betaB = hedge_series(resB[0], d, args.beta_win)
        hedge_n = core_eff * levB.reindex(resB[0].index).fillna(1.0) \
            * betaB.reindex(resB[0].index)
        cost_h = C10 * hedge_n.diff().abs().fillna(0.0)
        cost = cb + sb.reindex(cb.index).fillna(0.0) + wb.reindex(cb.index).fillna(0.0) \
            + cost_h.reindex(cb.index).fillna(0.0)
        # R2-N3-B2 修复：换手列与成本同覆盖——期货对冲单腿 |Δhedge_n|/2 计入 to
        # （旧版成本含对冲腿、换手列漏 → 隐含成本bp被高估、跨变体换手不可比）。
        to_h = 0.5 * hedge_n.diff().abs().fillna(0.0)
        turnover = tb + ts.reindex(tb.index).fillna(0.0) + tw.reindex(tb.index).fillna(0.0) \
            + to_h.reindex(tb.index).fillna(0.0)
        net = gross - cost
        p50 = (ws_eff * partS["p50_unit"]).reindex(idx2010).median()
        p90 = (ws_eff * partS["p90_unit"]).reindex(idx2010).median()
        cap_share = (float(((ws_eff.reindex(idx2010) < cap_target) |
                            (wq_eff.reindex(idx2010) < 0.20)).mean())
                     if np.isfinite(cap_target) else np.nan)
        add(name, net.reindex(idx2010), _mean(cost, idx2010) * 1e4, _mean(turnover, idx2010),
            "总资金$1M逐名权重", p50, p90, cap_share)
        return net

    exact_variant("V0T 总资金精确权重基线(56/24/20)",
                  pd.Series(0.24, index=resS[0].index), pd.Series(0.20, index=resW[0].index))
    for ws in [0.10, 0.20, 0.24, 0.30]:
        ws_eff = np.minimum(ws, partS["cap50"])
        wq_eff = np.minimum(0.20, partW["cap50"])
        exact_variant(f"V4 参与率上限容量权重 ws={ws:.2f}", ws_eff, wq_eff, cap_target=ws)
        print(f"    ws={ws:.2f}: {rows[-1]['FIM净夏普']:.4f}；P50={rows[-1]['参与率中位']:.4%}；"
              f"P90={rows[-1]['参与率P90']:.4%}", flush=True)

    print("[6/6] CSV + 图 ...", flush=True)
    stats = pd.DataFrame(rows).set_index("变体")
    print("\n===== 方案二变体汇总（审计修正版）=====", flush=True)
    print(stats.round(4).to_string(), flush=True)
    partS.join(partW, lsuffix="_小盘", rsuffix="_wq40").to_csv(R / "execution_participation_u3000.csv")
    stats.to_csv(R / "execution_capacity_stats_u3000.csv")
    meta = pd.Series({"V0净夏普": stats.loc["V0 基线(B2 56/24/20)", "FIM净夏普"],
                      "V1净夏普": stats.loc["V1 banding(核心+wq40)", "FIM净夏普"],
                      "V2净夏普": stats.loc["V2 wq40季末调仓", "FIM净夏普"],
                      "V3净夏普": stats.loc["V3 流动性筛选(ADV≥$1M+价≥5+stale≤20%)", "FIM净夏普"],
                      "V0T净夏普": stats.loc["V0T 总资金精确权重基线(56/24/20)", "FIM净夏普"],
                      "单腿口径最优": stats[stats["成本口径"] == "单腿$1M近似"]["FIM净夏普"].idxmax(),
                      "总资金口径最优": stats[stats["成本口径"] == "总资金$1M逐名权重"]["FIM净夏普"].idxmax(),
                      "容量帽最大触发比例": stats["容量帽触发月占比"].max(), "K": K_MAIN,
                      "平价对冲成本bp": C10 * 1e4,   # R2-N7-B1：期货对冲腿平价成本档显式记录
                      "首版变体结果作废": True, "数值复现闸门": "PASS"}, name="value")
    meta.to_csv(R / "execution_capacity_meta_u3000.csv")

    names = ["V0 基线(B2 56/24/20)", "V1 banding(核心+wq40)", "V2 wq40季末调仓",
             "V3 流动性筛选(ADV≥$1M+价≥5+stale≤20%)"]
    labels = ["V0", "V1", "V2", "V3"]
    colors = ["tab:red", "tab:green", "tab:blue", "tab:orange"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    ax[0].bar(labels, [stats.loc[n, "FIM净夏普"] for n in names], color=colors)
    ax[0].set_ylabel("FIM 净夏普")
    ax[0].set_title("执行变体（毛收益与成本同步重算）")
    ax[1].bar(labels, [stats.loc[n, "FIM有效单边成本bp"] for n in names], color=colors)
    ax[1].set_ylabel("FIM 成本（bp/月，组合加权）")
    ax[1].set_title("成本对比")
    fig.tight_layout()
    fig.savefig(R / "execution_capacity_u3000.png", dpi=120)
    plt.close(fig)
    print(f"已存 {R}: execution_capacity_stats/meta/participation_u3000.csv + png", flush=True)
    del d, compB2, zm, zi, zh52, resB, resS, resW
    gc.collect()


if __name__ == "__main__":
    main()
