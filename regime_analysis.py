"""方案三 · regime 条件化与崩溃管理升级（FIM 口径，负责人 2026-11-18 指令）。

针对 O2（B2 核心）2016–2020 弱段：先归因（regime 统计），再写**事前** regime 规则
（只用 ≤t 的市场趋势/波动率）决定 A4 vs B2 核心、wq40 权重、小盘权重；
再做条件 beta 崩溃管理（Daniel-Moskowitz 2016：下行 regime beta 绝对值增大）。

指标（只用 ≤t）：日频市场累计指数/其200日均线−1；vol126＝日频 mktrf 126日滚动std×√252。
R1：trend200<0 且 vol126>截至 t 的扩张窗口中位 → 用 A4 逆波动核心（更稳）；否则用 B2 三信号核心。
R2：vol126>截至 t 的扩张窗口0.7分位 → wq40 权重减半（高换手成本在恐慌 regime 更差）；小盘权重不变。
条件 beta：beta_cond = beta·(1+0.5·1[trend200<0])（cap±2），下行 regime 加强对冲。

判据：中段（2016–2020）Δ 转正或显著收窄、MDD 下降、无新前视（调仓月 t 指标仅用日频 ≤t，收益为 t→t+1）。
结果 -> results/regime_analysis_*。用法：PYTHONIOENCODING=utf-8 py regime_analysis.py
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
from factors import FactorData, prepare, raw_momentum, _monthly_factors
from factor_eval import forward_returns, evaluate, COST
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
from characteristics_alpha4 import all_chars_alpha4
from characteristics_alpha import _monthly_from_daily
from momentum_targetvol import build_ls, realized_vol, perf
from portfolio_multifactor import zscore_frame, hedge_series
from portfolio_multifactor_strategy import build_intra_mom
from overnight_smallcap_leg import rank_band
from sota_additions import iv3_weights
from execution_capacity import ls_names2
from rerun_sota_costv2 import cost_series, adv_median, core_cost_inputs

R = Path(__file__).resolve().parent / "results"
K_MAIN = 1e6


def market_regimes(mk_daily: pd.Series, rebal: pd.DatetimeIndex) -> pd.DataFrame:
    """由日频市场收益生成调仓日 regime；所有阈值在 t 仅使用 ≤t 数据。"""
    mk_daily = mk_daily.astype(float)
    level = (1.0 + mk_daily).cumprod()
    trend_d = level / level.rolling(200, min_periods=200).mean() - 1.0
    vol_d = mk_daily.rolling(126, min_periods=60).std() * np.sqrt(252)
    trend = trend_d.reindex(rebal)
    vol = vol_d.reindex(rebal)
    vol_med = vol.expanding(min_periods=60).median()
    vol_q70 = vol.expanding(min_periods=60).quantile(0.70)
    out = pd.DataFrame({"trend200": trend, "vol126": vol,
                        "vol_med": vol_med, "vol_q70": vol_q70}, index=rebal)
    out["cond_trend"] = (out["trend200"] < 0).where(out["trend200"].notna(), False)
    out["risk_off"] = ((out["trend200"] < 0) & (out["vol126"] > out["vol_med"])).fillna(False)
    out["high_vol"] = (out["vol126"] > out["vol_q70"]).fillna(False)
    return out


def _selftest_market_regimes() -> None:
    """无前视 + 非空闸门（审计 P1-J 重建）。

    旧版只传单个 rebal 日 + 700 日（≈33月 < expanding min_periods=60）→ 阈值恒 NaN、
    risk_off/high_vol 恒 False，assert_frame_equal 比较 NaN==NaN 空真通过；植入
    全样本阈值/月频窗口两类真 bug 均不被捕获（变异测试证实）。重建：
    (1) ≥60 调仓月使 expanding 阈值真实生效；
    (2) 未来任意扰动不得改变 ≤cutoff 的指标/阈值/状态（逐位）；
    (3) 直接值断言 vol_med[t]==median(vol≤t)、vol_q70 同理（杀全样本阈值突变体）；
    (4) 日频窗口直接值断言 vol126/trend200（杀月频窗口突变体）。
    """
    idx = pd.bdate_range("2000-01-03", periods=2600)      # ≈10年，≥120 调仓月
    rng = np.random.default_rng(20261118)
    base = pd.Series(rng.normal(0.0002, 0.01, len(idx)), index=idx)
    s = idx.to_series()
    rebal = pd.DatetimeIndex(s.groupby([s.index.year, s.index.month]).max().values)
    cutoff = rebal[80]
    changed = base.copy()
    changed.loc[changed.index > cutoff] += 0.20
    a = market_regimes(base, rebal)
    b = market_regimes(changed, rebal)
    pre = rebal <= cutoff
    pd.testing.assert_frame_equal(a.loc[pre], b.loc[pre], check_exact=False,
                                  rtol=1e-12, atol=1e-12)
    # 非空：阈值自第65月起有限（vol 前≈2月 NaN，expanding 需60个非NaN观测），
    # 状态真实变化（旧版恒 NaN/False）
    assert a["vol_med"].iloc[65:].notna().all(), "expanding 阈值未生效（测试空真）"
    assert a["risk_off"].iloc[65:].any() and not a["risk_off"].iloc[65:].all()
    assert a["high_vol"].iloc[65:].any() and not a["high_vol"].iloc[65:].all()
    # 直接值断言：阈值仅用 ≤t（全样本中位/分位突变体必失败）
    vol = a["vol126"]
    for t in rebal[65:81]:
        np.testing.assert_allclose(a.loc[t, "vol_med"], float(vol.loc[:t].median()), rtol=1e-12)
        np.testing.assert_allclose(a.loc[t, "vol_q70"], float(vol.loc[:t].quantile(0.70)), rtol=1e-12)
    # 日频窗口直接值（月频窗口突变体必失败）
    t = rebal[70]
    hist = base.loc[:t].tail(126)
    np.testing.assert_allclose(a.loc[t, "vol126"], float(hist.std() * np.sqrt(252)), rtol=1e-10)
    level = (1.0 + base).cumprod()
    np.testing.assert_allclose(a.loc[t, "trend200"],
                               float(level.loc[t] / level.loc[:t].tail(200).mean() - 1.0), rtol=1e-10)
    print("    regime 无前视自测：PASS（≥60调仓月非空 + 未来扰动逐位不变 + 直接值断言）", flush=True)


def core_gross(d, comp, args, cond_beta: bool, cond_trend: pd.Series | None = None):
    """core_net 的毛收益（c=0）；cond_beta=True 用下行加强 beta。"""
    daily, monthly, base_to = build_ls(d, comp)
    sigma = realized_vol(daily, monthly.index, args.window)
    w = (args.target / sigma).clip(upper=args.cap)
    w = w.where(sigma.notna(), 1.0)
    mk, beta = hedge_series(monthly, d, args.beta_win)
    if cond_beta:
        if cond_trend is None:
            raise ValueError("cond_beta=True 必须显式传入 cond_trend")
        cond = cond_trend.reindex(monthly.index).fillna(0.0).astype(float)
        beta = (beta * (1.0 + 0.5 * cond)).clip(-2.0, 2.0)
    r = (monthly - beta * mk) * w
    return r.dropna()


def main():
    _selftest_market_regimes()
    print("[1/5] 数据 + A4/B2 核心 + 腿 ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    act = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[act], d.ret[act], d.mcap[act], d.dollarvol[act],
                   d.ff, d.rebal, d.univ[act])
    args = SimpleNamespace(window=126, cap=1.5, target=0.12, beta_win=36)
    px = load_crsp(columns=["permno", "date", "adjopen", "adjhigh"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    ah = px.pivot(index="date", columns="permno", values="adjhigh").sort_index()
    del px; gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    ah = ah.reindex(index=d.close.index, columns=d.close.columns)
    fo = pd.read_csv(R / "flagship_opt_series_u3000.csv", index_col=0, parse_dates=True)
    wm_iv = fo["wm_iv"]
    del fo; gc.collect()
    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
    compA4 = dyn = __import__("flagship_optimize").dyn_composite(zm, zi, wm_iv)
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    del g3; gc.collect()
    _, ls_m, _ = build_ls(d, zm)
    _, ls_i, _ = build_ls(d, zi)
    _, ls_h, _ = build_ls(d, zh52)
    w3 = iv3_weights({"m": ls_m, "i": ls_i, "h": ls_h}, 36, 0.6)
    compB2 = zm.mul(w3["m"], axis=0) + zi.fillna(0.0).mul(w3["i"], axis=0) \
        + zh52.fillna(0.0).mul(w3["h"], axis=0)
    coreA4_g = core_gross(d, compA4, args, False)
    coreB2_g = core_gross(d, compB2, args, False)
    mk_daily = d.ff["mktrf"].reindex(d.close.index)
    reg = market_regimes(mk_daily, d.rebal)
    trend200 = reg["trend200"]
    vol126 = reg["vol126"]
    vol_med = reg["vol_med"]
    risk_off = reg["risk_off"].astype(bool)
    high_vol = reg["high_vol"].astype(bool)
    cond_trend = reg["cond_trend"].astype(float)
    coreB2_cb = core_gross(d, compB2, args, True, cond_trend)
    # 隔夜小盘腿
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
    sleeve_g = evaluate(oriented_on.where(band), d, fwd_open, "小盘隔夜腿")["ls_series"]
    # wq40 学习定向腿（+1）
    g4 = all_chars_alpha4(d)
    w40 = g4["wq_alpha40"].where(d.univ)
    fwd40 = forward_returns(d)
    r40 = evaluate(w40, d, fwd40, "wq40_raw")
    ls40 = r40["ls_series"]
    net40 = (ls40 - 2 * COST * r40["turnover"]).loc["2010-01-01":]
    idx2010 = net40.index
    chA4 = ls_names2(d, compA4)
    chB2 = ls_names2(d, compB2)
    chS = ls_names2(d, oriented_on.where(band), stock_monthly=fwd_open)
    chW = ls_names2(d, w40, stock_monthly=fwd40)
    # 核心 overlay 组件（与 core_gross 同口径）：FIM 成本随 lev 缩放 + overlay/对冲
    dailyA, mA, _ = build_ls(d, compA4)
    sigA = realized_vol(dailyA, mA.index, args.window)
    wA = (args.target / sigA).clip(upper=args.cap).where(sigA.notna(), 1.0)
    _, betaA = hedge_series(mA, d, args.beta_win)
    dailyB, mB, _ = build_ls(d, compB2)
    sigB = realized_vol(dailyB, mB.index, args.window)
    wB = (args.target / sigB).clip(upper=args.cap).where(sigB.notna(), 1.0)
    _, betaB = hedge_series(mB, d, args.beta_win)
    condB = cond_trend.reindex(mB.index).fillna(0.0).astype(float)
    betaB_cb = (betaB * (1.0 + 0.5 * condB)).clip(-2.0, 2.0)
    levA, dwA, dwbA = core_cost_inputs(wA, betaA)
    levB, dwB, dwbB = core_cost_inputs(wB, betaB)
    _, _, dwbB_cb = core_cost_inputs(wB, betaB_cb)
    del compA4, compB2, zm, zi, zh52, ls_m, ls_i, ls_h, w3, g4, w40, on, on_m, on_mom, oriented_on
    del dailyA, dailyB, sigA, sigB
    gc.collect()

    print("[2/5] FIM 成本 + regime 指标 ...", flush=True)
    ccA, toA = cost_series(d, chA4[1], K_MAIN, False, dates=chA4[0].index,
                           lev=levA, dw=dwA, dwbeta=dwbA)
    ccB, toB = cost_series(d, chB2[1], K_MAIN, False, dates=chB2[0].index,
                           lev=levB, dw=dwB, dwbeta=dwbB)
    ccB_cb, _ = cost_series(d, chB2[1], K_MAIN, False, dates=chB2[0].index,
                            lev=levB, dw=dwB, dwbeta=dwbB_cb)
    cs, tos = cost_series(d, chS[1], K_MAIN, True, dates=chS[0].index)
    cw, tow = cost_series(d, chW[1], K_MAIN, False, dates=chW[0].index)
    ncA = coreA4_g - ccA.reindex(coreA4_g.index).fillna(0.0)
    ncB = coreB2_g - ccB.reindex(coreB2_g.index).fillna(0.0)
    ncB_cb = coreB2_cb - ccB_cb.reindex(coreB2_cb.index).fillna(0.0)
    ns = sleeve_g - cs.reindex(sleeve_g.index).fillna(0.0)
    nw = ls40 - cw.reindex(ls40.index).fillna(0.0)
    print(f"    高风险月（trend<0且vol>过去中位）: {int(risk_off.sum())}/{len(risk_off)}", flush=True)

    print("[3/5] regime 归因统计（A4/B2/wq40/小盘）...", flush=True)
    stats_reg = []
    for nm, cond in [("高风险(trend<0且vol高)", risk_off), ("其他", ~risk_off)]:
        for leg, s in [("A4核心", ncA), ("B2核心", ncB), ("wq40腿", nw), ("小盘腿", ns)]:
            active = cond.reindex(s.index).fillna(False).astype(bool)
            seg = s.loc[active]
            stats_reg.append(dict(regime=nm, 腿=leg, 净夏普=perf(seg)["sharpe"],
                                  净MDD=perf(seg)["mdd"], n月=len(seg)))
    regdf = pd.DataFrame(stats_reg)
    print(regdf.round(4).to_string(index=False), flush=True)

    print("[4/5] R1/R2 切换组合 vs 固定 O2 ...", flush=True)
    # R1：高风险→A4；其他→B2。月 t 状态仅用日频 ≤t，对应 t→t+1 收益。
    core_sw = ncB.copy()
    risk_core = risk_off.reindex(core_sw.index).fillna(False).astype(bool)
    core_sw.loc[risk_core] = ncA.reindex(core_sw.index).loc[risk_core]
    # R2：vol126 高于截至 t 的过去 0.7 分位 → wq40 权重减半。
    wq_w = pd.Series(0.20, index=idx2010)
    high_vol_2010 = high_vol.reindex(idx2010).fillna(False).astype(bool)
    wq_w.loc[high_vol_2010] = 0.10
    mix_reg = 0.7 * (1 - wq_w) * core_sw.reindex(idx2010) \
        + 0.3 * (1 - wq_w) * ns.reindex(idx2010) + wq_w * nw.reindex(idx2010)
    mix_fix = 0.56 * ncB.reindex(idx2010) + 0.24 * ns.reindex(idx2010) \
        + 0.20 * nw.reindex(idx2010)
    mix_fix_cb = 0.56 * ncB_cb.reindex(idx2010) + 0.24 * ns.reindex(idx2010) \
        + 0.20 * nw.reindex(idx2010)
    rows = []
    for nm, s in [("固定O2(B2)", mix_fix), ("R1核心切换+R2 wq40减半", mix_reg),
                  ("条件beta加强(单独)", mix_fix_cb)]:
        rows.append(dict(方案=nm, FIM净夏普=perf(s)["sharpe"], FIM净MDD=perf(s)["mdd"],
                         净夏普2010_2015=perf(s.loc["2010-01-01":"2015-12-31"])["sharpe"],
                         净夏普2016_2020=perf(s.loc["2016-01-01":"2020-12-31"])["sharpe"],
                         净夏普2021起=perf(s.loc["2021-01-01":])["sharpe"],
                         净夏普2016起=perf(s.loc["2016-01-01":])["sharpe"]))
    out = pd.DataFrame(rows).set_index("方案")
    print(out.round(4).to_string(), flush=True)
    # 条件 beta 与固定 beta 核心对比（不加腿，看崩溃管理）
    core_rows = []
    for nm, s in [("B2固定beta核心", ncB), ("B2条件beta核心", ncB_cb)]:
        core_rows.append(dict(方案=nm, FIM净夏普=perf(s)["sharpe"], FIM净MDD=perf(s)["mdd"],
                              净夏普2016_2020=perf(s.loc["2016-01-01":"2020-12-31"])["sharpe"],
                              净夏普2021起=perf(s.loc["2021-01-01":])["sharpe"]))
    core_out = pd.DataFrame(core_rows).set_index("方案")
    print(core_out.round(4).to_string(), flush=True)

    print("[5/5] CSV + 图 ...", flush=True)
    out.to_csv(R / "regime_switch_stats_u3000.csv")
    regdf.to_csv(R / "regime_attrib_stats_u3000.csv", index=False)
    core_out.to_csv(R / "regime_condbeta_stats_u3000.csv")
    reg.round(8).to_csv(R / "regime_indicators_u3000.csv")
    meta = pd.Series({"高风险月数": int(risk_off.sum()), "高波动月数": int(high_vol.sum()),
                      "vol过去中位_期末": float(vol_med.iloc[-1]),
                      "R1高风险用A4": True, "R2 vol>过去0.7分位 wq40减半": True,
                      "FIM成本K": K_MAIN, "平价对冲成本bp": COST * 1e4,   # R2-N7-B1（COST=10bp，本模块未导入C10）
                      "固定O2净夏普": out.loc["固定O2(B2)", "FIM净夏普"],
                      "切换净夏普": out.loc["R1核心切换+R2 wq40减半", "FIM净夏普"],
                      "条件beta净夏普": core_out.loc["B2条件beta核心", "FIM净夏普"]},
                     name="value")
    meta.to_csv(R / "regime_analysis_meta_u3000.csv")
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    for nm, s, color in [("固定O2(B2)", mix_fix, "tab:red"),
                         ("R1核心切换+R2 wq40减半", mix_reg, "tab:green"),
                         ("条件beta加强(单独)", mix_fix_cb, "tab:blue")]:
        c = (1 + s.dropna()).cumprod()
        ax[0].plot(c.index, c.values, label=nm, color=color, lw=1.0)
        ax[1].plot(c.index, (c / c.cummax().clip(lower=1.0) - 1).values, label=nm, color=color, lw=1.0)
    ax[0].set_yscale("log"); ax[0].legend(fontsize=8)
    ax[0].set_title("regime 切换 vs 固定（FIM，2010+，log）")
    ax[1].legend(fontsize=8); ax[1].set_title("回撤对比")
    fig.tight_layout()
    fig.savefig(R / "regime_analysis_u3000.png", dpi=110)
    plt.close(fig)
    print(f"已存 {R}: regime_switch_stats/attrib_stats/condbeta_stats/meta_u3000.csv + png",
          flush=True)
    del d, chA4, chB2, chS, chW
    gc.collect()


if __name__ == "__main__":
    main()
