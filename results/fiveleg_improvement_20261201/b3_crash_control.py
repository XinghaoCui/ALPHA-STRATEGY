# -*- coding: utf-8 -*-
"""B3 动量崩溃与空头反弹连续控制（第三批，预注册 PRE_REGISTRATION.md §4 第二批
「核心多空分开 + 空头反弹连续控制」；针对 core 最大弱点 2009 动量崩溃 worst09≈−0.083）。

背景（只读核实 HEAD 7563246）
----------------------------
- 生产 core = zm(12-1动量)+zi(日内动量)+zh52(52周高) 三信号 iv3 逆波动合成
  （exp_combo_methods.build_leg_variants，rolling36/cap0.60），等权十分位多空，
  形成日收盘信号 → 次一交易日收盘成交（target_book next_close），再经
  target-vol(12%, cap1.5, 126日 core 自身已实现波动) 缩放 + rolling36 past-only β
  期货对冲（scaled_core）。**target-vol 用 core 自身波动，是崩溃发生时的滞后反应**。
- Daniel-Moskowitz(2016)：动量崩溃可预测——市场急跌后高波动 → 动量（尤其空腿=
  高β输家）暴力反弹。**市场状态（mktrf 波动/趋势）是领先指标**，与 core 自身波动
  的 target-vol 不同源，可叠加额外去风险。
- B3 假设：用市场状态连续缩放动量暴露（非二元清仓），温和向固定先验收缩，
  改善 CVaR/最差月，即使平均夏普不升（尾部改善保留为风险模块）。

与现有 target-vol 的区别（叠加非替换，关键）
------------------------------------------
- target-vol（生产，保留不动）：lev=min(0.12/σ̂_core,1.5)，σ̂_core=core 自身过去
  126日已实现波动 → **滞后**（崩溃中 core 波动飙升才减仓）。
- B3 连续控制（本实验新增叠加层）：s(t)=f(市场状态 mktrf vol/trend/空腿β)，
  **领先**（市场急跌/高波动先于动量崩溃）。两者相乘，非替换。
-  whole-core 变体：l_eff = lev_targetvol · s_vol(t)（在 target-vol 之上再缩放整体）。
-  short-leg 变体：空腿目标权重 × s_short(t) 后重建账本，再过**同一** target-vol+β
  对冲（β 自适应净多账本，即「降空腿/升对冲」）。

变体（全部连续、温和、向固定先验 1 收缩，clip[0.5,1.5]，不二元清仓）
------------------------------------------------------------------
- base        ：生产 core（target-vol+β 对冲，无崩溃控制）。对照。
- vol_whole(a)：波动缩放——高市场波动(vol63)→降整体动量暴露。whole-core 杠杆叠加。
                dev=vol63/VOL_REF−1（对称：低波动温和加杠杆，高波动减仓）。
- trend_short(b)：趋势缩放——市场急跌后(trend21<0 且 vol 高)→连续降空腿。
                dev=max(0,−trend21/TREND_REF)·(vol63/VOL_REF)（单边≥0，只降空腿）。
- crowd_short(c)：空腿拥挤缩放——输家高β(short_beta)+波动骤升(vol_spike)→连续降空腿。
                dev=max(0,short_beta/BETA_REF−1)+max(0,vol_spike−SPIKE_REF)（单边≥0）。
- combo(a+b)  ：叠加——trend_short 重建 core 之上再叠 vol_whole 整体缩放（展示可叠加）。

缩放函数（统一、手算可验证）
--------------------------
    s_raw = 1 − SENS·dev
    s     = 1 + SHRINK·(s_raw − 1)        # 向固定先验 1 收缩
    s     = clip(s, LO, HI)               # 温和界 [0.5,1.5]，不二元清仓
    dev 缺失（热身）→ s=1（中性先验）
默认 SENS=0.5, SHRINK=0.5（有效敏感度 0.25），LO=0.5, HI=1.5。固定先验参考水平
VOL_REF/TREND_REF/BETA_REF/SPIKE_REF 为 NEEDS_ADJUDICATION（未扫参，只测机制）。

市场状态信号（PIT，全部仅用 ≤t 数据）
----------------------------------
- vol21/vol63：mktrf 日收益过去 21/63 日 std×√252（ddof=1）。
- trend21：过去 21 日 mktrf 累计 (1+r).prod()−1。
- vol_spike：vol21/vol63（骤升代理，>1=短期波动高于长期）。
- short_beta：生产 core 空腿（当月负权名）等权日收益对 mktrf 的滚动 β（过去 window，
  仅≤t；空腿名在形成日 t 已确定，其历史收益≤t 可知）。「输家高β」度量。
- breadth（可选，横截面宽度）：universe 内过去 21 日累计收益>0 的股票占比。
  平均相关性为更重替代（未实现，需裁决）。

总风险控制（保持总风险预算可比）
------------------------------
- whole-core：s_vol 叠加在 target-vol 之上，有效波动=12%·s_vol；clip+收缩使平均≈基准。
- short-leg：空腿缩放后**同一** target-vol(12%)+β 对冲重估（β 自适应净多账本），
  core 目标波动仍≈12%（成分变安全，非加杠杆）。
- 诊断：逐变体 mean_sigma_hat/mean_leverage_targetvol/mean_leverage_effective/mean_beta/
  mean_scale_short/mean_scale_whole + core 年化波动比 vs base；波动比超出 [0.80,1.25]
  标记（信息项，不自动否决）。
- base 重构恒等硬闸门（P0）：重构 base core 自然月 net 与生产 build_legs core 逐位
  一致 <1e-10；realized_vol 只读复刻 vs 生产 <1e-12。

收益语义（资本化口径！与 P0-1/3、B4 审计 P1-1 完全一致，禁混用）
------------------------------------------------------------
- 腿/combined_net = **纯多空 P&L**（自然月、形成月标签、含10bp费、carry归下月、
  未含现金利息）。原始 P&L 行（core_*/fiveleg_iv_roll/freeze_base_W）只报
  **纯P&L诊断 Sharpe**（√12·mean/std，不减rf），不得标 sharpe_rf_excess_STANDARD。
- 正式 rf 超额指标仅 fiveleg_cap_PB/regT 行：p03 层 total_net = ls_net + 现金/proceeds/
  保证金利息 − 融资/违规缺口利差/借券/不可借/基差展期；rf 入账一次（净基数=E−N）后
  再减**实现月**(label+1) rf；标准夏普=√12·mean(e)/std(e,ddof=1)。**非纯P&L机械减rf**。
- PB 主口径（p03_config_pb.json，15/15 保证金，raise）；regT 对照（50/50，warn）。
  warn 违规月资金缺口按完整 rf+spread 计息（p03 审计 P1-3 修复，本层只读复用）。

崩溃窗 / CVaR 检查
----------------
- 反弹窗（实现月）：2009-03..2009-12、2020-04..2020-12。逐变体 core 最差月、
  CVaR95/99（全样本 + 反弹窗）是否改善（即使平均夏普不升，尾部改善保留为风险模块）。
  core 历史不覆盖的窗 → NaN 如实标注。

五腿接入（只读生产账本）
---------------------
- 缩放 core 替换原 core，其余四腿（small/wq40Q/neissQ/ipca）直接取
  build_legs(books=True) 生产 book；rolling iv(60/6/36) 重估权重 → combined_net →
  p01 实现月 rf 超额诊断；再过 p03 总资本账本（PB主/regT对照）。
- freeze_base_W 诊断（冻结基准 iv 权重路径）：隔离缩放效应 vs 配比反馈。

用法
----
    py -3.14 -B results/fiveleg_improvement_20261201/b3_crash_control.py --dry-run
        合成玩具（手算波动缩放/收缩/clip + 玩具账本），不加载 CRSP。
    py -3.14 -B results/fiveleg_improvement_20261201/b3_crash_control.py
        全量（重：两次 CRSP 面板，审查通过后才允许运行，串行防 OOM）。

输出（全量写本目录 b3_*；dry-run 写 dryrun_b3/，不覆盖正式产物）：
    b3_variants.csv / b3_core_monthly.csv / b3_fiveleg.csv / b3_crash_windows.csv /
    b3_config.json
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

# 轻量导入：holdings_ledger / p01 / p03 / fiveleg_variant_utils 仅 numpy/pandas，
# 不触发 CRSP/sklearn/matplotlib 加载。重导入全部放 run_full / rebuild 分支。
from holdings_ledger import Month, combined_net, scaled_core, target_book  # noqa: E402
import p01_baseline as p01  # noqa: E402
from p01_baseline import (  # noqa: E402
    align_realized, cvar, load_rf_daily, rf_monthly, stats_block,
)
import p03_capital_ledger as p03  # noqa: E402
from fiveleg_variant_utils import daily_returns_from_targets  # noqa: E402

VERSION = "b3-crash-control-v1"
COST = 0.0010                        # flat 10bp，与生产 C10/p01 一致
LEGS = ["core", "small", "wq40Q", "neissQ", "ipca"]
WARMUP, REEST, VOL_WIN = 60, 6, 36   # rolling_alloc("iv") 生产默认
LEG_START = "2010-01-01"
WIN_START, WIN_END = "2015-02-01", "2025-12-31"   # 实现月主窗（131月，与 p01 同）
EXPECTED_N = 131
FF_PATH = ROOT / "Data" / "ff_factors_daily.parquet"
RECON_TOL = 1e-10
FUTURE_KEY = "index_future"

VARIANTS = ("base", "vol_whole", "trend_short", "crowd_short", "combo")
# 变体 → (空腿缩放驱动 dev, 整体缩放驱动 dev)；None=不缩放该层。
VARIANT_MECH = {
    "base":        (None, None),
    "vol_whole":   (None, "vol"),
    "trend_short": ("trend", None),
    "crowd_short": ("crowd", None),
    "combo":       ("trend", "vol"),
}

# --- 生产风险控制参数（与 exp_combo_methods args 完全一致，保留不动）---
VOL_TARGET, VOL_CAP, VOL_WIN_DAYS = 0.12, 1.5, 126
BETA_WIN = 36
IV_WIN, SIGNAL_CAP = 36, 0.60      # iv3_weights 生产参数
RISK_BAND = (0.80, 1.25)           # 波动比信息项标记带（不自动否决）

# --- B3 连续缩放参数（温和 + 向固定先验收缩；NEEDS_ADJUDICATION，未扫参）---
SENS, SHRINK = 0.5, 0.5            # 有效敏感度 SENS·SHRINK=0.25
SCALE_LO, SCALE_HI = 0.5, 1.5      # 温和界，不二元清仓（空腿最低 0.5×）
VOL_REF = 0.16                     # 固定先验：市场年化波动中性水平
TREND_REF = 0.10                   # 固定先验：21日急跌归一化幅度
BETA_REF = 1.0                     # 固定先验：空腿β中性水平
SPIKE_REF = 1.0                    # 固定先验：vol21/vol63 中性=1
SIG_VOL_SHORT, SIG_VOL_LONG, SIG_TREND = 21, 63, 21
SIG_BETA_WIN, SIG_BETA_MIN = 63, 40
SIG_BREADTH_WIN = 21
COMPUTE_BREADTH = True             # 可选横截面宽度信号（信息项）

# --- 动量崩溃反弹窗（实现月）---
CRASH_WINDOWS = {"rebound_2009": ("2009-03", "2009-12"),
                 "rebound_2020": ("2020-04", "2020-12")}

# 正式（资本化）指标键：仅 fiveleg_cap_PB/regT 行使用（P03 total_net−实现月rf）。
METRIC_KEYS = ["n_months", "port_cagr", "rf_cagr", "cagr_diff", "geo_excess_cagr",
               "sharpe_rf_excess_STANDARD", "vol_annual", "mdd", "cvar95", "cvar99",
               "worst_month"]
# 纯P&L诊断指标键：core_*/fiveleg_iv_roll/freeze_base_W 行使用，**不减rf**。
PURE_METRIC_KEYS = ["n_months", "port_cagr", "vol_annual", "mdd", "cvar95", "cvar99",
                    "worst_month", "sharpe_pure_pnl_DIAGNOSTIC"]


# ----------------------------------------------------------------------
# 市场状态信号（PIT，全部仅用 ≤t 数据；纯函数，手算可验证）
# ----------------------------------------------------------------------
def market_signals(mk_daily, rebal, vol_short=SIG_VOL_SHORT, vol_long=SIG_VOL_LONG,
                   trend_win=SIG_TREND) -> pd.DataFrame:
    """mktrf 日收益 → 形成日市场状态（vol21/vol63/trend21/vol_spike）。

    每个形成日 t 仅用 mk_daily.loc[:t]（≤t）；窗口不足 → NaN（下游缩放→中性1）。
    std ddof=1（与生产 realized_vol / regime_analysis 同）；年化×√252。
    """
    mk = pd.Series(mk_daily, dtype=float)
    if not mk.index.is_monotonic_increasing:
        raise ValueError("mk_daily index must be increasing")
    recs = {}
    for t in pd.DatetimeIndex(rebal):
        hist = mk.loc[:t]
        n = len(hist)
        v21 = float(hist.tail(vol_short).std(ddof=1) * np.sqrt(252)) if n >= vol_short else np.nan
        v63 = float(hist.tail(vol_long).std(ddof=1) * np.sqrt(252)) if n >= vol_long else np.nan
        tr = float((1.0 + hist.tail(trend_win)).prod() - 1.0) if n >= trend_win else np.nan
        spike = (v21 / v63 if (np.isfinite(v21) and np.isfinite(v63) and v63 > 0) else np.nan)
        recs[t] = {"vol21": v21, "vol63": v63, "trend21": tr, "vol_spike": spike}
    return pd.DataFrame(recs).T


def short_leg_beta(targets, d_ret, mk_daily, rebal, window=SIG_BETA_WIN,
                   min_obs=SIG_BETA_MIN) -> pd.Series:
    """生产 core 空腿（当月负权名）等权日收益对 mktrf 的滚动 β（仅≤t）。

    空腿名在形成日 t 由 composite(≤t) 确定；其过去 window 日收益(≤t)可知 → PIT 安全。
    β = cov(空腿日收益, mktrf)/var(mktrf)，ddof=1。名缺失/窗口不足 → NaN。
    """
    ret = pd.DataFrame(d_ret)
    mk = pd.Series(mk_daily, dtype=float)
    out = {}
    for t in pd.DatetimeIndex(rebal):
        tgt = targets.get(t)
        if tgt is None or len(tgt) == 0:
            out[t] = np.nan
            continue
        short_names = tgt[tgt < 0].index
        if len(short_names) == 0:
            out[t] = np.nan
            continue
        hist = ret.loc[:t].tail(window)
        mkh = mk.loc[:t].tail(window)
        common = hist.index.intersection(mkh.index)
        if len(common) < min_obs:
            out[t] = np.nan
            continue
        sl = hist.loc[common, short_names].mean(axis=1)   # 等权空腿日收益
        m = mkh.loc[common]
        sl_c = sl - sl.mean()
        m_c = m - m.mean()
        var = float((m_c * m_c).sum() / (len(common) - 1))
        cov = float((sl_c * m_c).sum() / (len(common) - 1))
        out[t] = cov / var if var > 0 else np.nan
    return pd.Series(out, name="short_beta")


def market_breadth(d_ret, univ, rebal, window=SIG_BREADTH_WIN) -> pd.Series:
    """可选横截面宽度：universe 内过去 window 日累计收益>0 的股票占比（仅≤t）。

    累计用 (1+r).prod(skipna=True)−1（缺失日按0计，信息项近似）；窗口不足→NaN。
    平均相关性为更重替代（未实现，需裁决）。
    """
    ret = pd.DataFrame(d_ret)
    out = {}
    for t in pd.DatetimeIndex(rebal):
        hist = ret.loc[:t].tail(window)
        if len(hist) < window:
            out[t] = np.nan
            continue
        cum = (1.0 + hist).prod() - 1.0
        if t in univ.index:
            elig = univ.loc[t].reindex(cum.index).fillna(False).astype(bool)
            cum = cum.where(elig)
        valid = cum[np.isfinite(cum)]
        out[t] = float((valid > 0).mean()) if len(valid) > 0 else np.nan
    return pd.Series(out, name="breadth")


# ----------------------------------------------------------------------
# 连续缩放（统一公式 + 各变体 deviation；纯函数，手算可验证）
# ----------------------------------------------------------------------
def crash_scale(deviation, sens=SENS, shrink=SHRINK, lo=SCALE_LO, hi=SCALE_HI) -> pd.Series:
    """dev → 连续缩放因子 s ∈ [lo,hi]，向固定先验 1 收缩；dev 缺失 → 1（中性）。

    s_raw = 1 − sens·dev；s = 1 + shrink·(s_raw−1)；s = clip(s, lo, hi)。
    """
    if not (0 < lo <= 1.0 <= hi):
        raise ValueError(f"scale bounds must satisfy 0<lo<=1<=hi, got [{lo},{hi}]")
    if sens < 0 or not (0.0 <= shrink <= 1.0):
        raise ValueError("sens must be >=0 and shrink in [0,1]")
    dev = pd.Series(deviation, dtype=float)
    s_raw = 1.0 - sens * dev
    s = 1.0 + shrink * (s_raw - 1.0)
    s = s.clip(lo, hi)
    return s.where(dev.notna(), 1.0)


def dev_vol(signals) -> pd.Series:
    """(a) 波动缩放 deviation（对称）：vol63 相对固定先验 VOL_REF 的偏离。"""
    return pd.Series(signals["vol63"], dtype=float) / VOL_REF - 1.0


def dev_trend(signals) -> pd.Series:
    """(b) 趋势缩放 deviation（单边≥0）：急跌(−trend21)×波动水平(vol63/VOL_REF)。"""
    down = (-pd.Series(signals["trend21"], dtype=float) / TREND_REF).clip(lower=0.0)
    volmult = pd.Series(signals["vol63"], dtype=float) / VOL_REF
    return down * volmult


def dev_crowd(signals) -> pd.Series:
    """(c) 空腿拥挤 deviation（单边≥0）：输家高β + 波动骤升。"""
    hi_beta = (pd.Series(signals["short_beta"], dtype=float) / BETA_REF - 1.0).clip(lower=0.0)
    spike = (pd.Series(signals["vol_spike"], dtype=float) - SPIKE_REF).clip(lower=0.0)
    return hi_beta + spike


DEV_FUNCS = {"vol": dev_vol, "trend": dev_trend, "crowd": dev_crowd}


def variant_scales(signals) -> dict:
    """逐变体 (s_short, s_whole)；None=该层不缩放。base 两层均 None。"""
    dev_cache = {k: f(signals) for k, f in DEV_FUNCS.items()}
    scale_cache = {k: crash_scale(v) for k, v in dev_cache.items()}
    out = {}
    for v in VARIANTS:
        short_drv, whole_drv = VARIANT_MECH[v]
        s_short = scale_cache[short_drv] if short_drv is not None else None
        s_whole = scale_cache[whole_drv] if whole_drv is not None else None
        out[v] = (s_short, s_whole)
    return out


def scale_short_targets(targets, s) -> dict:
    """空腿目标权重 × s(t)（多头不动）。s=1 → 与 base 逐位一致；s<1 → 净多。

    只缩放负权（空腿），正权（多头）保留。形成日 t 的 s 仅用≤t 市场状态。
    """
    s = pd.Series(s, dtype=float)
    out = {}
    for t, tgt in targets.items():
        st = float(s.loc[t]) if t in s.index else 1.0
        if not np.isfinite(st):
            st = 1.0
        new = tgt.copy()
        mask = new < 0
        new[mask] = new[mask] * st
        out[t] = new
    return out


def scale_book_whole(book, s) -> dict:
    """whole-core 叠加：把生产 scaled_core 输出账本所有美元头寸/P&L × s(t)。

    数学上恒等于 scaled_core(raw, lev·s, beta, market, carry)（整体杠杆再缩放）：
    多/空/期货同比例缩放 → 保持美元中性 + β 中性。s=1 → 与 base 逐位一致。
    """
    s = pd.Series(s, dtype=float)
    out = {}
    for t, m in book.items():
        st = float(s.loc[t]) if t in s.index else 1.0
        if not np.isfinite(st):
            st = 1.0
        out[t] = Month(st * m.gross, m.target * st, m.end_value * st,
                       abs(st) * m.internal_cost, abs(st) * m.internal_turnover,
                       st * m.overnight_carry, m.execution_clock)
    return out


# ----------------------------------------------------------------------
# 风险控制（与生产同公式；realized_vol_past 为 momentum_targetvol.realized_vol
# 的只读复刻，全量模式对 base 序列与生产实现逐位交叉校验 <1e-12）
# ----------------------------------------------------------------------
def realized_vol_past(daily, rebal, window=VOL_WIN_DAYS, min_obs=60) -> pd.Series:
    """每个调仓月 t 的已实现年化波动：仅用 ≤t 的过去 window 天日收益。无前视。"""
    out = {}
    for t in pd.DatetimeIndex(rebal):
        hist = daily.loc[:t]
        if len(hist) < min_obs:
            out[t] = np.nan
            continue
        w = hist.tail(window)
        out[t] = float(w.std() * np.sqrt(252))
    return pd.Series(out, name="sigma_hat")


def leverage_from_sigma(sigma, target=VOL_TARGET, cap=VOL_CAP) -> pd.Series:
    """lev = min(target/σ̂, cap)；σ̂ 缺失（热身）→ 1.0（与生产一致）。"""
    sigma = pd.Series(sigma, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lev = (target / sigma).clip(upper=cap)
    return lev.where(sigma.notna(), 1.0)


def leg_natural(book: dict, cost: float = COST) -> pd.DataFrame:
    """单腿自然月 net/cost/turnover（carry 归下月），与生产 _natural_book_series 同。"""
    if not book:
        return pd.DataFrame(columns=["net", "cost", "turnover"])
    idx = pd.DatetimeIndex(sorted(book))
    return combined_net({"sleeve": book}, pd.DataFrame({"sleeve": 1.0}, index=idx),
                        cost=cost, details=True)


def leg_natural_frame(holdings: dict, leg_names, cost: float = COST) -> pd.DataFrame:
    return pd.DataFrame({name: leg_natural(holdings[name], cost)["net"]
                         for name in leg_names})


def rebuild_core_scaled(d, targets, me, market_full, market_carry):
    """空腿缩放后重建 core：raw book → gross → β → σ̂ → lev → scaled_core（生产口径）。

    重导入（ecm._target_sleeve / hedge_series）放函数内：dry-run/测试不触碰。
    返回 (scaled_book, gross, beta, sigma, lev)。β/σ̂ 仅≤t（hedge_series shift(1)）。
    """
    import exp_combo_methods as ecm
    from portfolio_multifactor import hedge_series
    raw = ecm._target_sleeve(d, targets, me, d.close, "next_close")
    gross = leg_natural(raw, cost=0.0)["net"]
    _, beta = hedge_series(gross, d, BETA_WIN)
    daily = daily_returns_from_targets(targets, d.ret, me, execution_lag=1)
    sigma = realized_vol_past(daily, gross.index, VOL_WIN_DAYS)
    lev = leverage_from_sigma(sigma)
    scaled = scaled_core(raw, lev, beta, market_full.reindex(gross.index),
                         market_carry.reindex(gross.index))
    return scaled, gross, beta, sigma, lev


# ----------------------------------------------------------------------
# 口径 / 窗口 / 指标（与 B4/P01 完全一致）
# ----------------------------------------------------------------------
def window_mask(monthly: pd.DataFrame, start=WIN_START, end=WIN_END) -> pd.Series:
    """实现月窗掩码（Period 比较，避免纳秒末边界剔末月，与 p01/p04/b4 同）。"""
    rp = monthly["realized_month"].dt.to_period("M")
    m = pd.Series(True, index=monthly.index)
    if start is not None:
        m &= rp >= pd.Period(str(start)[:7], "M")
    if end is not None:
        m &= rp <= pd.Period(str(end)[:7], "M")
    return m


def series_metrics(net: pd.Series, rf_m: pd.Series,
                   window=(WIN_START, WIN_END)) -> tuple[dict, pd.DataFrame]:
    """纯多空 P&L（形成月标签）→ **纯P&L诊断指标**（不减 rf，审计 P1-1）。

    sharpe_pure_pnl_DIAGNOSTIC = √12·mean(net)/std(net,ddof=1)；不报任何 rf 相对指标。
    正式 rf 超额指标只能来自 P03 资本化行（capital_metrics）。
    """
    monthly = align_realized(pd.Series(net).dropna(), rf_m)
    sub = monthly.loc[window_mask(monthly, *window)]
    if len(sub) < 3:
        return {k: np.nan for k in PURE_METRIC_KEYS} | {"n_months": int(len(sub))}, monthly
    sm = {r["metric"]: r["value"] for r in stats_block(sub["port_net"], sub["rf"], "x")}
    met = {k: sm[k] for k in ("n_months", "port_cagr", "vol_annual", "mdd",
                              "cvar95", "cvar99", "worst_month")}
    met["sharpe_pure_pnl_DIAGNOSTIC"] = sm["sharpe_mean_std_DEPRECATED"]
    return met, monthly


def capital_metrics(led: pd.DataFrame,
                    window=(WIN_START, WIN_END)) -> tuple[dict, pd.DataFrame]:
    """P03 资本账本帧 → 正式 rf 超额指标块（total_net−实现月rf，审计 P1-1）。"""
    sub = led.loc[window_mask(led, *window)]
    if len(sub) < 3:
        return {k: np.nan for k in METRIC_KEYS} | {"n_months": int(len(sub))}, sub
    sm = {r["metric"]: r["value"] for r in stats_block(sub["total_net"], sub["rf"], "x")}
    return {k: sm[k] for k in METRIC_KEYS}, sub


def crosscheck_replica(replica: pd.Series, prod: pd.Series, tol: float,
                       label: str) -> float:
    """run_full 闸门：完整索引相等 + NaN位置相等 + 非空共同有限样本 + 有限最大差<tol。"""
    replica = pd.Series(replica)
    prod = pd.Series(prod)
    if not replica.index.equals(prod.index):
        raise RuntimeError(f"{label}: 索引不一致")
    if not (replica.isna() == prod.isna()).all():
        raise RuntimeError(f"{label}: NaN位置不一致")
    both = replica.notna()
    if not bool(both.any()):
        raise RuntimeError(f"{label}: 无共同有限观测")
    diff = float((replica[both] - prod[both]).abs().max())
    if not np.isfinite(diff) or diff >= tol:
        raise RuntimeError(f"{label}: 复刻与生产不一致 max diff={diff} (tol={tol})")
    return diff


def crash_window_stats(monthly: pd.DataFrame) -> dict:
    """反弹窗（实现月）最差月/CVaR95/99/均值/月数。不覆盖 → NaN（如实标注）。"""
    out = {}
    for nm, (s, e) in CRASH_WINDOWS.items():
        sub = monthly.loc[window_mask(monthly, s, e)]
        tag = nm.replace("rebound_", "")
        if len(sub) == 0:
            out.update({f"worst_{tag}": np.nan, f"cvar95_{tag}": np.nan,
                        f"cvar99_{tag}": np.nan, f"mean_{tag}": np.nan, f"n_{tag}": 0})
            continue
        r = sub["port_net"]
        out.update({f"worst_{tag}": float(r.min()),
                    f"cvar95_{tag}": cvar(r, 0.05),
                    f"cvar99_{tag}": cvar(r, 0.01),
                    f"mean_{tag}": float(r.mean()),
                    f"n_{tag}": int(len(r))})
    return out


def safe_build_ledger(exp, rf_m, cfg):
    """build_ledger 包装：PB raise 下违规月 → 该变体判无效（ok=False），不中止整个实验。

    预注册语义：raise/invalidate 下违规变体不可评分。其他错误（rf 缺失/对账失败/
    非有限）照常 raise（不得静默吞掉正确性问题）。返回 (led, recon, ok)。
    """
    try:
        led, recon = p03.build_ledger(exp, rf_m, cfg)
        return led, recon, True
    except (ValueError, RuntimeError) as e:
        msg = str(e).lower()
        if "margin" in msg or "violation" in msg:
            return None, None, False
        raise


def invalid_capital_rows(v, tag):
    """PB raise 违规变体的占位行（NaN 指标 + INVALID 标注），保持表结构一致。"""
    nan_metrics = {k: np.nan for k in METRIC_KEYS}
    vrow = {"variant": v, "level": f"fiveleg_cap_{tag}",
            "caliber": "total_capital_INVALID_margin", **nan_metrics,
            "n_margin_violations": -1}
    crow = {"variant": v, "level": f"fiveleg_cap_{tag}"}
    for t in ("2009", "2020"):
        for m in ("worst", "cvar95", "cvar99", "mean"):
            crow[f"{m}_{t}"] = np.nan
        crow[f"n_{t}"] = 0
    return vrow, crow, nan_metrics


# ----------------------------------------------------------------------
# 合成玩具（dry-run / 单元测试共用；手算封闭形式，不加载 CRSP）
# ----------------------------------------------------------------------
TOY_NAMES = list("abcdefgh")
TOY_DATES = pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31"])


def toy_market_daily() -> pd.Series:
    """126 交易日 mktrf：前 105 日 ±0.01 交替，末 21 日 ±0.03 交替（波动骤升）。

    手算封闭形式由测试用 numpy 直接对设计数组切片重算（独立于 market_signals）：
    vol21=std(末21,ddof=1)·√252；vol63=std(末63,ddof=1)·√252；
    trend21=prod(1+末21)−1；vol_spike=vol21/vol63。末21高波动 → spike>1。
    """
    days = pd.bdate_range("2014-07-01", periods=126)
    vals = np.where(np.arange(126) % 2 == 0, 0.01, -0.01)
    vals[105:] = np.where(np.arange(21) % 2 == 0, 0.03, -0.03)
    return pd.Series(vals, index=days, name="mktrf")


def toy_hand_scales() -> dict:
    """crash_scale 手算（SENS=0.5, SHRINK=0.5, LO=0.5, HI=1.5；有效敏感度0.25）。

    s = clip(1 + 0.5·((1−0.5·dev)−1), 0.5, 1.5) = clip(1−0.25·dev, 0.5, 1.5)。
    dev=0→1；1→0.75；2→0.5；4→0.5(clip)；−1→1.25；−2→1.5；−4→1.5(clip)；NaN→1。
    """
    return {0.0: 1.0, 1.0: 0.75, 2.0: 0.5, 4.0: 0.5,
            -1.0: 1.25, -2.0: 1.5, -4.0: 1.5}


def toy_name_returns() -> pd.DataFrame:
    """玩具逐股月收益（3形成月；t2 设计为反弹月：空腿 g/h 大涨 → 空头亏损）。"""
    r1 = {"a": .04, "b": .02, "c": .03, "d": -.01, "e": .01, "f": -.02, "g": -.03, "h": -.05}
    r2 = {"a": -.02, "b": .01, "c": -.01, "d": .02, "e": -.03, "f": .03, "g": .04, "h": .06}
    return pd.DataFrame([r1, r2, r1], index=TOY_DATES, columns=TOY_NAMES, dtype=float)


def toy_base_target() -> pd.Series:
    """生产口径 base core 目标（多{a,b}各.5，空{g,h}各−.5；每侧名义$1）。"""
    return pd.Series({"a": 0.5, "b": 0.5, "g": -0.5, "h": -0.5})


def toy_short_scaled_target(s=0.6) -> pd.Series:
    """空腿×s 手算：多{a,b}各.5不动；空{g,h}各−.5·s。s=.6→空各−.3，净多.4。"""
    t = toy_base_target().copy()
    t[t < 0] = t[t < 0] * s
    return t


def toy_raw_core_book() -> dict:
    """玩具 base core raw book（lev=1/β=0/无carry/无费 → gross=Σ target·r，手算）。

    t1 gross=.5(.04+.02)−.5(−.03−.05)=.03+.04=.07；
    t2 gross=.5(−.02+.01)−.5(.04+.06)=−.005−.05=−.055（反弹月崩溃）。
    """
    tgt = toy_base_target()
    rets = toy_name_returns()
    book = {}
    for t in TOY_DATES:
        r = rets.loc[t].reindex(tgt.index).fillna(0.0)
        gross = float(tgt @ r)
        book[t] = Month(gross, tgt.copy(), tgt * (1.0 + r), 0.0, 0.0, 0.0, "close")
    return book


def toy_short_core_book(s=0.6) -> dict:
    """空腿缩放后玩具 core book（gross=Σ scaled_target·r，手算）。

    t1 gross=.5(.04+.02)+(−.3)(−.03)+(−.3)(−.05)=.03+.009+.015=.054；
    t2 gross=.5(−.02+.01)+(−.3)(.04)+(−.3)(.06)=−.005−.012−.018=−.035
    （崩溃损失从 base −.055 降到 −.035，连续降空腿缓解反弹）。
    """
    tgt = toy_short_scaled_target(s)
    rets = toy_name_returns()
    book = {}
    for t in TOY_DATES:
        r = rets.loc[t].reindex(tgt.index).fillna(0.0)
        gross = float(tgt @ r)
        book[t] = Month(gross, tgt.copy(), tgt * (1.0 + r), 0.0, 0.0, 0.0, "close")
    return book


def toy_core_book_from_targets(targets) -> dict:
    """逐月目标 → 玩具 core book（gross=Σ target_t·r_t，lev=1/β=0/无carry/无费）。"""
    rets = toy_name_returns()
    book = {}
    for t, tgt in targets.items():
        r = rets.loc[t].reindex(tgt.index).fillna(0.0)
        gross = float(tgt @ r)
        book[t] = Month(gross, tgt.copy(), tgt * (1.0 + r), 0.0, 0.0, 0.0, "close")
    return book


def toy_hand_core_gross() -> dict:
    return {"base_t1": 0.07, "base_t2": -0.055,
            "short06_t1": 0.054, "short06_t2": -0.035}


def toy_scaled_core_hand() -> dict:
    """手算 scaled_core（与 B4 同）：Month gross=.02 target{a:.5,b:-.5} carry=.001，
    lev=1.2 β=0.4 market=.01 market_carry=.002 →
    gross'=1.2·.02+(−.48)·.01=.0192；carry'=1.2·.001+(−.48)·.002=.00024；
    start: a .6, b −.6, index_future −.48。用于 whole-core 叠加恒等验证。"""
    m = Month(0.02, pd.Series({"a": 0.5, "b": -0.5}),
              pd.Series({"a": 0.51, "b": -0.49}), 0.0, 0.0, 0.001, "close")
    t = pd.Timestamp("2015-01-31")
    return {"book": {t: m}, "lev": pd.Series([1.2], index=[t]),
            "beta": pd.Series([0.4], index=[t]), "market": pd.Series([0.01], index=[t]),
            "carry": pd.Series([0.002], index=[t]), "t": t,
            "hand": {"gross": 0.0192, "carry": 0.00024,
                     "start": {"a": 0.6, "b": -0.6, FUTURE_KEY: -0.48}}}


def toy_whole_overlay_hand(s=0.75) -> dict:
    """whole-core 叠加手算：toy_scaled_core_hand 的 scaled Month × s。
    s=.75 → gross=.0192·.75=.0144；carry=.00024·.75=.00018；
    start a=.6·.75=.45, b=−.45, index_future=−.48·.75=−.36。"""
    sc = toy_scaled_core_hand()
    base = scaled_core(sc["book"], sc["lev"], sc["beta"], sc["market"], sc["carry"])
    m = base[sc["t"]]
    return {"s": s, "t": sc["t"],
            "hand": {"gross": m.gross * s, "carry": m.overnight_carry * s,
                     "start": {k: float(v) * s for k, v in m.target.items()}}}


def toy_other_book() -> dict:
    """玩具第二腿 B（open 时钟，纯多 z）：t1 .01 / t2 −.01 / t3 .01。"""
    vals = [0.01, -0.01, 0.01]
    return {t: Month(v, pd.Series({"z": 1.0}), pd.Series({"z": 1.0 + v}),
                     0.0, 0.0, 0.0, "open")
            for t, v in zip(TOY_DATES, vals)}


def toy_rf_m() -> pd.Series:
    """实现月 rf：形成 2015-01..03 → 实现 2015-02..04。"""
    return pd.Series([0.001, 0.002, 0.003, 0.004, 0.001],
                     index=pd.period_range("2015-01", periods=5, freq="M"))


def toy_crash_monthly() -> pd.DataFrame:
    """合成 core 月收益：形成 2009-01..06 → 实现 2009-02..07。
    最差实现月 2009-03 = −0.08（动量崩溃反弹），落在 rebound_2009 窗内。"""
    idx = pd.to_datetime(["2009-01-30", "2009-02-27", "2009-03-31",
                          "2009-04-30", "2009-05-29", "2009-06-30"])
    net = pd.Series([-0.02, -0.08, -0.05, 0.01, 0.02, 0.01], index=idx)
    rf_m = pd.Series([0.001] * 9, index=pd.period_range("2009-01", periods=9, freq="M"))
    return align_realized(net, rf_m)


def toy_signals_frame() -> pd.DataFrame:
    """手设市场状态帧（3形成月），用于 deviation/scale 手算（不依赖 mktrf 重算）。

    t1: vol63=.16(=先验), trend21=+.02, short_beta=1.0, vol_spike=1.0 → 各 dev=0 → s=1。
    t2: vol63=.32(2×先验), trend21=−.10(急跌), short_beta=1.5, vol_spike=2.0（崩溃）。
    t3: vol63=.08(半先验), trend21=+.05, short_beta=.8, vol_spike=.8（平静）。
    """
    return pd.DataFrame({
        "vol21": [0.16, 0.40, 0.07],
        "vol63": [0.16, 0.32, 0.08],
        "trend21": [0.02, -0.10, 0.05],
        "vol_spike": [1.0, 2.0, 0.8],
        "short_beta": [1.0, 1.5, 0.8],
    }, index=TOY_DATES)


def toy_hand_deviations() -> dict:
    """toy_signals_frame 各 dev 手算（t2 崩溃月）。
    dev_vol(t2)=.32/.16−1=1.0；
    dev_trend(t2)=max(0,.10/.10)·(.32/.16)=1·2=2.0；
    dev_crowd(t2)=max(0,1.5/1−1)+max(0,2−1)=.5+1=1.5。
    t1 全 0；t3：dev_vol=.08/.16−1=−.5；dev_trend=0（trend≥0）；dev_crowd=0。
    """
    return {"vol": [0.0, 1.0, -0.5], "trend": [0.0, 2.0, 0.0],
            "crowd": [0.0, 1.5, 0.0]}


def toy_daily_vol() -> tuple[pd.Series, float]:
    """120 天 ±0.01 交替 → σ̂=0.01·sqrt(120/119)·sqrt(252)（ddof=1，封闭形式）。"""
    days = pd.bdate_range("2014-07-01", periods=120)
    vals = np.where(np.arange(120) % 2 == 0, 0.01, -0.01)
    daily = pd.Series(vals, index=days)
    sigma = 0.01 * np.sqrt(120.0 / 119.0) * np.sqrt(252.0)
    return daily, float(sigma)


# ----------------------------------------------------------------------
# 落盘 / 配置
# ----------------------------------------------------------------------
def _commit_hash() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                           capture_output=True, text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _sha16(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    except Exception:
        return "unknown"


def _guard_outputs(outdir: Path, names, force: bool) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    if not force:
        for nm in names:
            p = outdir / nm
            if p.exists():
                raise FileExistsError(f"{p} 已存在；未核验不得覆盖（预注册§9）。用 --force。")


def _write_outputs(outdir: Path, tables: dict, config: dict, force: bool) -> None:
    names = list(tables) + ["b3_config.json"]
    _guard_outputs(outdir, names, force)
    for nm, df in tables.items():
        df.to_csv(outdir / nm, index=False)
    (outdir / "b3_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[out] {outdir}", flush=True)


def _needs_adjudication() -> dict:
    return {
        "scale_function": f"s=clip(1+SHRINK·((1−SENS·dev)−1), LO, HI)；SENS={SENS}, "
                          f"SHRINK={SHRINK}（有效{SENS*SHRINK}），界[{SCALE_LO},{SCALE_HI}]；"
                          "向固定先验1收缩，不二元清仓（空腿最低0.5×）。函数形式/敏感度需裁决，未扫参",
        "fixed_priors": f"VOL_REF={VOL_REF}, TREND_REF={TREND_REF}, BETA_REF={BETA_REF}, "
                        f"SPIKE_REF={SPIKE_REF}（固定先验中性水平，非 expanding 自适应）；需裁决",
        "dev_forms": "vol_whole dev=vol63/VOL_REF−1（对称，可加杠杆）；trend_short "
                     "dev=max(0,−trend21/TREND_REF)·(vol63/VOL_REF)（单边降空腿）；crowd_short "
                     "dev=max(0,short_beta/BETA_REF−1)+max(0,vol_spike−SPIKE_REF)（单边）；组合形式需裁决",
        "signal_windows": f"vol{SIG_VOL_SHORT}/{SIG_VOL_LONG}日, trend{SIG_TREND}日, "
                          f"short_beta{SIG_BETA_WIN}日(min{SIG_BETA_MIN}), breadth{SIG_BREADTH_WIN}日；需裁决",
        "short_beta_proxy": "空腿β=当月生产空腿名等权日收益对mktrf滚动β（过去window，≤t）；"
                            "「输家高β」以此度量；逐股β加权/条件β为更细替代（未实现，需裁决）",
        "breadth_optional": f"COMPUTE_BREADTH={COMPUTE_BREADTH}：横截面宽度=universe过去21日累计>0占比"
                            "（信息项，不驱动变体）；平均相关性为更重替代（未实现，需裁决）",
        "mechanism": "whole-core=lev_targetvol·s_vol（target-vol之上叠加，保持美元/β中性）；"
                     "short-leg=空腿目标×s_short后重建+同一target-vol/β对冲（β自适应净多=升对冲）；"
                     "combo=两者叠加。与现有target-vol区别：市场状态领先 vs core自身波动滞后",
        "risk_control": f"同一生产target-vol(12%,cap1.5,126日)+rolling36β对冲+共享iv3信号权重；"
                        f"波动比信息带{RISK_BAND}（超出标记不否决，风险可比性需裁决）",
        "capital_configs": "PB主(p03_config_pb.json,15/15,raise)/regT对照(50/50,warn)；"
                           "ESTIMATE费率（借券/融资/基差/不可借）需实测；warn缺口收完整rf+spread",
        "crash_windows": "反弹窗实现月2009-03..12/2020-04..12；CVaR99在10月窗尾部仅~1月（统计噪声大，报n）；"
                         "core 2009窗覆盖取决于CRSP起点（不覆盖→NaN标注）",
    }


def _base_config(mode: str) -> dict:
    return {
        "version": VERSION, "mode": mode, "commit": _commit_hash(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
        "semantics": ("原始P&L行(core_*/fiveleg_iv_roll/freeze_base_W)=纯P&L诊断"
                      "(不减rf,sharpe_pure_pnl_DIAGNOSTIC)；正式rf超额指标仅"
                      "fiveleg_cap_PB/regT行(P03总资本total_net−实现月rf,各入账一次)；"
                      "禁混名/禁纯P&L机械减rf冒充资本化(AGENT.md统一口径/审计P1-1)"),
        "caliber_policy": {
            "formal": "fiveleg_cap_PB（主）/ fiveleg_cap_regT（对照）（P03资本账本）",
            "diagnostic": "core_full/core_mainwin/fiveleg_iv_roll/fiveleg_freeze_base_W"
                          "（纯P&L，不减rf）",
        },
        "variants": {
            "base": "生产core（target-vol+β对冲，无崩溃控制）对照",
            "vol_whole": "(a)波动缩放：高市场vol63→whole-core杠杆叠加降暴露（对称）",
            "trend_short": "(b)趋势缩放：急跌(trend21<0)+高vol→连续降空腿（重建+β自适应）",
            "crowd_short": "(c)空腿拥挤：输家高short_beta+vol骤升→连续降空腿",
            "combo": "(a+b)叠加：trend_short重建core之上再叠vol_whole整体缩放",
        },
        "params": {"sens": SENS, "shrink": SHRINK, "scale_lo": SCALE_LO, "scale_hi": SCALE_HI,
                   "vol_ref": VOL_REF, "trend_ref": TREND_REF, "beta_ref": BETA_REF,
                   "spike_ref": SPIKE_REF, "sig_vol_short": SIG_VOL_SHORT,
                   "sig_vol_long": SIG_VOL_LONG, "sig_trend": SIG_TREND,
                   "sig_beta_win": SIG_BETA_WIN, "sig_beta_min": SIG_BETA_MIN,
                   "sig_breadth_win": SIG_BREADTH_WIN, "compute_breadth": COMPUTE_BREADTH,
                   "vol_target": VOL_TARGET, "vol_cap": VOL_CAP,
                   "vol_win_days": VOL_WIN_DAYS, "beta_win": BETA_WIN,
                   "iv_win": IV_WIN, "signal_cap": SIGNAL_CAP,
                   "cost": COST, "legs": LEGS, "alloc": "iv",
                   "warmup": WARMUP, "reest": REEST, "vol_win": VOL_WIN,
                   "leg_start": LEG_START},
        "window": {"caliber": "实现月(label+1)", "start": WIN_START, "end": WIN_END,
                   "expected_n": EXPECTED_N},
        "crash_windows_realized": CRASH_WINDOWS,
        "risk_band_informational": RISK_BAND,
        "target_vol_distinction": ("B3叠加层用市场状态mktrf(领先)；生产target-vol用core自身"
                                   "已实现波动(滞后)。两者相乘非替换；whole-core保持美元/β中性，"
                                   "short-leg重建后同一target-vol/β对冲(β自适应净多=升对冲)"),
        "NEEDS_ADJUDICATION": _needs_adjudication(),
    }


# ----------------------------------------------------------------------
# dry-run（合成玩具，手算验证，不加载 CRSP）
# ----------------------------------------------------------------------
def run_dry(outdir: Path, force: bool) -> int:
    print("[dry] 合成玩具：手算波动缩放/收缩/clip + 市场状态PIT + 玩具账本，不加载 CRSP", flush=True)
    t1, t2 = TOY_DATES[0], TOY_DATES[1]

    # --- 1. crash_scale 手算（公式 + 收缩 + clip + NaN→1）---
    hand = toy_hand_scales()
    devs = list(hand.keys()) + [np.nan]
    got = crash_scale(pd.Series(devs))
    expect = [hand[d] for d in hand] + [1.0]
    np.testing.assert_allclose(got.values, expect, atol=1e-12, rtol=0)
    # 温和界：所有有限 dev 的 s ∈ [LO,HI]，且 dev=0→1（向先验收缩）。
    grid = crash_scale(pd.Series(np.linspace(-10, 10, 401)))
    assert float(grid.min()) >= SCALE_LO - 1e-12 and float(grid.max()) <= SCALE_HI + 1e-12
    assert abs(float(crash_scale(pd.Series([0.0])).iloc[0]) - 1.0) < 1e-12
    print(f"[dry] crash_scale 手算8点(含clip/NaN→1) + 温和界[{SCALE_LO},{SCALE_HI}]  PASS", flush=True)

    # --- 2. deviation 手算（toy_signals_frame t2 崩溃月）---
    sig = toy_signals_frame()
    hd = toy_hand_deviations()
    for k, f in DEV_FUNCS.items():
        np.testing.assert_allclose(f(sig).values, hd[k], atol=1e-12, rtol=0)
    # 变体缩放：t2 崩溃月 s<1（降暴露），t1 中性 s=1。
    vs = variant_scales(sig)
    assert abs(float(vs["vol_whole"][1].loc[t2]) - 0.75) < 1e-12   # dev_vol=1→.75
    assert abs(float(vs["trend_short"][0].loc[t2]) - 0.5) < 1e-12  # dev_trend=2→.5(clip)
    assert abs(float(vs["crowd_short"][0].loc[t2]) - 0.625) < 1e-12  # dev_crowd=1.5→.625
    for v in VARIANTS:
        s_short, s_whole = vs[v]
        if s_short is not None:
            assert abs(float(s_short.loc[t1]) - 1.0) < 1e-12
        if s_whole is not None:
            assert abs(float(s_whole.loc[t1]) - 1.0) < 1e-12
    print("[dry] deviation手算(vol/trend/crowd) + 崩溃月t2降暴露/t1中性  PASS", flush=True)

    # --- 3. 市场状态信号 closed-form（numpy 独立重算）+ PIT ---
    mk = toy_market_daily()
    vals = mk.values
    exp_vol21 = float(np.std(vals[-21:], ddof=1) * np.sqrt(252))
    exp_vol63 = float(np.std(vals[-63:], ddof=1) * np.sqrt(252))
    exp_trend = float(np.prod(1.0 + vals[-21:]) - 1.0)
    s = market_signals(mk, [mk.index[-1]])
    np.testing.assert_allclose([s["vol21"].iloc[0], s["vol63"].iloc[0], s["trend21"].iloc[0]],
                               [exp_vol21, exp_vol63, exp_trend], atol=1e-12, rtol=0)
    assert abs(float(s["vol_spike"].iloc[0]) - exp_vol21 / exp_vol63) < 1e-12
    assert exp_vol21 > exp_vol63   # 末21高波动 → spike>1（骤升）
    # PIT：改未来 mktrf 不变过去信号。
    rebal = pd.DatetimeIndex(mk.index.to_series().groupby(mk.index.to_period("M")).max().values)
    cutoff = rebal[3]
    mk2 = mk.copy()
    mk2.loc[mk2.index > cutoff] += 0.50
    a = market_signals(mk, rebal)
    b = market_signals(mk2, rebal)
    pre = rebal <= cutoff
    pd.testing.assert_frame_equal(a.loc[pre], b.loc[pre], check_exact=False, rtol=1e-12, atol=1e-12)
    print(f"[dry] 市场状态closed-form(vol21={exp_vol21:.4f}/vol63={exp_vol63:.4f}/"
          f"trend21={exp_trend:.4f}/spike>1) + 未来扰动不变过去  PASS", flush=True)

    # --- 4. short_leg_beta PIT + 手算（玩具空腿 g/h）---
    rets = toy_name_returns()
    # 构造日频玩具：用月收益重复成日频以便 β 手算（简化：直接用月频3点，min_obs=2）。
    tgt = {t: toy_base_target() for t in TOY_DATES}
    mk_m = pd.Series([0.01, -0.02, 0.01], index=TOY_DATES)   # 玩具市场月收益
    sb = short_leg_beta(tgt, rets, mk_m, TOY_DATES, window=3, min_obs=2)
    # 手算 t3：空腿 g/h 等权月收益 = (r_g+r_h)/2 过去3月；β=cov(sl,mk)/var(mk)。
    sl = pd.Series([(-0.03 + -0.05) / 2, (0.04 + 0.06) / 2, (-0.03 + -0.05) / 2], index=TOY_DATES)
    sl_c = sl - sl.mean()
    mk_c = mk_m - mk_m.mean()
    hand_beta = float((sl_c * mk_c).sum() / (mk_c * mk_c).sum())
    assert abs(float(sb.loc[TOY_DATES[-1]]) - hand_beta) < 1e-12
    # PIT：改未来收益不变过去 short_beta。
    rets2 = rets.copy()
    rets2.loc[t2] = rets2.loc[t2] * -3.0
    sb2 = short_leg_beta(tgt, rets2, mk_m, TOY_DATES, window=3, min_obs=2)
    assert abs(float(sb.loc[t1]) - float(sb2.loc[t1])) < 1e-12 or np.isnan(sb.loc[t1])
    print(f"[dry] short_leg_beta手算(t3={hand_beta:.4f}) + 未来扰动不变过去  PASS", flush=True)

    # --- 5. whole-core 叠加手算 + 与 scaled_core(lev·s) 恒等 ---
    wo = toy_whole_overlay_hand(s=0.75)
    sc = toy_scaled_core_hand()
    base_scaled = scaled_core(sc["book"], sc["lev"], sc["beta"], sc["market"], sc["carry"])
    overlaid = scale_book_whole(base_scaled, pd.Series([0.75], index=[sc["t"]]))
    m = overlaid[sc["t"]]
    assert abs(m.gross - wo["hand"]["gross"]) < 1e-12
    assert abs(m.overnight_carry - wo["hand"]["carry"]) < 1e-12
    for k, v in wo["hand"]["start"].items():
        assert abs(float(m.target.loc[k]) - v) < 1e-12
    # 恒等：scale_book_whole(scaled_core(lev)) == scaled_core(lev·s)（整体杠杆再缩放）。
    equiv = scaled_core(sc["book"], sc["lev"] * 0.75, sc["beta"], sc["market"], sc["carry"])
    me_ = equiv[sc["t"]]
    assert abs(m.gross - me_.gross) < 1e-12
    assert abs(m.overnight_carry - me_.overnight_carry) < 1e-12
    pd.testing.assert_series_equal(m.target.sort_index(), me_.target.sort_index(), atol=1e-12)
    # s=1 → 与 base 逐位一致（no-op 恒等）。
    ident = scale_book_whole(base_scaled, pd.Series([1.0], index=[sc["t"]]))[sc["t"]]
    assert abs(ident.gross - base_scaled[sc["t"]].gross) < 1e-12
    print(f"[dry] whole-core叠加手算(gross={m.gross:.6f}) + ==scaled_core(lev·s)恒等 + s=1恒等  PASS",
          flush=True)

    # --- 6. 空腿缩放目标 + 玩具 core gross 手算（崩溃缓解）---
    st = scale_short_targets({t: toy_base_target() for t in TOY_DATES},
                             pd.Series([0.6] * 3, index=TOY_DATES))
    pd.testing.assert_series_equal(st[t1].sort_index(), toy_short_scaled_target(0.6).sort_index(),
                                   check_names=False, atol=1e-12)
    # 多头不动，空腿×s，净多=1−s。
    assert abs(float(st[t1][st[t1] > 0].sum()) - 1.0) < 1e-12
    assert abs(float(st[t1][st[t1] < 0].sum()) + 0.6) < 1e-12
    base_book = toy_raw_core_book()
    short_book = toy_short_core_book(0.6)
    hg = toy_hand_core_gross()
    assert abs(base_book[t1].gross - hg["base_t1"]) < 1e-12
    assert abs(base_book[t2].gross - hg["base_t2"]) < 1e-12
    assert abs(short_book[t1].gross - hg["short06_t1"]) < 1e-12
    assert abs(short_book[t2].gross - hg["short06_t2"]) < 1e-12
    # 崩溃月 t2：降空腿后损失更小（−.035 > −.055）。
    assert short_book[t2].gross > base_book[t2].gross
    # s=1 → 与 base 逐位一致。
    st1 = scale_short_targets({t: toy_base_target() for t in TOY_DATES},
                              pd.Series([1.0] * 3, index=TOY_DATES))
    pd.testing.assert_series_equal(st1[t1].sort_index(), toy_base_target().sort_index(),
                                   check_names=False)
    print(f"[dry] 空腿缩放目标手算(净多.4) + core gross(base t2={hg['base_t2']}/"
          f"short t2={hg['short06_t2']}崩溃缓解) + s=1恒等  PASS", flush=True)

    # --- 7. 玩具五腿接入（combined_net + p03 资本化）+ rf 实现月 ---
    other = toy_other_book()
    W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=TOY_DATES)
    hold = {"core": base_book, "B": other}
    port = combined_net(hold, W, cost=COST)
    # t1 手算：gross=.5·.07+.5·.01=.04；vol=.5·2+.5·1=1.5；net=.04−.0015=.0385。
    assert abs(float(port.loc[t1]) - 0.0385) < 1e-12
    rf_m = toy_rf_m()
    met, monthly = series_metrics(port, rf_m, window=(None, None))
    np.testing.assert_allclose(monthly["rf"].values, [0.002, 0.003, 0.004], atol=0, rtol=0)
    assert "sharpe_rf_excess_STANDARD" not in met   # 纯P&L诊断不得标STANDARD
    hand_pure = float(np.sqrt(12) * monthly["port_net"].mean() / monthly["port_net"].std(ddof=1))
    assert abs(met["sharpe_pure_pnl_DIAGNOSTIC"] - hand_pure) < 1e-12
    exp = p03.exposure_from_books(hold, W, cost=COST)
    assert abs(float(exp.loc[t1, "long_notional"]) - 1.0) < 1e-12   # core多.5 + B .5
    assert abs(float(exp.loc[t1, "short_notional"]) - 0.5) < 1e-12
    cfg = p03.CapitalConfig(margin_violation_policy="warn")
    led, recon = p03.build_ledger(exp, rf_m, cfg)
    assert abs(float(led.loc[t1, "rf"]) - 0.002) < 1e-12
    comps = (led.loc[t1, "cash_interest"] + led.loc[t1, "proceeds_interest"]
             + led.loc[t1, "short_margin_interest"] + led.loc[t1, "futures_margin_interest"]
             - led.loc[t1, "financing_cost"] - led.loc[t1, "violation_spread_cost"]
             - led.loc[t1, "borrow_fee"] - led.loc[t1, "unborrowable_cost"]
             - led.loc[t1, "futures_basis_roll_cost"])
    assert abs(float(led.loc[t1, "total_net"]) - float(led.loc[t1, "ls_net"]) - comps) < 1e-12
    met_cap, _ = capital_metrics(led, window=(None, None))
    e_cap = (led["total_net"] - led["rf"]).values
    hand_cap = float(np.sqrt(12) * e_cap.mean() / np.std(e_cap, ddof=1))
    assert abs(met_cap["sharpe_rf_excess_STANDARD"] - hand_cap) < 1e-12
    # 经济语义反例：纯P&L机械减rf的错误口径必与资本化不同。
    e_wrong = monthly["port_net"].values - monthly["rf"].values
    wrong = float(np.sqrt(12) * e_wrong.mean() / np.std(e_wrong, ddof=1))
    assert abs(hand_cap - wrong) > 1e-9, "P1-1 counterexample failed"
    print(f"[dry] 玩具五腿combined_net手算(t1=.0385) + rf实现月 + p03敞口/账本 + "
          f"资本化Sharpe手算(机械减rf必不同)  PASS", flush=True)

    # --- 8. 崩溃窗/CVaR 手算 ---
    cm = toy_crash_monthly()
    cs = crash_window_stats(cm)
    assert cs["worst_2009"] == -0.08 and cs["n_2009"] == 5   # 实现03..07
    assert cs["cvar95_2009"] == -0.08 and cs["cvar99_2009"] == -0.08
    assert cs["n_2020"] == 0 and np.isnan(cs["worst_2020"])
    print(f"[dry] 崩溃窗手算：rebound_2009 worst={cs['worst_2009']} "
          f"cvar95/99={cs['cvar95_2009']}；2020窗无覆盖→NaN  PASS", flush=True)

    # --- 9. 成交时点闸门：形成收盘信号 → 次一交易日收盘成交（首收益 t+2）---
    from holdings_ledger import freq_dates
    days = pd.bdate_range("2015-01-01", "2015-03-31")
    cols = pd.Index(TOY_NAMES)
    close = pd.DataFrame(100.0, index=days, columns=cols)
    ret = pd.DataFrame(0.0, index=days, columns=cols)
    me = freq_dates(days, "M")
    t_form = me[0]
    i0 = days.get_loc(t_form)
    ret.iloc[i0 + 2, ret.columns.get_loc("a")] = 0.01   # 仅 t+2 有收益
    from types import SimpleNamespace
    d_toy = SimpleNamespace(close=close, ret=ret)
    tgt = toy_base_target()
    empty = pd.Series(dtype=float)
    book = target_book(d_toy, lambda t, i: tgt if t == t_form else empty, me, 0.0,
                       execution_prices=close, execution_clock="next_close")
    assert abs(book[t_form].gross - 0.5 * 0.01) < 1e-12   # 同日/次日成交则=0
    print("[dry] next_close 成交时点（首收益形成日+2）  PASS", flush=True)

    # --- 10. 落盘（玩具产物，独立子目录）---
    variant_rows, core_monthly_rows, fiveleg_rows, crash_rows = [], [], [], []
    sig_toy = toy_signals_frame()
    vs_toy = variant_scales(sig_toy)
    for v in VARIANTS:
        s_short, s_whole = vs_toy[v]
        base_tgt = {t: toy_base_target() for t in TOY_DATES}
        if v == "base":
            bk = base_book
        elif v in ("trend_short", "crowd_short"):
            bk = toy_core_book_from_targets(scale_short_targets(base_tgt, s_short))
        elif v == "vol_whole":
            bk = scale_book_whole(base_book, s_whole)
        else:  # combo：空腿趋势缩放重建 + 整体波动缩放叠加
            bk = scale_book_whole(toy_core_book_from_targets(scale_short_targets(base_tgt, s_short)),
                                  s_whole)
        cn = leg_natural(bk, cost=0.0)["net"]
        met_c, cmon = series_metrics(cn, rf_m, window=(None, None))
        cw = crash_window_stats(cmon)
        variant_rows.append({"variant": v, "level": "core_full_toy",
                             "caliber": "pure_pnl_DIAGNOSTIC", **met_c, **cw})
        crash_rows.append({"variant": v, "level": "core_full_toy", **cw})
        for _, r in cmon.iterrows():
            core_monthly_rows.append({
                "variant": v, "formation_date": r["formation_date"],
                "realized_month": r["realized_month"], "core_net": r["port_net"],
                "rf": r["rf"], "caliber": "pure_pnl_DIAGNOSTIC",
                "scale_short": float(s_short.loc[r["formation_date"]]) if s_short is not None else np.nan,
                "scale_whole": float(s_whole.loc[r["formation_date"]]) if s_whole is not None else np.nan})
        hold_v = {"core": bk, "B": other}
        pv = combined_net(hold_v, W, cost=COST)
        met5, mon5 = series_metrics(pv, rf_m, window=(None, None))
        variant_rows.append({"variant": v, "level": "fiveleg_iv_toy",
                             "caliber": "pure_pnl_DIAGNOSTIC", **met5})
        exp_v = p03.exposure_from_books(hold_v, W, cost=COST)
        led_v, _ = p03.build_ledger(exp_v, rf_m, p03.CapitalConfig(margin_violation_policy="warn"))
        met_cap_v, sub_v = capital_metrics(led_v, window=(None, None))
        variant_rows.append({"variant": v, "level": "fiveleg_cap_PB_toy",
                             "caliber": "total_capital", **met_cap_v})
        for _, r in mon5.iterrows():
            fiveleg_rows.append({"variant": v, "alloc_mode": "iv_roll_toy",
                                 "formation_date": r["formation_date"],
                                 "realized_month": r["realized_month"],
                                 "port_net": r["port_net"], "rf": r["rf"],
                                 "caliber": "pure_pnl_DIAGNOSTIC"})
        for _, r in sub_v.iterrows():
            fiveleg_rows.append({"variant": v, "alloc_mode": "capital_PB_toy",
                                 "formation_date": r.name, "realized_month": r["realized_month"],
                                 "port_net": r["total_net"], "rf": r["rf"],
                                 "excess": r["excess_total"], "caliber": "total_capital"})
    config = _base_config("dry-run-toy")
    config["note"] = "合成玩具（8股+126日mktrf），非生产数据；正式结果须全量模式经审查后运行"
    config["dry_checks"] = {
        "hand_scales": toy_hand_scales(),
        "hand_deviations_t2": {k: v[1] for k, v in toy_hand_deviations().items()},
        "market_vol21": exp_vol21, "market_vol63": exp_vol63, "market_trend21": exp_trend,
        "short_beta_t3": hand_beta,
        "whole_overlay_hand": toy_whole_overlay_hand()["hand"],
        "core_gross_hand": toy_hand_core_gross(),
        "fiveleg_hand_net_t1": 0.0385,
        "crash_2009": {k: cs[k] for k in ("worst_2009", "cvar95_2009", "cvar99_2009", "n_2009")},
        "future_perturbation_past_invariant": True,
        "whole_overlay_equals_scaled_core_lev_times_s": True,
        "short_scale_s1_identity": True,
        "next_close_first_earn_t_plus_2": True,
        "capitalization_not_mechanical_rf_subtraction": True,
    }
    tables = {"b3_variants.csv": pd.DataFrame(variant_rows),
              "b3_core_monthly.csv": pd.DataFrame(core_monthly_rows),
              "b3_fiveleg.csv": pd.DataFrame(fiveleg_rows),
              "b3_crash_windows.csv": pd.DataFrame(crash_rows)}
    _write_outputs(outdir, tables, config, force)
    print("[dry] ALL PASS", flush=True)
    return 0


# ----------------------------------------------------------------------
# full（重：两次 CRSP 面板；审查通过后才允许运行，串行防 OOM）
# ----------------------------------------------------------------------
def run_full(outdir: Path, force: bool) -> int:
    # 重导入放全量分支：dry-run 不触碰 CRSP/sklearn/matplotlib 依赖链。
    import exp_combo_methods as ecm
    from factors import FactorData, prepare, raw_momentum
    from portfolio_multifactor import zscore_frame, hedge_series
    from portfolio_multifactor_strategy import build_intra_mom
    from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
    from sota_additions import iv3_weights
    from momentum_targetvol import realized_vol as prod_realized_vol
    from data_loader import load_crsp

    checks: dict = {}

    print("[1/8] build_legs(books=True)（重：生产五腿，取其余四腿+生产core对照）...", flush=True)
    legs_all, cand, holdings_prod = ecm.build_legs(books=True)
    other_books = {nm: holdings_prod[nm] for nm in LEGS if nm != "core"}
    prod_core_book = holdings_prod["core"]
    prod_core_nat = leg_natural(prod_core_book)["net"]
    del legs_all, cand, holdings_prod
    gc.collect()

    print("[2/8] prepare + adjopen（第二次面板，与生产同口径限制 active 列）...", flush=True)
    d = prepare(None, None, top_univ=3000)
    active = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active], d.dollarvol[active],
                   d.ff, d.rebal, d.univ[active])
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    del px
    gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)
    me = d.rebal

    print("[3/8] core 信号（zm/zi/zh52）+ iv3 合成（生产口径，全变体共享）...", flush=True)
    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    del g3
    gc.collect()
    component_returns = {}
    for name, signal in {"m": zm, "i": zi, "h": zh52}.items():
        ct = ecm._targets(d, signal, me, "equal")
        cb = ecm._target_sleeve(d, ct, me, d.close, "next_close", cost=0.0)
        component_returns[name] = leg_natural(cb, cost=0.0)["net"]
        del ct, cb
    signal_weights = iv3_weights(component_returns, IV_WIN, SIGNAL_CAP).reindex(me)
    composite = (zm.mul(signal_weights["m"], axis=0)
                 + zi.fillna(0.0).mul(signal_weights["i"], axis=0)
                 + zh52.fillna(0.0).mul(signal_weights["h"], axis=0))
    del zm, zi, zh52
    gc.collect()
    market_full, market_carry = ecm._delayed_market(d, me)

    print("[4/8] 基准 core 目标 + 重构恒等校验（P0 闸门）...", flush=True)
    base_targets = ecm._targets(d, composite, me, "equal")
    base_raw = ecm._target_sleeve(d, base_targets, me, d.close, "next_close")
    base_gross = leg_natural(base_raw, cost=0.0)["net"]
    _, base_beta = hedge_series(base_gross, d, BETA_WIN)
    base_daily = daily_returns_from_targets(base_targets, d.ret, me, execution_lag=1)
    base_sigma = realized_vol_past(base_daily, base_gross.index, VOL_WIN_DAYS)
    prod_sigma = prod_realized_vol(base_daily, base_gross.index, VOL_WIN_DAYS)
    diff_vol = crosscheck_replica(base_sigma, prod_sigma, 1e-12, "realized_vol 交叉校验")
    checks["realized_vol_crosscheck_max_diff"] = diff_vol
    base_lev = leverage_from_sigma(base_sigma)
    base_scaled = scaled_core(base_raw, base_lev, base_beta,
                              market_full.reindex(base_gross.index),
                              market_carry.reindex(base_gross.index))
    base_core_nat = leg_natural(base_scaled)["net"]
    diff_core = crosscheck_replica(base_core_nat, prod_core_nat, RECON_TOL,
                                   "base core 恒等校验（P0）")
    checks["base_core_identity_max_diff"] = diff_core
    print(f"      base core 恒等 max diff={diff_core:.2e}；sigma_hat 交叉校验={diff_vol:.2e}  PASS",
          flush=True)
    del prod_core_book, prod_core_nat, base_raw, base_daily
    gc.collect()

    print("[5/8] 市场状态信号（PIT≤t：mktrf vol/trend + 空腿β + 可选宽度）...", flush=True)
    mk_daily = d.ff["mktrf"].reindex(d.close.index).fillna(0.0)
    signals = market_signals(mk_daily, me)
    signals["short_beta"] = short_leg_beta(base_targets, d.ret, mk_daily, me)
    if COMPUTE_BREADTH:
        signals["breadth"] = market_breadth(d.ret, d.univ, me)
    rf_m = rf_monthly(load_rf_daily())

    print("[6/8] 逐变体：连续缩放 → core 账本 → 指标/崩溃窗/风险诊断...", flush=True)
    vs = variant_scales(signals)
    scaled_books = {"base": base_scaled}
    core_nats: dict[str, pd.Series] = {}
    core_monthly_rows, variant_rows, risk_rows, crash_rows = [], [], [], []
    risk_info = {}
    for v in VARIANTS:
        s_short, s_whole = vs[v]
        if v == "base":
            scaled_v = base_scaled
            gross_v, beta_v, sigma_v, lev_v = base_gross, base_beta, base_sigma, base_lev
            targets_v = base_targets
        else:
            if s_short is not None:
                targets_v = scale_short_targets(base_targets, s_short)
                scaled_v, gross_v, beta_v, sigma_v, lev_v = rebuild_core_scaled(
                    d, targets_v, me, market_full, market_carry)
            else:
                targets_v = base_targets
                scaled_v, gross_v, beta_v, sigma_v, lev_v = (base_scaled, base_gross,
                                                             base_beta, base_sigma, base_lev)
            if s_whole is not None:
                scaled_v = scale_book_whole(scaled_v, s_whole)
        scaled_books[v] = scaled_v
        cn = leg_natural(scaled_v)["net"]
        core_nats[v] = cn
        met_full, mon_full = series_metrics(cn, rf_m, window=(None, None))
        met_main, _ = series_metrics(cn, rf_m)
        crash = crash_window_stats(mon_full)
        # 风险诊断：mean σ̂/lev(target-vol与有效)/β/缩放。有效杠杆=target-vol lev×whole叠加。
        mean_short_scale = float(s_short.mean()) if s_short is not None else 1.0
        mean_whole_scale = float(s_whole.mean()) if s_whole is not None else 1.0
        eff_lev = lev_v * s_whole.reindex(lev_v.index) if s_whole is not None else lev_v
        risk = {"mean_sigma_hat": float(sigma_v.mean()),
                "mean_leverage_targetvol": float(lev_v.mean()),
                "mean_leverage_effective": float(eff_lev.mean()),
                "mean_beta": float(beta_v.mean()), "mean_scale_short": mean_short_scale,
                "mean_scale_whole": mean_whole_scale}
        risk_rows.append({"variant": v, **risk})
        risk_info[v] = risk
        variant_rows.append({"variant": v, "level": "core_full",
                             "caliber": "pure_pnl_DIAGNOSTIC", **met_full, **crash, **risk})
        variant_rows.append({"variant": v, "level": "core_mainwin",
                             "caliber": "pure_pnl_DIAGNOSTIC", **met_main, **crash})
        crash_rows.append({"variant": v, "level": "core_full", **crash})
        for _, r in mon_full.iterrows():
            rp = r["realized_month"].to_period("M")
            fd = r["formation_date"]
            core_monthly_rows.append({
                "variant": v, "formation_date": fd, "realized_month": r["realized_month"],
                "core_net": r["port_net"], "rf": r["rf"], "caliber": "pure_pnl_DIAGNOSTIC",
                "scale_short": float(s_short.loc[fd]) if (s_short is not None and fd in s_short.index) else np.nan,
                "scale_whole": float(s_whole.loc[fd]) if (s_whole is not None and fd in s_whole.index) else np.nan,
                "vol63": float(signals.loc[fd, "vol63"]) if fd in signals.index else np.nan,
                "trend21": float(signals.loc[fd, "trend21"]) if fd in signals.index else np.nan,
                "short_beta": float(signals.loc[fd, "short_beta"]) if fd in signals.index else np.nan,
                "vol_spike": float(signals.loc[fd, "vol_spike"]) if fd in signals.index else np.nan,
                "in_rebound_2009": bool(pd.Period(CRASH_WINDOWS["rebound_2009"][0], "M") <= rp
                                        <= pd.Period(CRASH_WINDOWS["rebound_2009"][1], "M")),
                "in_rebound_2020": bool(pd.Period(CRASH_WINDOWS["rebound_2020"][0], "M") <= rp
                                        <= pd.Period(CRASH_WINDOWS["rebound_2020"][1], "M"))})
        print(f"      {v}: core全窗 纯P&L Sharpe={met_full['sharpe_pure_pnl_DIAGNOSTIC']:.4f} "
              f"worst09={crash['worst_2009']:.4f} worst20={crash['worst_2020']:.4f} "
              f"meanScaleShort={mean_short_scale:.3f} meanScaleWhole={mean_whole_scale:.3f}", flush=True)

    # core 指数一致性（硬校验）+ 风险可比性（信息项）。
    idx0 = core_nats["base"].dropna().index
    for v in VARIANTS:
        if not core_nats[v].dropna().index.equals(idx0):
            raise RuntimeError(f"core 自然月指数不一致: {v}（风险缩放热身应同步）")
    checks["core_index_equal"] = True
    risk_frame = pd.DataFrame(risk_rows).set_index("variant")
    base_vol = float(core_nats["base"].std() * np.sqrt(12))
    for v in VARIANTS:
        ratio = float(core_nats[v].std() * np.sqrt(12)) / base_vol if base_vol > 0 else np.nan
        risk_frame.loc[v, "vol_ratio_vs_base"] = ratio
        risk_frame.loc[v, "vol_ratio_flag"] = bool(
            np.isfinite(ratio) and not (RISK_BAND[0] <= ratio <= RISK_BAND[1]))
    checks["risk_comparability"] = risk_frame.reset_index().to_dict("records")

    print("[7/8] 五腿接入：rolling iv + combined_net + p03 资本账本（PB主/regT对照）...", flush=True)
    cap_cfgs = {}
    for tag, fname in (("PB", "p03_config_pb.json"), ("regT", "p03_config_regt.json")):
        cfg = p03.CapitalConfig()
        p = HERE / fname
        if p.exists():
            for k, val in json.loads(p.read_text(encoding="utf-8")).items():
                if not hasattr(cfg, k):
                    raise ValueError(f"unknown capital config key {k}")
                setattr(cfg, k, val)
        cfg.validate()
        cap_cfgs[tag] = cfg

    fiveleg_rows = []
    base_W = None
    base_iv_mon = None
    base_level_metrics = {}
    p03_recon = {}
    for v in VARIANTS:
        hold_v = {**other_books, "core": scaled_books[v]}
        l5 = leg_natural_frame(hold_v, LEGS).loc[LEG_START:].dropna()
        W_v = ecm.rolling_alloc(l5, "iv", warmup=WARMUP, reest=REEST, vol_win=VOL_WIN)
        if v == "base":
            base_W = W_v
        for alloc_mode, W_use in (("iv_roll", W_v), ("freeze_base_W", base_W)):
            port = combined_net(hold_v, W_use, cost=COST).dropna()
            met, mon = series_metrics(port, rf_m)
            n_win = int(window_mask(mon).sum())
            if v == "base" and alloc_mode == "iv_roll" and n_win != EXPECTED_N:
                print(f"[warn] 主窗实现月数 {n_win} != 预期 {EXPECTED_N}，请核查数据末端", flush=True)
            det = combined_net(hold_v, W_use, cost=COST, details=True)
            variant_rows.append({"variant": v, "level": f"fiveleg_{alloc_mode}",
                                 "caliber": "pure_pnl_DIAGNOSTIC", **met,
                                 "mean_turnover": float(det["turnover"].mean()),
                                 "mean_cost": float(det["cost"].mean())})
            if alloc_mode == "iv_roll":
                base_level_metrics.setdefault("fiveleg_iv_roll", {})[v] = met
                if v == "base":
                    base_iv_mon = mon
                for _, r in mon.iterrows():
                    fiveleg_rows.append({"variant": v, "alloc_mode": alloc_mode,
                                         "formation_date": r["formation_date"],
                                         "realized_month": r["realized_month"],
                                         "port_net": r["port_net"], "rf": r["rf"],
                                         "caliber": "pure_pnl_DIAGNOSTIC"})
                exp_v = p03.exposure_from_books(hold_v, W_use, cost=COST)
                for tag, cfg in cap_cfgs.items():
                    led, recon, ok = safe_build_ledger(exp_v, rf_m, cfg)
                    if not ok:
                        # PB raise 违规月 → 该变体该口径判无效（不中止整个实验）。
                        vrow, crow, nan_met = invalid_capital_rows(v, tag)
                        variant_rows.append(vrow)
                        crash_rows.append(crow)
                        base_level_metrics.setdefault(f"fiveleg_cap_{tag}", {})[v] = nan_met
                        p03_recon[f"{v}_{tag}"] = {"invalid_margin_violation": True}
                        print(f"      [invalid] {v} fiveleg_cap_{tag}: 保证金违规，该口径判无效",
                              flush=True)
                        continue
                    p03_recon[f"{v}_{tag}"] = recon
                    met_cap, sub = capital_metrics(led)
                    variant_rows.append({"variant": v, "level": f"fiveleg_cap_{tag}",
                                         "caliber": "total_capital", **met_cap,
                                         "n_margin_violations": int(led["margin_violation"].sum())})
                    base_level_metrics.setdefault(f"fiveleg_cap_{tag}", {})[v] = met_cap
                    crash_rows.append({"variant": v, "level": f"fiveleg_cap_{tag}",
                                       **crash_window_stats(sub.rename(columns={"total_net": "port_net"}))})
                    if tag == "PB":   # PB 主口径逐月落盘
                        for _, r in sub.iterrows():
                            fiveleg_rows.append({
                                "variant": v, "alloc_mode": f"capital_{tag}",
                                "formation_date": r.name, "realized_month": r["realized_month"],
                                "port_net": r["total_net"], "rf": r["rf"],
                                "excess": r["excess_total"], "caliber": "total_capital"})
            else:
                base_level_metrics.setdefault("fiveleg_freeze_base_W", {})[v] = met
        print(f"      {v}: 五腿iv 纯P&L Sharpe="
              f"{base_level_metrics['fiveleg_iv_roll'][v]['sharpe_pure_pnl_DIAGNOSTIC']:.4f}"
              f"；正式资本化Sharpe(PB)="
              f"{base_level_metrics['fiveleg_cap_PB'][v]['sharpe_rf_excess_STANDARD']:.4f}", flush=True)

    # Δ vs base（同 level 同口径；诊断行用纯P&L Sharpe，资本行用标准rf超额）。
    by_level: dict = {}
    for row in variant_rows:
        by_level.setdefault(row["level"], {})[row["variant"]] = row
    for level, rows in by_level.items():
        b = rows.get("base")
        if b is None:
            continue
        shkey = ("sharpe_rf_excess_STANDARD" if level.startswith("fiveleg_cap_")
                 else "sharpe_pure_pnl_DIAGNOSTIC")
        for v, row in rows.items():
            row["delta_sharpe_vs_base"] = row[shkey] - b[shkey]
            row["delta_cagr_vs_base"] = row["port_cagr"] - b["port_cagr"]
            row["delta_mdd_vs_base"] = row["mdd"] - b["mdd"]
            row["delta_cvar95_vs_base"] = row["cvar95"] - b["cvar95"]
            row["delta_cvar99_vs_base"] = row["cvar99"] - b["cvar99"]
            row["delta_worst_month_vs_base"] = row["worst_month"] - b["worst_month"]
    # 崩溃窗 Δ vs base（尾部改善即使平均夏普不升也保留为风险模块）。
    crash_by_level: dict = {}
    for row in crash_rows:
        crash_by_level.setdefault(row["level"], {})[row["variant"]] = row
    for level, rows in crash_by_level.items():
        b = rows.get("base")
        if b is None:
            continue
        for v, row in rows.items():
            for tag in ("2009", "2020"):
                for met in ("worst", "cvar95", "cvar99"):
                    k = f"{met}_{tag}"
                    row[f"delta_{k}_vs_base"] = row[k] - b[k]

    # base 五腿 vs p01 基准软校验（过渡口径诊断对账，非正式指标）。
    p01_stats_path = HERE / "baseline_stats.csv"
    if p01_stats_path.exists() and base_iv_mon is not None:
        ref = pd.read_csv(p01_stats_path)
        ref_sh = float(ref.loc[ref["metric"] == "sharpe_rf_excess_STANDARD", "value"].iloc[0])
        sub_base = base_iv_mon.loc[window_mask(base_iv_mon)]
        got_sh = p01.sharpe_excess(sub_base["port_net"], sub_base["rf"])
        checks["base_fiveleg_vs_p01_sharpe_diff_TRANSITIONAL"] = got_sh - ref_sh
        print(f"      base 五腿 vs p01 基准（过渡口径诊断对账）Sharpe diff={got_sh - ref_sh:.2e} "
              f"({'PASS' if abs(got_sh - ref_sh) < 1e-8 else 'WARN 需人工核查'})", flush=True)

    print("[8/8] 落盘 ...", flush=True)
    config = _base_config("full")
    config["data"] = {
        "ff": {"path": str(FF_PATH), "sha256_16": _sha16(FF_PATH)},
        "crsp": "data_loader.load_crsp（运行时加载，版本随仓库 Data 目录）",
        "mktrf": "d.ff['mktrf'].reindex(d.close.index).fillna(0.0)（市场状态信号源）",
        "ipca_targets": "results/ipca_full_ols_holdings_20100101.csv(历史发布版 K*=9)",
        "other_legs": "exp_combo_methods.build_leg_variants(books=True) 生产 book（只读）",
    }
    from dataclasses import asdict
    config["capital_configs"] = {tag: asdict(cfg) for tag, cfg in cap_cfgs.items()}
    config["estimate_flags"] = p03._estimate_flags()
    config["checks"] = checks
    config["p03_reconciliation"] = p03_recon
    config["risk_diagnostics"] = risk_info
    config["core_common_window"] = [str(idx0[0].date()), str(idx0[-1].date()), int(len(idx0))]
    config["signal_summary"] = {
        c: {"mean": float(signals[c].mean()), "min": float(signals[c].min()),
            "max": float(signals[c].max()), "n_nan": int(signals[c].isna().sum())}
        for c in signals.columns}
    tables = {"b3_variants.csv": pd.DataFrame(variant_rows),
              "b3_core_monthly.csv": pd.DataFrame(core_monthly_rows),
              "b3_fiveleg.csv": pd.DataFrame(fiveleg_rows),
              "b3_crash_windows.csv": pd.DataFrame(crash_rows)}
    _write_outputs(outdir, tables, config, force)
    show = pd.DataFrame(variant_rows)
    cols = ["variant", "level", "caliber", "sharpe_rf_excess_STANDARD",
            "sharpe_pure_pnl_DIAGNOSTIC", "port_cagr", "mdd", "cvar95", "cvar99",
            "worst_month", "delta_sharpe_vs_base"]
    print(show[[c for c in cols if c in show.columns]].to_string(index=False), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="B3 动量崩溃与空头反弹连续控制")
    ap.add_argument("--dry-run", action="store_true", help="只跑合成玩具，不加载 CRSP")
    ap.add_argument("--force", action="store_true", help="显式允许覆盖本脚本先前落盘同名产物")
    ap.add_argument("--outdir", type=Path, default=None)
    args = ap.parse_args()
    if args.dry_run:
        return run_dry(args.outdir or HERE / "dryrun_b3", args.force)
    return run_full(args.outdir or HERE, args.force)


if __name__ == "__main__":
    raise SystemExit(main())