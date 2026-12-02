# -*- coding: utf-8 -*-
"""RP-2 MAX/IVOL 空头侧筛（第三批新alpha，彩票偏好机制；trial_registry.csv RP-2，
预注册 PRE_REGISTRATION.md §4 第三批「核心过滤」家族）。

背景（只读核实 HEAD 7563246）
----------------------------
- Bali-Cakici-Whitelaw (2011) MAX 效应：高 MAX（过去月最大日收益，彩票属性）股票
  跑输低 MAX 约 1.03%/月；投资者彩票偏好推高其价格。Ang-Hodrick-Xing-Zhang (2006)
  高特质波动（IVOL）异象同向。core 空头端若含高 MAX/高 IVOL 股，反弹期可能被
  彩票股暴力反弹损伤（动量崩溃的微观机制之一）。
- 假设：core 空头剔除高 MAX/高 IVOL 股 → 改善空头 alpha / 降低崩溃尾部。
  与 B4 质量过滤互补（B4=盈利质量机制，RP-2=彩票偏好/特质波动机制）。
- 生产 core = zm(12-1动量)+zi(日内动量)+zh52(52周高) iv3 逆波动合成
  （exp_combo_methods.build_leg_variants，rolling36/cap0.60），等权十分位多空，
  形成日收盘信号 → 次一交易日收盘成交（target_book next_close），
  再经 target-vol(12%, cap1.5, 126日) 缩放 + rolling36 β 期货对冲（scaled_core）。
- 本实验**只改 core 空头端选股**，多头不变、不加新腿、不改信号权重、不改成交时点，
  保持总风险可比（同一 target-vol/β 对冲机制 + 逐侧 $1 名义），隔离选股效应。

变体（全部只动 core 空头端；中段不持仓，与生产一致）
--------------------------------------------------
- base        ：生产 composite 十分位（对照，无筛）。
- max_q70/80/90 ：(a) MAX 筛——空头剔除 q_MAX>=0.70/0.80/0.90 股。
- ivol_q70/80/90：(b) IVOL 筛——空头剔除 q_IVOL>=0.70/0.80/0.90 股。
- joint_q70/80/90：(c) 联合筛——q_MAX>=q 或 q_IVOL>=q（OR，同阈值）即剔除。
- max5_q80    ：定义稳健性诊断——MAX 用生产 characteristics_alpha3.max_ret
                （21日 top5 日收益均值，BCW 原文 MAX5 定义）替代 MAX1。

筛逻辑（与 B4 的「顺延补足」不同，按任务规格「筛后剩余股重新归一」）
----------------------------------------------------------------
- 空头候选 = 生产 base 空头十分位名单（多头恒等不动）。
- 剔除坏 MAX/IVOL 股后，**剩余股等权重新归一到 -$1 名义**（名数减少 → 集中度
  上升，如实上报 n_short/有效名数）；不向 composite 次差端顺延补名。
- 零存活 → 回退 base 空头端（fallback 计数上报）。
- 缺失信号（NaN/不在 universe）= 保留（防覆盖偏差，与 B4 过滤变体同约定）。
- 分位 = 当月**全 universe** 截面 rank(pct=True)（非空头十分位内部排名），
  与 B4 quality_percentiles 同约定。

MAX / IVOL 信号（PIT ≤ t，形成日收盘可得）
----------------------------------------
- MAX1（主定义，任务规格）：过去 21 个交易日（含形成日 t）日总收益的最大值，
  rolling(21, min_periods=15).max()，仅 ≤t 数据；非 NaN 观测 <15 → NaN。
  注意：生产 characteristics_alpha3.max_ret 是 **top5 均值（MAX5）**，两者不同；
  本实验主用 MAX1，另设 max5_q80 诊断变体直接复用生产 MAX5 帧（定义需裁决）。
- IVOL：生产 characteristics_alpha3.idio_vol（21日 FF3 残差 std，
  Ang-Hodrick-Xing-Zhang 2006，min_obs=15），直接复用生产帧，不另实现。
- 全量硬校验：universe 内 MAX1 >= MAX5（单最大 >= top5 均值，数学恒等式）。

总风险控制（隔离选股效应，非风险效应）
------------------------------------
- 每侧名义恒 $1（等权），与生产 decile_target 同；筛只换名/减名不换名义。
- iv3 信号权重用**基准**成分收益计算一次，全变体共享（筛不改信号权重）。
- 与生产完全相同的 target-vol 缩放（σ̂=过去126日已实现波动，lev=min(0.12/σ̂,1.5)，
  仅≤t 数据）+ rolling36 past-only β 期货对冲 → 各变体 core 波动/β 与基准可比。
- 诊断：core 年化波动比、平均 lev/σ̂/β/空头名数逐变体上报；波动比超出
  [0.80,1.25] 标记（信息项，不自动否决；风险可比性需审查者裁决）。

崩溃 / CVaR 检查
---------------
- 反弹窗（实现月）：2009-03..2009-12、2020-04..2020-12。逐变体 core 最差月、
  CVaR95/99（全样本 + 反弹窗）是否改善（高 MAX 空头反弹风险）。
  core 历史不覆盖的窗 → NaN 如实标注。

五腿接入（只读生产账本）
-----------------------
- 筛后 core 替换原 core，其余四腿（small/wq40Q/neissQ/ipca）直接取
  ecm.build_legs(books=True)（=build_leg_variants([("equal",1000)], books=True)）
  的生产 book；rolling iv(60/6/36) 重估权重 → combined_net → p01 实现月 rf
  超额口径；再过 p03 总资本账本（regT/PB 两配置，沿用 p03_config_*.json，
  ESTIMATE 费率标注）。
- 对照：base 变体五腿应复现 p01 基准（软校验）；重构 base core 与生产 core
  自然月 net 逐位一致（硬校验 <1e-10，P0 闸门）。
- 另报 freeze_base_W 诊断（冻结基准 iv 权重路径）：隔离选股效应 vs 配比反馈。

收益语义（P1-1 修复，2026-12-02 审计；AGENT.md 统一口径，禁混用）
----------------------------------------
- 腿/combined_net = 纯多空 P&L（自然月、形成月标签、含10bp费、carry归下月、
  未含现金利息）。**原始P&L行（core_*/fiveleg_iv_roll/freeze_base_W）只报
  纯P&L诊断 Sharpe（√12·mean/std，不减rf），不得标 sharpe_rf_excess_STANDARD。**
- 正式 rf 超额指标仅 fiveleg_cap_regT/PB 行：p03 层 total_net = ls_net +
  现金/proceeds/保证金利息 − 融资/违规缺口利差/借券/不可借/基差展期；
  rf 入账一次后再减实现月 rf；标准夏普=√12·mean(e)/std(e,ddof=1)。

用法
----
    py -3.14 -B results/fiveleg_improvement_20261201/rp2_max_screen.py --dry-run
        合成玩具（8股×手算 MAX 筛/归一 + 玩具账本），不加载 CRSP。
    py -3.14 -B results/fiveleg_improvement_20261201/rp2_max_screen.py
        全量（重：两次 CRSP 面板 + alpha3 特征，审查通过后才允许运行，串行防 OOM）。

输出（全量写本目录；dry-run 写 dryrun_rp2/，不覆盖正式产物）：
    rp2_variants.csv / rp2_core_monthly.csv / rp2_fiveleg.csv / rp2_config.json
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
# 不触发 CRSP/sklearn/matplotlib 加载。重导入全部放 run_full 分支。
from holdings_ledger import Month, combined_net, scaled_core, target_book  # noqa: E402
import p01_baseline as p01  # noqa: E402
from p01_baseline import (  # noqa: E402
    align_realized, cvar, load_rf_daily, rf_monthly, stats_block,
)
import p03_capital_ledger as p03  # noqa: E402
from fiveleg_variant_utils import (  # noqa: E402
    decile_target as weighted_decile_target, daily_returns_from_targets,
)

VERSION = "rp2-max-screen-v1"
COST = 0.0010                        # flat 10bp，与生产 C10/p01 一致
LEGS = ["core", "small", "wq40Q", "neissQ", "ipca"]
WARMUP, REEST, VOL_WIN = 60, 6, 36   # rolling_alloc("iv") 生产默认
LEG_START = "2010-01-01"
WIN_START, WIN_END = "2015-02-01", "2025-12-31"   # 实现月主窗（131月，与 p01 同）
EXPECTED_N = 131
FF_PATH = ROOT / "Data" / "ff_factors_daily.parquet"
RECON_TOL = 1e-10
FUTURE_KEY = "index_future"

# --- MAX 信号参数（NEEDS_ADJUDICATION，见 config）---
MAX_WIN, MAX_MIN_OBS = 21, 15        # 过去21日（含t）最大日收益；<15个非NaN观测→NaN
                                     # （min_obs 与生产 alpha3 21日窗约定一致）

# --- 筛分位阈值（预注册粗网格，未扫参；NEEDS_ADJUDICATION）---
THRESHOLDS = (0.70, 0.80, 0.90)
VARIANTS = ("base",
            "max_q70", "max_q80", "max_q90",
            "ivol_q70", "ivol_q80", "ivol_q90",
            "joint_q70", "joint_q80", "joint_q90",
            "max5_q80")
AXES = {"max": ("max",), "ivol": ("ivol",),
        "joint": ("max", "ivol"), "max5": ("max5",)}

# --- 风险控制（与生产 args 完全一致）---
VOL_TARGET, VOL_CAP, VOL_WIN_DAYS = 0.12, 1.5, 126
BETA_WIN = 36
IV_WIN, SIGNAL_CAP = 36, 0.60      # iv3_weights 生产参数
RISK_BAND = (0.80, 1.25)           # 波动比信息项标记带（不自动否决）

# --- 反弹崩溃窗（实现月）---
CRASH_WINDOWS = {"rebound_2009": ("2009-03", "2009-12"),
                 "rebound_2020": ("2020-04", "2020-12")}

# 正式（资本化）指标键：仅 fiveleg_cap_regT/PB 行使用（P03 total_net−实现月rf）。
METRIC_KEYS = ["n_months", "port_cagr", "rf_cagr", "cagr_diff", "geo_excess_cagr",
               "sharpe_rf_excess_STANDARD", "vol_annual", "mdd", "cvar95", "cvar99",
               "worst_month"]
# 纯P&L诊断指标键（P1-1）：core_*/fiveleg_iv_roll/freeze_base_W 行使用，**不减rf**，
# 不得出现 sharpe_rf_excess_STANDARD 标签。
PURE_METRIC_KEYS = ["n_months", "port_cagr", "vol_annual", "mdd", "cvar95", "cvar99",
                    "worst_month", "sharpe_pure_pnl_DIAGNOSTIC"]


# ----------------------------------------------------------------------
# MAX 信号（纯函数，PIT：rolling 窗止于形成日 t，含 t）
# ----------------------------------------------------------------------
def max_ret_signal(daily_ret: pd.DataFrame, rebal, window: int = MAX_WIN,
                   min_obs: int = MAX_MIN_OBS) -> pd.DataFrame:
    """过去 window 个交易日（含 t）日收益最大值（MAX1），rebal×permno。

    rolling(window, min_periods=min_obs).max()：t 行只用 ≤t 数据（无前视）；
    非 NaN 观测不足 min_obs → NaN。与生产 alpha3 21日窗切片 [i-20, i] 同窗。
    """
    if window < 1 or not (1 <= min_obs <= window):
        raise ValueError("require window>=1 and 1<=min_obs<=window")
    roll = daily_ret.rolling(window, min_periods=min_obs).max()
    return roll.reindex(pd.DatetimeIndex(rebal))


def variant_spec(variant: str) -> tuple[tuple, float | None]:
    """变体名 → (筛轴 tuple, 分位阈值)。base → ((), None)。"""
    if variant == "base":
        return (), None
    parts = variant.split("_q")
    if len(parts) != 2 or parts[0] not in AXES:
        raise ValueError(f"unknown variant {variant}")
    try:
        thr = int(parts[1]) / 100.0
    except ValueError:
        raise ValueError(f"unknown variant {variant}")
    if not (0.0 < thr < 1.0):
        raise ValueError(f"threshold out of (0,1): {variant}")
    return AXES[parts[0]], thr


# ----------------------------------------------------------------------
# 分位（纯函数，当月全 universe 截面；PIT 帧由调用方保证）
# ----------------------------------------------------------------------
def screen_percentiles(sigs: dict, eligible) -> dict:
    """universe 内截面百分位 rank(pct=True)。缺失/不在 universe → NaN。

    sigs: {"max": Series, "ivol": Series, "max5": Series}（只含本变体所需轴）。
    缺失不插补（防覆盖偏差）；筛对缺失=保留（见 screen_variant_target）。
    """
    eligible = pd.Series(eligible).astype(bool)
    q = {}
    for nm, s in sigs.items():
        v = pd.Series(s, dtype=float)
        e = eligible.reindex(v.index).fillna(False).astype(bool)
        v = v.where(e & np.isfinite(v))
        q[nm] = v.rank(pct=True)
    return q


# ----------------------------------------------------------------------
# 空头筛选股（纯函数，只改空头端；手算可验证）
# ----------------------------------------------------------------------
def screen_variant_target(composite, eligible, columns, variant, n_long, n_short,
                          q_pct=None, base_names=None):
    """MAX/IVOL 空头筛 core 目标权重（每侧名义 $1，等权）。返回 (target, info)。

    tie-break（P2-3 修复）：与生产 decile_target 的 ascending-rank+qcut 完全一致。
    best_first = asc[::-1]；旧 descending rank(method="first") 在并列边界会反转
    列序、与生产 qcut 选到不同股票，已废弃。base_names 提供时（build_variant_targets
    传入生产 base target 两端名单），base 多/空名单**直接复用生产名单**，
    绝对保证"只改空头、多头与生产逐位一致"。
    - base   : 生产 base 两端（或 asc 全序头/尾 n 名，与 qcut 恒等）。
    - 筛变体 : 空头候选=base 空头名单；剔除 q_axis>=thr（joint=OR；缺失=保留）；
               剩余股等权归一 -$1（名数减少，集中度上升如实上报）；
               零存活 → 回退 base 空头（short_fallback 计数）。多头恒等不动。
    """
    axes, thr = variant_spec(variant)
    columns = pd.Index(columns)
    score = pd.Series(composite, index=columns, dtype=float)
    elig = pd.Series(eligible, index=columns).fillna(False).astype(bool)
    score = score[elig & np.isfinite(score)]
    info = {"variant": variant, "n_long": 0, "n_short": 0, "n_short_base": 0,
            "n_dropped": 0, "short_fallback": False}
    if n_long <= 0 or n_short <= 0 or len(score) < n_long + n_short:
        return pd.Series(dtype=float), info
    # 与生产 qcut(rank(method="first", ascending=True)) 同 tie-break 的全序（P2-3）。
    asc = list(score.rank(method="first", ascending=True).sort_values().index)
    best_first = asc[::-1]
    if base_names is not None:
        base_long, base_short = list(base_names[0]), list(base_names[1])
        if len(base_long) != n_long or len(base_short) != n_short:
            raise ValueError("base_names counts must match n_long/n_short")
    else:
        base_long, base_short = best_first[:n_long], asc[:n_short]
    info["n_short_base"] = n_short

    if variant == "base":
        longs, shorts = base_long, base_short
    else:
        if q_pct is None:
            raise ValueError(f"{variant} requires screen percentiles")
        bad = pd.Series(False, index=columns)
        for ax in axes:
            if ax not in q_pct:
                raise ValueError(f"{variant} missing percentile axis {ax}")
            s = pd.Series(q_pct[ax], index=columns, dtype=float)
            bad |= (s >= thr).fillna(False)     # 缺失=保留（防覆盖偏差）
        surv = [k for k in base_short if not bool(bad.get(k, False))]
        if surv:
            shorts = surv
        else:
            shorts = base_short                 # 零存活回退 base 端
            info["short_fallback"] = True
        longs = base_long
        info["n_dropped"] = n_short - len(surv)

    if not longs or not shorts:
        return pd.Series(dtype=float), info
    w = pd.concat([pd.Series(1.0 / len(longs), index=longs),
                   pd.Series(-1.0 / len(shorts), index=shorts)])
    info["n_long"], info["n_short"] = len(longs), len(shorts)
    return w, info


def build_variant_targets(d, composite, sigs, variant, base_targets):
    """全量逐月：base 名数与两端名单取自生产 decile 目标（P2-3：直接复用生产
    base target 多/空名单，消除 descending vs ascending qcut 并列分歧，
    绝对保证"只改空头、多头不变"）。

    sigs = {"max": frame, "ivol": frame, "max5": frame}（rebal×permno，PIT，
    已 universe 掩码）。返回 (targets dict, 逐月 info DataFrame)。
    base 直接复用生产目标（恒等）。
    """
    axes, _ = variant_spec(variant)
    targets, recs = {}, []
    for t in d.rebal:
        bt = base_targets.get(t)
        if bt is None or len(bt) == 0:
            continue
        if variant == "base":
            targets[t] = bt
            recs.append({"date": t, "variant": variant,
                         "n_long": int((bt > 0).sum()), "n_short": int((bt < 0).sum()),
                         "n_short_base": int((bt < 0).sum()), "n_dropped": 0,
                         "short_fallback": False})
            continue
        n_long, n_short = int((bt > 0).sum()), int((bt < 0).sum())
        base_names = (list(bt[bt > 0].index), list(bt[bt < 0].index))
        elig = d.univ.loc[t]
        q_pct = screen_percentiles({a: sigs[a].loc[t] for a in axes}, elig)
        tgt, info = screen_variant_target(composite.loc[t], elig, d.close.columns,
                                          variant, n_long, n_short, q_pct=q_pct,
                                          base_names=base_names)
        if len(tgt):
            targets[t] = tgt
        recs.append({"date": t, **info})
    return targets, pd.DataFrame(recs)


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


# ----------------------------------------------------------------------
# 口径 / 窗口 / 指标
# ----------------------------------------------------------------------
def window_mask(monthly: pd.DataFrame, start=WIN_START, end=WIN_END) -> pd.Series:
    """实现月窗掩码（Period 比较，避免纳秒末边界剔末月，与 p01/p04 同）。"""
    rp = monthly["realized_month"].dt.to_period("M")
    m = pd.Series(True, index=monthly.index)
    if start is not None:
        m &= rp >= pd.Period(str(start)[:7], "M")
    if end is not None:
        m &= rp <= pd.Period(str(end)[:7], "M")
    return m


def series_metrics(net: pd.Series, rf_m: pd.Series,
                   window=(WIN_START, WIN_END)) -> tuple[dict, pd.DataFrame]:
    """纯多空 P&L（形成月标签）→ **纯P&L诊断指标**（P1-1：不减 rf）。

    返回 (诊断 metrics, monthly 帧)。sharpe_pure_pnl_DIAGNOSTIC =
    √12·mean(net)/std(net,ddof=1)；不报任何 rf 相对指标。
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
    """P03 资本账本帧 → 正式 rf 超额指标块（total_net−实现月rf，P1-1）。"""
    sub = led.loc[window_mask(led, *window)]
    if len(sub) < 3:
        return {k: np.nan for k in METRIC_KEYS} | {"n_months": int(len(sub))}, sub
    sm = {r["metric"]: r["value"] for r in stats_block(sub["total_net"], sub["rf"], "x")}
    return {k: sm[k] for k in METRIC_KEYS}, sub


def crosscheck_replica(replica: pd.Series, prod: pd.Series, tol: float,
                       label: str) -> float:
    """run_full 闸门（P1-2/P2-1 加固，入口级可测）：完整索引相等 + NaN位置相等
    + 非空共同有限样本 + 有限最大差 < tol。热身 NaN 属设计内，不得阻断；
    空交集/全NaN/NaN位置错位必须报错（旧 max(skipna=False) 会必然阻断或空真）。"""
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
    """反弹窗（实现月）最差月/CVaR95/均值/月数。不覆盖 → NaN（如实标注）。"""
    out = {}
    for nm, (s, e) in CRASH_WINDOWS.items():
        sub = monthly.loc[window_mask(monthly, s, e)]
        tag = nm.replace("rebound_", "")
        if len(sub) == 0:
            out.update({f"worst_{tag}": np.nan, f"cvar95_{tag}": np.nan,
                        f"mean_{tag}": np.nan, f"n_{tag}": 0})
            continue
        r = sub["port_net"]
        out.update({f"worst_{tag}": float(r.min()),
                    f"cvar95_{tag}": cvar(r, 0.05),
                    f"mean_{tag}": float(r.mean()),
                    f"n_{tag}": int(len(r))})
    return out


# ----------------------------------------------------------------------
# 合成玩具（dry-run / 单元测试共用；手算封闭形式，不加载 CRSP）
# ----------------------------------------------------------------------
TOY_NAMES = list("abcdefgh")
TOY_DATES = pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31"])

# 手算设计值（升序分位 = rank/8）：
# MAX1: a .02, c .03, e .04, g .05, b .15, d .20, f .25, h .30
#   → q_MAX: a .125, c .25, e .375, g .5, b .625, d .75, f .875, h 1.0
# IVOL: h .02, e .03, c .04, a .05, d .06, b .07, g .08, f .09
#   → q_IVOL: h .125, e .25, c .375, a .5, d .625, b .75, g .875, f 1.0
# MAX5 = MAX1/5（玩具日面板非尖峰日全 0 → top5 均值 = 尖峰/5，分位同 MAX1）
TOY_MAX1 = {"a": .02, "b": .15, "c": .03, "d": .20, "e": .04, "f": .25, "g": .05, "h": .30}
TOY_IVOL = {"a": .05, "b": .07, "c": .04, "d": .06, "e": .03, "f": .09, "g": .08, "h": .02}
TOY_COMP = {"a": 8., "b": 7., "c": 6., "d": 5., "e": 4., "f": 3., "g": 2., "h": 1.}


def toy_signal_panel() -> dict:
    """8股×3月信号面板（数值设计为手算封闭形式，见 toy_hand_targets）。"""
    out = {}
    for nm, vals in (("composite", TOY_COMP), ("max", TOY_MAX1), ("ivol", TOY_IVOL),
                     ("max5", {k: v / 5.0 for k, v in TOY_MAX1.items()})):
        out[nm] = pd.DataFrame([vals] * len(TOY_DATES), index=TOY_DATES,
                               columns=TOY_NAMES, dtype=float)
    return out


def toy_daily_returns() -> pd.DataFrame:
    """21 个交易日（止于 2015-01-30）日收益：非尖峰日全 0，第 11 天尖峰=MAX1。

    → max_ret_signal 在末日 = 尖峰值（手算）；top5 均值 = 尖峰/5（其余取 0）。
    """
    days = pd.bdate_range(end="2015-01-30", periods=21)
    df = pd.DataFrame(0.0, index=days, columns=TOY_NAMES)
    for k, v in TOY_MAX1.items():
        df.iloc[10, df.columns.get_loc(k)] = v
    return df


def toy_q_pct(t: pd.Timestamp | None = None, panel: dict | None = None) -> dict:
    panel = toy_signal_panel() if panel is None else panel
    t = TOY_DATES[0] if t is None else t
    elig = pd.Series(True, index=TOY_NAMES)
    return screen_percentiles({a: panel[a].loc[t] for a in ("max", "ivol", "max5")},
                              elig)


def toy_hand_targets() -> dict:
    """手算 t1 各变体多/空名单（base 多{a,b} 空{h,g}；composite a>b>...>h）。

    max_q70/80/90 : 坏空头 q_MAX>=thr：h(1.0) 恒坏；g(.5) 恒保留 ⇒ 空{g}(-1.0)。
    ivol_q70/80   : q_IVOL>=.7/.8 含 g(.875)；h(.125) 保留 ⇒ 空{h}(-1.0)。
    ivol_q90      : 坏={f}(1.0)，不在空头 ⇒ 空{h,g}（合法 no-op，=base）。
    joint_q70/80  : h 坏(MAX) 且 g 坏(IVOL) ⇒ 零存活 → 回退 base 空{h,g}（flag）。
    joint_q90     : 坏={h}(MAX 1.0)∪{f}(IVOL 1.0)；g 保留 ⇒ 空{g}(-1.0)。
    max5_q80      : q_MAX5=q_MAX（单调变换）⇒ 空{g}(-1.0)。
    多头全部 = {a:.5, b:.5}（恒等不动）。
    """
    long = {"a": .5, "b": .5}
    base_short = {"g": -.5, "h": -.5}
    return {
        "base": (long, base_short),
        "max_q70": (long, {"g": -1.0}),
        "max_q80": (long, {"g": -1.0}),
        "max_q90": (long, {"g": -1.0}),
        "ivol_q70": (long, {"h": -1.0}),
        "ivol_q80": (long, {"h": -1.0}),
        "ivol_q90": (long, base_short),
        "joint_q70": (long, base_short),
        "joint_q80": (long, base_short),
        "joint_q90": (long, {"g": -1.0}),
        "max5_q80": (long, {"g": -1.0}),
    }


def toy_hand_fallback() -> dict:
    return {v: (v in ("joint_q70", "joint_q80")) for v in VARIANTS}


def toy_variant_targets(t: pd.Timestamp | None = None) -> dict:
    """玩具逐变体目标（默认 t1）。"""
    panel = toy_signal_panel()
    t = TOY_DATES[0] if t is None else t
    elig = pd.Series(True, index=TOY_NAMES)
    q = toy_q_pct(t, panel)
    out = {}
    for v in VARIANTS:
        tgt, _ = screen_variant_target(panel["composite"].loc[t], elig, TOY_NAMES,
                                       v, 2, 2, q_pct=q)
        out[v] = tgt
    return out


def toy_name_returns() -> pd.DataFrame:
    """玩具逐股月收益（3形成月；t2 设计为反弹月：空头亏损，高MAX h 反弹最猛）。"""
    r1 = {"a": .04, "b": .02, "c": .03, "d": -.01, "e": .01, "f": -.02, "g": -.03, "h": -.05}
    r2 = {"a": -.02, "b": .01, "c": -.01, "d": .02, "e": -.03, "f": .03, "g": .04, "h": .06}
    return pd.DataFrame([r1, r2, r1], index=TOY_DATES, columns=TOY_NAMES, dtype=float)


def toy_core_books() -> dict:
    """逐变体玩具 core book（lev=1/β=0/无carry/无费 → gross=Σ target·r，手算）。

    t1 gross 手算（多头 .5(.04+.02)=.03）：
    base/joint_q70/joint_q80/ivol_q90 = .03 + (-.5)(-.03-.05) = .07；
    max_q*/joint_q90/max5_q80（空{g} -1）= .03 + .03 = .06；
    ivol_q70/80（空{h} -1）= .03 + .05 = .08。
    t2 反弹月：base = -.005 - .05 = -.055；max 筛（空g）= -.005 - .04 = -.045
    （剔除高MAX h 后反弹损失减轻）；ivol_q70/80（空h）= -.005 - .06 = -.065。
    """
    targets = toy_variant_targets()
    rets = toy_name_returns()
    books = {}
    for v, tgt in targets.items():
        book = {}
        for t in TOY_DATES:
            r = rets.loc[t].reindex(tgt.index).fillna(0.0)
            gross = float(tgt @ r)
            book[t] = Month(gross, tgt.copy(), tgt * (1.0 + r),
                            0.0, 0.0, 0.0, "close")
        books[v] = book
    return books


def toy_hand_core_gross_t1() -> dict:
    return {"base": 0.07, "max_q70": 0.06, "max_q80": 0.06, "max_q90": 0.06,
            "ivol_q70": 0.08, "ivol_q80": 0.08, "ivol_q90": 0.07,
            "joint_q70": 0.07, "joint_q80": 0.07, "joint_q90": 0.06,
            "max5_q80": 0.06}


def toy_other_book() -> dict:
    """玩具第二腿 B（open 时钟，纯多 z）：t1 .01 / t2 -.01 / t3 .01。"""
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
    最差实现月 2009-03 = -0.08（反弹崩溃），落在 rebound_2009 窗内。"""
    idx = pd.to_datetime(["2009-01-30", "2009-02-27", "2009-03-31",
                          "2009-04-30", "2009-05-29", "2009-06-30"])
    net = pd.Series([-0.02, -0.08, -0.05, 0.01, 0.02, 0.01], index=idx)
    rf_m = pd.Series([0.001] * 9, index=pd.period_range("2009-01", periods=9, freq="M"))
    return align_realized(net, rf_m)


def toy_scaled_core_hand() -> dict:
    """手算 scaled_core：Month gross=.02 target{a:.5,b:-.5} carry=.001，
    lev=1.2 β=0.4 market=.01 market_carry=.002 →
    gross'=1.2·.02 + (-.48)·.01 = .0192；carry'=1.2·.001 + (-.48)·.002 = .00024；
    start: a .6, b -.6, index_future -.48。"""
    m = Month(0.02, pd.Series({"a": 0.5, "b": -0.5}),
              pd.Series({"a": 0.51, "b": -0.49}), 0.0, 0.0, 0.001, "close")
    t = pd.Timestamp("2015-01-31")
    book = {t: m}
    lev = pd.Series([1.2], index=[t])
    beta = pd.Series([0.4], index=[t])
    market = pd.Series([0.01], index=[t])
    carry = pd.Series([0.002], index=[t])
    return {"book": book, "lev": lev, "beta": beta, "market": market,
            "carry": carry, "t": t,
            "hand": {"gross": 0.0192, "carry": 0.00024,
                     "start": {"a": 0.6, "b": -0.6, FUTURE_KEY: -0.48}}}


def toy_daily_vol() -> tuple[pd.Series, float]:
    """120 天 ±0.01 交替（60/60）→ mean=0，std=0.01·sqrt(120/119)（ddof=1），
    σ̂=std·sqrt(252)。手算封闭形式。"""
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
    names = list(tables) + ["rp2_config.json"]
    _guard_outputs(outdir, names, force)
    for nm, df in tables.items():
        df.to_csv(outdir / nm, index=False)
    (outdir / "rp2_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[out] {outdir}", flush=True)


def _needs_adjudication() -> dict:
    return {
        "max_definition": f"主定义 MAX1=过去{MAX_WIN}日（含t）单最大日收益（任务规格）；"
                          "生产 characteristics_alpha3.max_ret=21日 top5 均值（BCW 原文 "
                          "MAX5）。两者不同：max5_q80 诊断变体直接复用生产帧。"
                          "MAX 窗 21 日 / MAX1 vs MAX5 主定义需裁决",
        "screen_thresholds": f"q>={THRESHOLDS} 粗网格（预注册家族，未扫参）；"
                             "joint=OR 规则同阈值（q_MAX>=q 或 q_IVOL>=q）；"
                             "阈值与 AND/OR 规则需裁决",
        "screen_mechanics": "剔除后剩余股等权重新归一 -$1（任务规格），不向次差端"
                            "顺延补名（与 B4 short_filter 不同）→ 空头名数减少、"
                            "集中度上升（n_short/有效名数逐月上报）；零存活回退 base 端",
        "ivol_definition": "IVOL=生产 idio_vol（21日 FF3 残差 std，AHXZ 2006，"
                           "min_obs=15）；非 252日/FF5 定义（需裁决是否补邻域）",
        "percentile_universe": "分位=当月全 eligible universe 截面 rank(pct=True)"
                               "（非空头十分位内部排名），与 B4 同约定",
        "missing_signal": "缺失（NaN/不在universe）=保留（防覆盖偏差）；不插补",
        "risk_control": "同一生产 target-vol(12%,cap1.5,126日)+rolling36β对冲+共享iv3"
                        f"信号权重；波动比信息带{RISK_BAND}（超出标记不否决，"
                        "风险可比性需裁决）",
        "capital_configs": "p03 regT(warn)/PB(raise) 两配置沿用 p03_config_*.json；"
                           "ESTIMATE 费率（借券/融资/基差/不可借）需实测",
        "mechanism_overlap": "与现有低波/质量腿（B4）机制重叠度需查（trial_registry "
                             "RP-2 备注）：MAX/IVOL 筛 vs 质量过滤相关性在全量后评估",
    }


def _base_config(mode: str) -> dict:
    return {
        "version": VERSION, "mode": mode, "commit": _commit_hash(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
        "semantics": ("原始P&L行(core_*/fiveleg_iv_roll/freeze_base_W)=纯P&L诊断"
                      "(不减rf,sharpe_pure_pnl_DIAGNOSTIC)；正式rf超额指标仅"
                      "fiveleg_cap_regT/PB行(P03总资本total_net−实现月rf,各入账一次)；"
                      "禁混名(AGENT.md统一口径/审计P1-1)"),
        "caliber_policy": {
            "formal": "fiveleg_cap_regT / fiveleg_cap_PB（P03资本账本）",
            "diagnostic": "core_full/core_mainwin/fiveleg_iv_roll/fiveleg_freeze_base_W"
                          "（纯P&L，不减rf）",
        },
        "variants": {
            "base": "生产composite十分位（对照，无筛）",
            "max_q70/80/90": "(a)空头剔除 q_MAX1>=阈值，剩余归一-$1",
            "ivol_q70/80/90": "(b)空头剔除 q_IVOL>=阈值，剩余归一-$1",
            "joint_q70/80/90": "(c)联合筛 OR：q_MAX>=q 或 q_IVOL>=q",
            "max5_q80": "定义诊断：MAX=生产top5均值（MAX5），q>=0.80",
        },
        "params": {"max_win": MAX_WIN, "max_min_obs": MAX_MIN_OBS,
                   "thresholds": list(THRESHOLDS),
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
        "NEEDS_ADJUDICATION": _needs_adjudication(),
        "signal_pit": ("MAX1=rolling(21,min15).max() 止于形成日t（含t，仅≤t）；"
                       "IVOL/MAX5=生产 characteristics_alpha3（21日窗止于t）；"
                       "形成收盘信号→次一交易日收盘成交（next_close）"),
    }


# ----------------------------------------------------------------------
# dry-run（合成玩具，手算验证，不加载 CRSP）
# ----------------------------------------------------------------------
def run_dry(outdir: Path, force: bool) -> int:
    print("[dry] 合成玩具：8股×3月，手算 MAX/IVOL 空头筛/归一，不加载 CRSP", flush=True)
    panel = toy_signal_panel()
    t1, t2 = TOY_DATES[0], TOY_DATES[1]
    elig = pd.Series(True, index=TOY_NAMES)

    # --- 1. MAX 信号手算（21日窗尖峰）+ PIT + 窗边界 + min_obs ---
    daily = toy_daily_returns()
    got_max = max_ret_signal(daily, [daily.index[-1]])
    np.testing.assert_allclose(got_max.loc[daily.index[-1]].values,
                               [TOY_MAX1[k] for k in TOY_NAMES], atol=1e-12, rtol=0)
    # 未来扰动：追加未来极端日不改过去 MAX。
    fut = pd.DataFrame(9.9, index=pd.bdate_range(daily.index[-1] + pd.Timedelta(days=1),
                                                 periods=3), columns=TOY_NAMES)
    ext = pd.concat([daily, fut])
    got2 = max_ret_signal(ext, [daily.index[-1]])
    pd.testing.assert_frame_equal(got_max, got2)
    # 窗边界：t-20（窗内首日）尖峰计入；t-21（窗外）不计入。
    days = pd.bdate_range(end="2015-01-30", periods=25)
    b = pd.DataFrame(0.0, index=days, columns=["x"])
    b.iloc[len(days) - 21, 0] = 0.5          # t-20 → 窗内
    assert float(max_ret_signal(b, [days[-1]]).iloc[0, 0]) == 0.5
    b2 = pd.DataFrame(0.0, index=days, columns=["x"])
    b2.iloc[len(days) - 22, 0] = 0.5         # t-21 → 窗外
    assert float(max_ret_signal(b2, [days[-1]]).iloc[0, 0]) == 0.0
    # min_obs：21日窗仅14个非NaN → NaN。
    b3 = pd.DataFrame(np.nan, index=days[-21:], columns=["x"])
    b3.iloc[:14, 0] = 0.01
    assert np.isnan(float(max_ret_signal(b3, [days[-1]]).iloc[0, 0]))
    print("[dry] MAX1 手算（尖峰=MAX）+ 未来扰动不变 + 窗边界(t-20含/t-21剔) + "
          "min_obs15  PASS", flush=True)

    # --- 2. 手算分位 ---
    q = toy_q_pct()
    assert abs(float(q["max"]["h"]) - 1.0) < 1e-12
    assert abs(float(q["max"]["g"]) - 0.5) < 1e-12
    assert abs(float(q["ivol"]["g"]) - 0.875) < 1e-12
    assert abs(float(q["ivol"]["h"]) - 0.125) < 1e-12
    assert abs(float(q["max5"]["h"]) - 1.0) < 1e-12   # MAX5=MAX1/5 单调 → 同分位
    print("[dry] 分位手算（rank/8，全universe截面）  PASS", flush=True)

    # --- 3. 手算各变体目标（名单+权重+回退）+ 每侧名义$1 + 多头恒等 ---
    hand = toy_hand_targets()
    fb = toy_hand_fallback()
    targets = toy_variant_targets()
    q1 = toy_q_pct()
    for v in VARIANTS:
        hl, hs = hand[v]
        expect = pd.Series({**hl, **hs})
        pd.testing.assert_series_equal(targets[v].sort_index(), expect.sort_index(),
                                       check_names=False, atol=1e-12)
        assert abs(targets[v][targets[v] > 0].sum() - 1.0) < 1e-12, v
        assert abs(targets[v][targets[v] < 0].sum() + 1.0) < 1e-12, v
        # 多头恒等不动（所有变体）。
        pd.testing.assert_series_equal(targets[v][targets[v] > 0].sort_index(),
                                       targets["base"][targets["base"] > 0].sort_index(),
                                       check_names=False)
        _, info = screen_variant_target(panel["composite"].loc[t1], elig, TOY_NAMES,
                                        v, 2, 2, q_pct=q1)
        assert info["short_fallback"] == fb[v], v
    print("[dry] 11变体目标手算（含零存活回退/合法no-op/单股归一-1.0）+ 名义$1 + "
          "多头恒等  PASS", flush=True)

    # --- 4. PIT：改未来信号/composite 不变过去目标 ---
    panel2 = toy_signal_panel()
    for nm in ("max", "ivol", "max5"):
        panel2[nm].loc[t2] = -panel2[nm].loc[t2]
    panel2["composite"].loc[t2] = panel2["composite"].loc[t2].iloc[::-1].values
    q2 = toy_q_pct(t1, panel2)
    for v in VARIANTS:
        a, _ = screen_variant_target(panel["composite"].loc[t1], elig, TOY_NAMES,
                                     v, 2, 2, q_pct=q1)
        b, _ = screen_variant_target(panel2["composite"].loc[t1], elig, TOY_NAMES,
                                     v, 2, 2, q_pct=q2)
        pd.testing.assert_series_equal(a, b)
    print("[dry] 未来扰动(t2 MAX/IVOL/composite)不变过去(t1)目标  PASS", flush=True)

    # --- 5. 风险控制手算：σ̂ 封闭形式 + lev 公式 + scaled_core ---
    daily_v, sigma_hand = toy_daily_vol()
    sigma = realized_vol_past(daily_v, [daily_v.index[-1]], window=126)
    assert abs(float(sigma.iloc[0]) - sigma_hand) < 1e-12
    lev = leverage_from_sigma(sigma)
    assert abs(float(lev.iloc[0]) - min(VOL_TARGET / sigma_hand, VOL_CAP)) < 1e-12
    assert float(leverage_from_sigma(pd.Series([np.nan])).iloc[0]) == 1.0
    assert float(leverage_from_sigma(pd.Series([0.001])).iloc[0]) == VOL_CAP
    sc = toy_scaled_core_hand()
    scaled = scaled_core(sc["book"], sc["lev"], sc["beta"], sc["market"], sc["carry"])
    m = scaled[sc["t"]]
    assert abs(m.gross - sc["hand"]["gross"]) < 1e-12
    assert abs(m.overnight_carry - sc["hand"]["carry"]) < 1e-12
    for k, v in sc["hand"]["start"].items():
        assert abs(float(m.target.loc[k]) - v) < 1e-12
    print(f"[dry] 风险控制手算：sigma_hat={sigma_hand:.6f} lev={float(lev.iloc[0]):.6f} "
          f"scaled_core gross={m.gross:.6f}(=.0192)  PASS", flush=True)

    # --- 6. 玩具 core book gross 手算 + 五腿接入（combined_net + p03）---
    books = toy_core_books()
    hg = toy_hand_core_gross_t1()
    for v in VARIANTS:
        assert abs(books[v][t1].gross - hg[v]) < 1e-12, v
    # 反弹月 t2：max 筛减轻空头反弹损失（机制方向 sanity，非采纳依据）。
    assert books["max_q90"][t2].gross > books["base"][t2].gross
    other = toy_other_book()
    W = pd.DataFrame({"core": 0.5, "B": 0.5}, index=TOY_DATES)
    hold = {"core": books["base"], "B": other}
    port = combined_net(hold, W, cost=COST)
    # t1 手算：gross=.5·.07+.5·.01=.04；vol=.5·2+.5·1=1.5；net=.04-.0015=.0385
    assert abs(float(port.loc[t1]) - 0.0385) < 1e-12
    rf_m = toy_rf_m()
    metrics, monthly = series_metrics(port, rf_m, window=(None, None))
    np.testing.assert_allclose(monthly["rf"].values, [0.002, 0.003, 0.004], atol=0, rtol=0)
    # P1-1：纯P&L诊断 Sharpe 手算（不减rf）；STANDARD 标签不得出现在诊断行。
    assert "sharpe_rf_excess_STANDARD" not in metrics
    hand_pure = float(np.sqrt(12) * monthly["port_net"].mean()
                      / monthly["port_net"].std(ddof=1))
    assert abs(metrics["sharpe_pure_pnl_DIAGNOSTIC"] - hand_pure) < 1e-12
    exp = p03.exposure_from_books(hold, W, cost=COST)
    assert abs(float(exp.loc[t1, "long_notional"]) - 1.0) < 1e-12   # core多.5 + B .5
    assert abs(float(exp.loc[t1, "short_notional"]) - 0.5) < 1e-12
    assert abs(float(exp.loc[t1, "ls_net"]) - float(port.loc[t1])) < 1e-12
    cfg = p03.CapitalConfig(margin_violation_policy="warn")
    led, recon = p03.build_ledger(exp, rf_m, cfg)
    assert abs(float(led.loc[t1, "rf"]) - 0.002) < 1e-12
    comps = (led.loc[t1, "cash_interest"] + led.loc[t1, "proceeds_interest"]
             + led.loc[t1, "short_margin_interest"] + led.loc[t1, "futures_margin_interest"]
             - led.loc[t1, "financing_cost"] - led.loc[t1, "violation_spread_cost"]
             - led.loc[t1, "borrow_fee"] - led.loc[t1, "unborrowable_cost"]
             - led.loc[t1, "futures_basis_roll_cost"])
    assert abs(float(led.loc[t1, "total_net"]) - float(led.loc[t1, "ls_net"]) - comps) < 1e-12
    # 正式资本化 Sharpe 手算 + 经济语义反例（机械减rf的错误口径必不同）。
    met_cap, _ = capital_metrics(led, window=(None, None))
    e_cap = (led["total_net"] - led["rf"]).values
    hand_cap = float(np.sqrt(12) * e_cap.mean() / np.std(e_cap, ddof=1))
    assert abs(met_cap["sharpe_rf_excess_STANDARD"] - hand_cap) < 1e-12
    e_wrong = monthly["port_net"].values - monthly["rf"].values
    wrong_sharpe = float(np.sqrt(12) * e_wrong.mean() / np.std(e_wrong, ddof=1))
    assert abs(hand_cap - wrong_sharpe) > 1e-9, "P1-1 counterexample failed"
    print(f"[dry] 玩具五腿 combined_net手算(t1=.0385) + rf实现月 + p03敞口/账本 + "
          f"资本化Sharpe手算(机械减rf必不同)  PASS", flush=True)

    # --- 7. 崩溃窗/CVaR 手算 ---
    cm = toy_crash_monthly()
    cs = crash_window_stats(cm)
    assert cs["worst_2009"] == -0.08 and cs["n_2009"] == 5   # 实现03..07
    assert cs["cvar95_2009"] == -0.08
    assert cs["n_2020"] == 0 and np.isnan(cs["worst_2020"])
    print(f"[dry] 崩溃窗手算：rebound_2009 worst={cs['worst_2009']} "
          f"cvar95={cs['cvar95_2009']}；2020窗无覆盖→NaN  PASS", flush=True)

    # --- 8. 成交时点闸门：形成收盘信号 → 次一交易日收盘成交（首收益 t+2）---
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
    tgt = targets["base"]
    empty = pd.Series(dtype=float)
    book = target_book(d_toy, lambda t, i: tgt if t == t_form else empty, me, 0.0,
                       execution_prices=close, execution_clock="next_close")
    assert abs(book[t_form].gross - 0.5 * 0.01) < 1e-12   # 若同日/次日成交则=0
    print("[dry] next_close 成交时点（首收益形成日+2）  PASS", flush=True)

    # --- 9. 落盘（玩具产物，独立子目录）---
    variant_rows = []
    core_monthly_rows = []
    fiveleg_rows = []
    for v in VARIANTS:
        cn = leg_natural(books[v], cost=0.0)["net"]
        met, cmon = series_metrics(cn, rf_m, window=(None, None))
        variant_rows.append({"variant": v, "level": "core_full_toy",
                             "caliber": "pure_pnl_DIAGNOSTIC", **met,
                             **crash_window_stats(cmon)})
        for _, r in cmon.iterrows():
            core_monthly_rows.append({"variant": v, "formation_date": r["formation_date"],
                                      "realized_month": r["realized_month"],
                                      "core_net": r["port_net"], "rf": r["rf"],
                                      "caliber": "pure_pnl_DIAGNOSTIC"})
        hold_v = {"core": books[v], "B": other}
        pv = combined_net(hold_v, W, cost=COST)
        met5, mon5 = series_metrics(pv, rf_m, window=(None, None))
        variant_rows.append({"variant": v, "level": "fiveleg_iv_toy",
                             "caliber": "pure_pnl_DIAGNOSTIC", **met5})
        for _, r in mon5.iterrows():
            fiveleg_rows.append({"variant": v, "alloc_mode": "iv_roll_toy",
                                 "formation_date": r["formation_date"],
                                 "realized_month": r["realized_month"],
                                 "port_net": r["port_net"], "rf": r["rf"],
                                 "caliber": "pure_pnl_DIAGNOSTIC"})
    config = _base_config("dry-run-toy")
    config["note"] = "合成玩具（8股），非生产数据；正式结果须全量模式经审查后运行"
    config["dry_checks"] = {
        "hand_targets": {v: {"long": hand[v][0], "short": hand[v][1]} for v in VARIANTS},
        "hand_fallback": fb,
        "hand_core_gross_t1": hg,
        "fiveleg_hand_net_t1": 0.0385,
        "sigma_hand": sigma_hand,
        "scaled_core_hand": toy_scaled_core_hand()["hand"],
        "crash_2009": {k: cs[k] for k in ("worst_2009", "cvar95_2009", "n_2009")},
        "max_signal_hand_spike": True,
        "max_window_boundary_and_min_obs": True,
        "future_perturbation_past_invariant": True,
        "next_close_first_earn_t_plus_2": True,
    }
    tables = {"rp2_variants.csv": pd.DataFrame(variant_rows),
              "rp2_core_monthly.csv": pd.DataFrame(core_monthly_rows),
              "rp2_fiveleg.csv": pd.DataFrame(fiveleg_rows)}
    _write_outputs(outdir, tables, config, force)
    print("[dry] ALL PASS", flush=True)
    return 0


# ----------------------------------------------------------------------
# full（重：两次 CRSP 面板 + alpha3 特征；审查通过后才允许运行，串行防 OOM）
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

    print("[1/8] build_legs(books=True)（重：生产五腿，取其余四腿+生产core对照）...",
          flush=True)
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

    print("[3/8] core 信号（zm/zi/zh52）+ iv3 合成 + MAX/IVOL 帧（生产口径）...", flush=True)
    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
    g3 = all_chars_alpha3(d)
    h52raw = g3["high52w"].where(d.univ)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    # IVOL/MAX5 直接复用生产 alpha3 帧（21日窗止于t，PIT）；不另实现。
    sigs = {"ivol": g3["idio_vol"].where(d.univ),
            "max5": g3["max_ret"].where(d.univ)}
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

    print("[4/8] MAX1 信号（rolling21 止于t）+ MAX1>=MAX5 恒等校验...", flush=True)
    sigs["max"] = max_ret_signal(d.ret, me, MAX_WIN, MAX_MIN_OBS).where(d.univ)
    both = sigs["max"].notna() & sigs["max5"].notna()
    viol = int((both & (sigs["max"] < sigs["max5"] - 1e-6)).sum().sum())
    checks["max1_ge_max5_violations"] = viol
    if viol:
        raise RuntimeError(f"MAX1>=MAX5 恒等式违反 {viol} 处（P0：信号窗/口径错位）")
    print(f"      MAX1>=MAX5 恒等校验 viol={viol}  PASS", flush=True)

    print("[5/8] 基准 core 目标 + 重构恒等校验（P0 闸门）...", flush=True)
    base_targets = ecm._targets(d, composite, me, "equal")
    base_raw = ecm._target_sleeve(d, base_targets, me, d.close, "next_close")
    base_gross = leg_natural(base_raw, cost=0.0)["net"]
    _, base_beta = hedge_series(base_gross, d, BETA_WIN)
    base_daily = daily_returns_from_targets(base_targets, d.ret, me, execution_lag=1)
    base_sigma = realized_vol_past(base_daily, base_gross.index, VOL_WIN_DAYS)
    # 只读复刻 vs 生产 realized_vol 逐位交叉校验（P1-2 修复闸门函数化，入口级可测）。
    prod_sigma = prod_realized_vol(base_daily, base_gross.index, VOL_WIN_DAYS)
    diff_vol = crosscheck_replica(base_sigma, prod_sigma, 1e-12,
                                  "realized_vol 交叉校验")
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

    rf_m = rf_monthly(load_rf_daily())

    print("[6/8] 逐变体：空头筛目标 → 账本 → 同口径风险缩放 → core 指标/崩溃窗...", flush=True)
    core_nats: dict[str, pd.Series] = {}
    core_monthly_rows = []
    variant_rows = []
    risk_rows = []
    info_all = {}
    scaled_books = {"base": base_scaled}
    for v in VARIANTS:
        if v == "base":
            targets_v, info_v = base_targets, pd.DataFrame(
                [{"date": t, "variant": v, "n_long": int((tg > 0).sum()),
                  "n_short": int((tg < 0).sum()), "n_short_base": int((tg < 0).sum()),
                  "n_dropped": 0, "short_fallback": False}
                 for t, tg in base_targets.items() if len(tg)])
            gross_v, beta_v, sigma_v, lev_v = base_gross, base_beta, base_sigma, base_lev
            scaled_v = base_scaled
        else:
            targets_v, info_v = build_variant_targets(d, composite, sigs, v, base_targets)
            raw_v = ecm._target_sleeve(d, targets_v, me, d.close, "next_close")
            gross_v = leg_natural(raw_v, cost=0.0)["net"]
            _, beta_v = hedge_series(gross_v, d, BETA_WIN)
            daily_v = daily_returns_from_targets(targets_v, d.ret, me, execution_lag=1)
            sigma_v = realized_vol_past(daily_v, gross_v.index, VOL_WIN_DAYS)
            lev_v = leverage_from_sigma(sigma_v)
            scaled_v = scaled_core(raw_v, lev_v, beta_v,
                                   market_full.reindex(gross_v.index),
                                   market_carry.reindex(gross_v.index))
            del raw_v, daily_v
            gc.collect()
        scaled_books[v] = scaled_v
        info_all[v] = info_v
        cn = leg_natural(scaled_v)["net"]
        core_nats[v] = cn
        met_full, mon_full = series_metrics(cn, rf_m, window=(None, None))
        met_main, _ = series_metrics(cn, rf_m)
        crash = crash_window_stats(mon_full)
        risk = {"mean_sigma_hat": float(sigma_v.mean()),
                "mean_leverage": float(lev_v.mean()),
                "mean_beta": float(beta_v.mean()),
                "n_long_mean": float(info_v["n_long"].mean()) if len(info_v) else np.nan,
                "n_short_mean": float(info_v["n_short"].mean()) if len(info_v) else np.nan,
                "n_dropped_mean": float(info_v["n_dropped"].mean()) if len(info_v) else np.nan,
                "fallback_months": int(info_v["short_fallback"].sum()) if len(info_v) else 0}
        risk_rows.append({"variant": v, **risk})
        variant_rows.append({"variant": v, "level": "core_full",
                             "caliber": "pure_pnl_DIAGNOSTIC", **met_full, **crash, **risk})
        variant_rows.append({"variant": v, "level": "core_mainwin",
                             "caliber": "pure_pnl_DIAGNOSTIC", **met_main, **crash})
        for _, r in mon_full.iterrows():
            rp = r["realized_month"].to_period("M")
            core_monthly_rows.append({
                "variant": v, "formation_date": r["formation_date"],
                "realized_month": r["realized_month"], "core_net": r["port_net"],
                "rf": r["rf"], "caliber": "pure_pnl_DIAGNOSTIC",
                "in_rebound_2009": bool(pd.Period(CRASH_WINDOWS["rebound_2009"][0], "M")
                                        <= rp <= pd.Period(CRASH_WINDOWS["rebound_2009"][1], "M")),
                "in_rebound_2020": bool(pd.Period(CRASH_WINDOWS["rebound_2020"][0], "M")
                                        <= rp <= pd.Period(CRASH_WINDOWS["rebound_2020"][1], "M"))})
        print(f"      {v}: core全窗 纯P&L Sharpe={met_full['sharpe_pure_pnl_DIAGNOSTIC']:.4f} "
              f"worst09={crash['worst_2009']:.4f} worst20={crash['worst_2020']:.4f} "
              f"nShort={risk['n_short_mean']:.1f} fb={risk['fallback_months']}", flush=True)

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

    print("[7/8] 五腿接入：rolling iv + combined_net + p03 资本账本（regT/PB）...", flush=True)
    cap_cfgs = {}
    for tag, fname in (("regT", "p03_config_regt.json"), ("PB", "p03_config_pb.json")):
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
        # 主口径：rolling iv（各变体自估）；诊断：冻结基准 W（隔离选股 vs 配比反馈）。
        # P1-1：iv_roll/freeze_base_W 行 = 纯P&L诊断（不减rf）；正式指标仅 cap_* 行。
        for alloc_mode, W_use in (("iv_roll", W_v), ("freeze_base_W", base_W)):
            port = combined_net(hold_v, W_use, cost=COST).dropna()
            met, mon = series_metrics(port, rf_m)
            n_win = int(window_mask(mon).sum())
            if v == "base" and alloc_mode == "iv_roll" and n_win != EXPECTED_N:
                print(f"[warn] 主窗实现月数 {n_win} != 预期 {EXPECTED_N}，请核查数据末端",
                      flush=True)
            det = combined_net(hold_v, W_use, cost=COST, details=True)
            row = {"variant": v, "level": f"fiveleg_{alloc_mode}",
                   "caliber": "pure_pnl_DIAGNOSTIC", **met,
                   "mean_turnover": float(det["turnover"].mean()),
                   "mean_cost": float(det["cost"].mean())}
            variant_rows.append(row)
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
                # p03 总资本账本（两配置）= 正式 rf 超额口径。
                exp_v = p03.exposure_from_books(hold_v, W_use, cost=COST)
                for tag, cfg in cap_cfgs.items():
                    led, recon = p03.build_ledger(exp_v, rf_m, cfg)
                    p03_recon[f"{v}_{tag}"] = recon
                    met_cap, sub = capital_metrics(led)
                    variant_rows.append({"variant": v, "level": f"fiveleg_cap_{tag}",
                                         "caliber": "total_capital",
                                         **met_cap,
                                         "n_margin_violations": int(led["margin_violation"].sum())})
                    base_level_metrics.setdefault(f"fiveleg_cap_{tag}", {})[v] = met_cap
                    if tag == "regT":
                        for _, r in sub.iterrows():
                            fiveleg_rows.append({
                                "variant": v, "alloc_mode": f"capital_{tag}",
                                "formation_date": r.name, "realized_month": r["realized_month"],
                                "port_net": r["total_net"], "rf": r["rf"],
                                "excess": r["excess_total"],
                                "caliber": "total_capital"})
            else:
                base_level_metrics.setdefault("fiveleg_freeze_base_W", {})[v] = met
        print(f"      {v}: 五腿iv 纯P&L Sharpe="
              f"{base_level_metrics['fiveleg_iv_roll'][v]['sharpe_pure_pnl_DIAGNOSTIC']:.4f}"
              f"；正式资本化Sharpe(regT)="
              f"{base_level_metrics['fiveleg_cap_regT'][v]['sharpe_rf_excess_STANDARD']:.4f}",
              flush=True)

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
            row["delta_worst_month_vs_base"] = row["worst_month"] - b["worst_month"]

    # base 五腿 vs p01 基准软校验（p01 为纯多空−rf 过渡口径 → 仅诊断对账，非正式指标）。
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
        "alpha3": "characteristics_alpha3.all_chars_alpha3（idio_vol/max_ret，21日窗PIT）",
        "ipca_targets": "results/ipca_full_ols_holdings_20100101.csv(历史发布版 K*=9)",
        "other_legs": "exp_combo_methods.build_legs(books=True) 生产 book（只读）",
    }
    from dataclasses import asdict
    config["capital_configs"] = {tag: asdict(cfg) for tag, cfg in cap_cfgs.items()}
    config["estimate_flags"] = p03._estimate_flags()
    config["checks"] = checks
    config["p03_reconciliation"] = p03_recon
    config["variant_selection_info"] = {
        v: {"n_months": int(len(info_all[v])),
            "n_long_mean": float(info_all[v]["n_long"].mean()) if len(info_all[v]) else None,
            "n_short_mean": float(info_all[v]["n_short"].mean()) if len(info_all[v]) else None,
            "n_dropped_mean": float(info_all[v]["n_dropped"].mean()) if len(info_all[v]) else None,
            "short_fallback_months": int(info_all[v]["short_fallback"].sum()) if len(info_all[v]) else 0}
        for v in VARIANTS}
    config["core_common_window"] = [str(idx0[0].date()), str(idx0[-1].date()), int(len(idx0))]
    tables = {"rp2_variants.csv": pd.DataFrame(variant_rows),
              "rp2_core_monthly.csv": pd.DataFrame(core_monthly_rows),
              "rp2_fiveleg.csv": pd.DataFrame(fiveleg_rows)}
    _write_outputs(outdir, tables, config, force)
    show = pd.DataFrame(variant_rows)
    cols = ["variant", "level", "caliber", "sharpe_rf_excess_STANDARD",
            "sharpe_pure_pnl_DIAGNOSTIC", "port_cagr", "mdd",
            "cvar95", "worst_month", "delta_sharpe_vs_base"]
    print(show[[c for c in cols if c in show.columns]].to_string(index=False), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="RP-2 MAX/IVOL 空头侧筛（彩票偏好机制）")
    ap.add_argument("--dry-run", action="store_true", help="只跑合成玩具，不加载 CRSP")
    ap.add_argument("--force", action="store_true", help="显式允许覆盖本脚本先前落盘同名产物")
    ap.add_argument("--outdir", type=Path, default=None)
    args = ap.parse_args()
    if args.dry_run:
        return run_dry(args.outdir or HERE / "dryrun_rp2", args.force)
    return run_full(args.outdir or HERE, args.force)


if __name__ == "__main__":
    raise SystemExit(main())