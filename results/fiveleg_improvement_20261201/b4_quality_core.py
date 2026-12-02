# -*- coding: utf-8 -*-
"""B4 盈利质量×动量核心增强（第三批新alpha，预注册 PRE_REGISTRATION.md §4 第三批
「盈利质量第六腿/替换/核心过滤」；提示词 B4：不简单平均加新腿，优先改 core 选股）。

背景（只读核实 HEAD 7563246）
----------------------------
- P0-4 归因：core 是主 alpha 引擎（leave-one-out ΔSharpe +0.244）。
- 生产 core = zm(12-1动量) + zi(日内动量) + zh52(52周高) 三信号 iv3 逆波动合成
  （exp_combo_methods.build_leg_variants，rolling36/cap0.60），等权十分位多空，
  形成日收盘信号 → 次一交易日收盘成交（target_book next_close），
  再经 target-vol(12%, cap1.5, 126日) 缩放 + rolling36 β 期货对冲（scaled_core）。
- 项目已证盈利质量族（cfo_at/毛利/利润率/ROA/应计）跨期稳定（characteristics.py
  扩展特征；portfolio_multifactor 方向B：ep/cfo_at 抗行业中性）。
- 本实验**只改 core 最强/最弱端选股**，不加新腿、不改信号权重、不改成交时点，
  保持总风险可比（同一 target-vol/β 对冲机制 + 逐腿 $1 名义），隔离选股效应。

变体（全部只动 core 多/空两端，中段不持仓，与生产一致）
------------------------------------------------------
- base            ：生产 composite 十分位（对照，无质量）。
- short_filter    ：(a) 质量过滤空头——空头端剔除高应计/低CFO（盈利恶化）股，
                    从 composite 最差端向上顺延补足同名数（防动量崩溃： junk 输家反弹）。
- long_boost      ：(b) 质量增强多头——多头端剔除低CFO/低毛利股，从最优端向下顺延
                    补足同名数（盈利确认）。
- cfo_double_sort ：(c) cfo_at×动量二维排序——动量扩展池（顶/底 2×十分位名数）内
                    按 cfo_at 分位重排选多/空（依赖式双重排序，名数不变）。
- asymmetric      ：(d) 不对称——多头=高质量(Q≥0.70)+价格确认(high52w≥0.80)；
                    空头=低质量(Q≤0.30)+价格恶化(high52w≤0.50)。存活不足名数时
                    持有全部存活（每侧名义仍 $1）；零存活回退 base 端（计数上报）。

质量信号（PIT as-of，RESTATED 标注）
----------------------------------
- cfo_at = oancf/at、accr_bs（资产负债表应计）来自 characteristics.fundamental_chars_ext；
  gp = (sale-cogs)/at 来自 characteristics.fundamental_chars。
- 全部走生产 merge_comp_crsp 固定滞后 PIT（年报 datadate+6mo avail<=t，stale>549日
  置 NaN），月末 as-of 后 pivot 到 (rebal×permno)。**Compustat 为 RESTATED 非严格
  as-reported PIT**（comp_pit 未订阅），与生产 IPCA/特征同源同风险，如实标注。
- 质量分位 = 当月 universe 内截面 rank(pct=True)；Q = mean(q_cfo, q_gp, 1−q_accr)
  （要求三项齐全，缺一 → NaN）。缺失处理：过滤变体(a/b)缺失=保留（防覆盖偏差）；
  二维排序缺失 cfo 排最后（池内按 composite 顺延）；不对称缺失=不满足严格掩码。

总风险控制（隔离选股效应，非风险效应）
------------------------------------
- 每侧名义恒 $1（等权），与生产 decile_target 同；增强只换名不换名义。
- iv3 信号权重用**基准**成分收益计算一次，全变体共享（质量不改信号权重）。
- 与生产完全相同的 target-vol 缩放（σ̂=过去126日已实现波动，lev=min(0.12/σ̂,1.5)，
  仅≤t 数据）+ rolling36 past-only β 期货对冲 → 各变体 core 波动/β 与基准可比。
- 诊断：core 年化波动比、平均 lev/σ̂/β 逐变体上报；波动比超出 [0.80,1.25] 标记
  （信息项，不自动否决；风险可比性需审查者裁决）。

动量崩溃 / CVaR 检查
-------------------
- 反弹窗（实现月）：2009-03..2009-12、2020-04..2020-12。逐变体 core 最差月、
  CVaR95/99（全样本 + 反弹窗）是否改善。core 历史不覆盖的窗 → NaN 如实标注。

五腿接入（只读生产账本）
-----------------------
- 增强 core 替换原 core，其余四腿（small/wq40Q/neissQ/ipca）直接取
  build_leg_variants(books=True) 的生产 book；rolling iv(60/6/36) 重估权重 →
  combined_net → p01 实现月 rf 超额口径；再过 p03 总资本账本（regT/PB 两配置，
  沿用 p03_config_regt.json / p03_config_pb.json，ESTIMATE 费率标注）。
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
    py -3.14 -B results/fiveleg_improvement_20261201/b4_quality_core.py --dry-run
        合成玩具（8股×手算质量过滤/二维排序/不对称 + 玩具账本），不加载 CRSP。
    py -3.14 -B results/fiveleg_improvement_20261201/b4_quality_core.py
        全量（重：两次 CRSP 面板 + Compustat，审查通过后才允许运行，串行防 OOM）。

输出（全量写本目录；dry-run 写 dryrun_b4/，不覆盖正式产物）：
    b4_variants.csv / b4_core_monthly.csv / b4_fiveleg.csv / b4_config.json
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

VERSION = "b4-quality-core-v1"
COST = 0.0010                        # flat 10bp，与生产 C10/p01 一致
LEGS = ["core", "small", "wq40Q", "neissQ", "ipca"]
WARMUP, REEST, VOL_WIN = 60, 6, 36   # rolling_alloc("iv") 生产默认
LEG_START = "2010-01-01"
WIN_START, WIN_END = "2015-02-01", "2025-12-31"   # 实现月主窗（131月，与 p01 同）
EXPECTED_N = 131
FF_PATH = ROOT / "Data" / "ff_factors_daily.parquet"
RECON_TOL = 1e-10
FUTURE_KEY = "index_future"

VARIANTS = ("base", "short_filter", "long_boost", "cfo_double_sort", "asymmetric")

# --- 质量阈值（预注册默认值；NEEDS_ADJUDICATION，见 config）---
THETA = 0.30          # 过滤分位：坏空头 = q_accr>=1-THETA 或 q_cfo<=THETA；
                      # 坏多头 = q_cfo<=THETA 或 q_gp<=THETA
POOL_MULT = 2         # 二维排序/不对称的动量扩展池 = 顶/底 POOL_MULT×十分位名数
Q_HI, Q_LO = 0.70, 0.30   # 不对称：多头 Q>=Q_HI，空头 Q<=Q_LO
H52_LONG, H52_SHORT = 0.80, 0.50  # 不对称：价格确认 high52w>=0.80 / 恶化 <=0.50

# --- 风险控制（与生产 args 完全一致）---
VOL_TARGET, VOL_CAP, VOL_WIN_DAYS = 0.12, 1.5, 126
BETA_WIN = 36
IV_WIN, SIGNAL_CAP = 36, 0.60      # iv3_weights 生产参数
RISK_BAND = (0.80, 1.25)           # 波动比信息项标记带（不自动否决）

# --- 动量崩溃反弹窗（实现月）---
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
# 质量分位（纯函数，当月截面，PIT 帧由生产 characteristics 提供）
# ----------------------------------------------------------------------
def quality_percentiles(cfo, gp, accr, eligible) -> tuple[dict, pd.Series]:
    """universe 内截面百分位 rank。Q=mean(q_cfo,q_gp,1-q_accr)，要求三项齐全。

    缺失（NaN/不在 universe）→ 分位 NaN；Q 缺一项即 NaN（不中位数插补，
    防覆盖偏差；过滤变体对缺失=保留，见 quality_variant_target）。
    """
    eligible = pd.Series(eligible).astype(bool)
    q = {}
    for nm, s in (("cfo", cfo), ("gp", gp), ("accr", accr)):
        v = pd.Series(s, dtype=float)
        e = eligible.reindex(v.index).fillna(False).astype(bool)
        v = v.where(e & np.isfinite(v))
        q[nm] = v.rank(pct=True)
    Q = pd.concat([q["cfo"], q["gp"], 1.0 - q["accr"]], axis=1).mean(axis=1, skipna=False)
    return q, Q


# ----------------------------------------------------------------------
# 核心增强选股（纯函数，只改多/空两端；手算可验证）
# ----------------------------------------------------------------------
def quality_variant_target(composite, eligible, columns, variant, n_long, n_short,
                           q_pct=None, Q=None, h52=None, base_names=None,
                           theta=THETA, pool_mult=POOL_MULT,
                           q_hi=Q_HI, q_lo=Q_LO,
                           h52_long=H52_LONG, h52_short=H52_SHORT):
    """质量增强 core 目标权重（每侧名义 $1，等权）。返回 (target, info)。

    tie-break（P2-3 修复）：与生产 decile_target 的 ascending-rank+qcut 完全一致。
    best_first = asc[::-1]（ascending rank(method="first") 的逆序）。旧 descending
    rank(method="first") 在并列边界会反转列序、与生产 qcut 选到不同股票，已废弃。
    base_names 提供时（build_variant_targets 传入生产 base target 两端名单），
    base 多/空名单**直接复用生产名单**，保证"只改目标端、另一端与生产逐位一致"。
    - base            : 生产 base 两端（或 asc 全序头/尾 n 名，与 qcut 恒等）。
    - short_filter    : 空头从最差端向上跳过坏质量（高应计/低CFO；缺失=保留），
                      补足 n_short；多头=base。
    - long_boost      : 多头从最优端向下跳过坏质量（低CFO/低毛利；缺失=保留），
                      补足 n_long；空头=base。
    - cfo_double_sort : 动量扩展池（顶/底 pool_mult×n）内按 cfo 分位重排
                      （多：cfo 降序；空：cfo 升序；缺失排最后按 composite 顺延），
                      取名数不变 → 依赖式双重排序。
    - asymmetric      : 多头池内 Q>=q_hi 且 high52w>=h52_long（价格确认）；
                      空头池内 Q<=q_lo 且 high52w<=h52_short（价格恶化）；
                      存活不足名数 → 持有全部存活（名义仍 $1，集中度上升如实上报）；
                      零存活 → 回退 base 端（fallback 计数）。
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    columns = pd.Index(columns)
    score = pd.Series(composite, index=columns, dtype=float)
    elig = pd.Series(eligible, index=columns).fillna(False).astype(bool)
    score = score[elig & np.isfinite(score)]
    info = {"variant": variant, "n_long": 0, "n_short": 0,
            "long_fallback": False, "short_fallback": False}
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

    def _mask(series, cond):
        if series is None:
            return pd.Series(False, index=columns)
        s = pd.Series(series, index=columns, dtype=float)
        return cond(s).fillna(False)

    if variant in ("short_filter", "long_boost", "cfo_double_sort", "asymmetric"):
        if q_pct is None:
            raise ValueError(f"{variant} requires quality percentiles")
    if variant == "asymmetric" and (Q is None or h52 is None):
        raise ValueError("asymmetric requires Q and high52w")

    if variant == "base":
        longs, shorts = base_long, base_short
    elif variant == "short_filter":
        bad = _mask(q_pct.get("accr"), lambda s: s >= 1.0 - theta) | \
              _mask(q_pct.get("cfo"), lambda s: s <= theta)
        shorts = [k for k in asc if not bool(bad.get(k, False))][:n_short]
        longs = base_long
    elif variant == "long_boost":
        bad = _mask(q_pct.get("cfo"), lambda s: s <= theta) | \
              _mask(q_pct.get("gp"), lambda s: s <= theta)
        longs = [k for k in best_first if not bool(bad.get(k, False))][:n_long]
        shorts = base_short
    elif variant == "cfo_double_sort":
        cfo = pd.Series(q_pct["cfo"], index=columns, dtype=float)
        pos_d = {k: i for i, k in enumerate(best_first)}
        pos_a = {k: i for i, k in enumerate(asc)}
        pool_l = best_first[:pool_mult * n_long]
        pool_s = asc[:pool_mult * n_short]
        # 缺失 cfo 排最后（flag=1），同分位按 composite 原序（确定性）。
        longs = sorted(pool_l, key=lambda k: (0 if np.isfinite(cfo.get(k, np.nan)) else 1,
                                              -(cfo.get(k, np.nan) if np.isfinite(cfo.get(k, np.nan)) else 0.0),
                                              pos_d[k]))[:n_long]
        shorts = sorted(pool_s, key=lambda k: (0 if np.isfinite(cfo.get(k, np.nan)) else 1,
                                               (cfo.get(k, np.nan) if np.isfinite(cfo.get(k, np.nan)) else 0.0),
                                               pos_a[k]))[:n_short]
    else:  # asymmetric
        h52s = pd.Series(h52, index=columns, dtype=float)
        Qs = pd.Series(Q, index=columns, dtype=float)
        ok_l = ((Qs >= q_hi) & (h52s >= h52_long)).fillna(False)
        ok_s = ((Qs <= q_lo) & (h52s <= h52_short)).fillna(False)
        pool_l = best_first[:pool_mult * n_long]
        pool_s = asc[:pool_mult * n_short]
        surv_l = [k for k in pool_l if bool(ok_l.get(k, False))]
        surv_s = [k for k in pool_s if bool(ok_s.get(k, False))]
        longs = surv_l[:n_long] if surv_l else base_long
        shorts = surv_s[:n_short] if surv_s else base_short
        info["long_fallback"] = not surv_l
        info["short_fallback"] = not surv_s

    if not longs or not shorts:
        return pd.Series(dtype=float), info
    w = pd.concat([pd.Series(1.0 / len(longs), index=longs),
                   pd.Series(-1.0 / len(shorts), index=shorts)])
    info["n_long"], info["n_short"] = len(longs), len(shorts)
    return w, info


def build_variant_targets(d, composite, qual, h52raw, variant, base_targets):
    """全量逐月：base 名数与两端名单取自生产 decile 目标（P2-3：直接复用生产
    base target 多/空名单，消除 descending vs ascending qcut 并列分歧）。

    qual = {"cfo_at": frame, "gp": frame, "accr_bs": frame}（rebal×permno，PIT）。
    返回 (targets dict, 逐月 info DataFrame)。base 直接复用生产目标（恒等）。
    """
    targets, recs = {}, []
    for t in d.rebal:
        bt = base_targets.get(t)
        if bt is None or len(bt) == 0:
            continue
        if variant == "base":
            targets[t] = bt
            recs.append({"date": t, "variant": variant,
                         "n_long": int((bt > 0).sum()), "n_short": int((bt < 0).sum()),
                         "long_fallback": False, "short_fallback": False})
            continue
        n_long, n_short = int((bt > 0).sum()), int((bt < 0).sum())
        base_names = (list(bt[bt > 0].index), list(bt[bt < 0].index))
        elig = d.univ.loc[t]
        q_pct, Q = quality_percentiles(qual["cfo_at"].loc[t], qual["gp"].loc[t],
                                       qual["accr_bs"].loc[t], elig)
        tgt, info = quality_variant_target(composite.loc[t], elig, d.close.columns,
                                           variant, n_long, n_short,
                                           q_pct=q_pct, Q=Q, h52=h52raw.loc[t],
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


def toy_quality_panel() -> dict:
    """8股×3月质量面板（数值设计为手算封闭形式，见 toy_hand_targets）。

    cfo 分位（rank/8）：f .125, b .25, h .375, d .5, e .625, g .75, c .875, a 1.0
    gp  分位：g .125, d .25, c .375, h .5, f .625, e .75, b .875, a 1.0
    accr分位：g .125, a .25, c .375, e .5, b .625, d .75, f .875, h 1.0
    Q=mean(q_cfo,q_gp,1-q_accr)：a .9167, b .5, c .625, d .3333,
                                 e .625, f .2917, g .5833, h .2917
    """
    cfo = {"a": .9, "b": .2, "c": .8, "d": .4, "e": .6, "f": .1, "g": .7, "h": .3}
    gp = {"a": .9, "b": .8, "c": .3, "d": .2, "e": .7, "f": .6, "g": .1, "h": .4}
    accr = {"a": .1, "b": .5, "c": .2, "d": .6, "e": .3, "f": .7, "g": .05, "h": .8}
    h52 = {"a": .95, "b": .90, "c": .85, "d": .70, "e": .60, "f": .40, "g": .30, "h": .20}
    comp = {"a": 8., "b": 7., "c": 6., "d": 5., "e": 4., "f": 3., "g": 2., "h": 1.}
    out = {}
    for nm, vals in (("cfo_at", cfo), ("gp", gp), ("accr_bs", accr),
                     ("h52", h52), ("composite", comp)):
        out[nm] = pd.DataFrame([vals] * len(TOY_DATES), index=TOY_DATES,
                               columns=TOY_NAMES, dtype=float)
    return out


def toy_hand_targets() -> dict:
    """手算 t1 各变体多/空名单（θ=.30, pool=2, Q_HI=.70/Q_LO=.30, h52 .80/.50）。

    base           : 多{a,b} 空{g,h}
    short_filter   : 坏空头={f,h,b}（q_accr>=.7: f,h；q_cfo<=.3: f,b）。
                     空从最差 h(坏)→g(取)→f(坏)→e(取) ⇒ 空{g,e}；多{a,b}。
    long_boost     : 坏多头={f,b,g,d}（q_cfo<=.3: f,b；q_gp<=.3: g,d）。
                     多从最优 a(取)→b(坏)→c(取) ⇒ 多{a,c}；空{g,h}。
    cfo_double_sort: 多池{a,b,c,d}按cfo降序 a(.9),c(.8) ⇒ 多{a,c}；
                     空池{h,g,f,e}按cfo升序 f(.1),h(.3) ⇒ 空{f,h}。
    asymmetric     : 多池 Q>=.7 & h52>=.8 仅 a(.9167,.95) ⇒ 多{a}（1股，权重1.0）；
                     空池 Q<=.3 & h52<=.5：h(.2917,.2),f(.2917,.4) ⇒ 空{h,f}。
    """
    return {
        "base": ({"a": .5, "b": .5}, {"g": -.5, "h": -.5}),
        "short_filter": ({"a": .5, "b": .5}, {"g": -.5, "e": -.5}),
        "long_boost": ({"a": .5, "c": .5}, {"g": -.5, "h": -.5}),
        "cfo_double_sort": ({"a": .5, "c": .5}, {"f": -.5, "h": -.5}),
        "asymmetric": ({"a": 1.0}, {"h": -.5, "f": -.5}),
    }


def toy_variant_targets(t: pd.Timestamp | None = None) -> dict:
    """玩具逐变体目标（默认 t1）。"""
    panel = toy_quality_panel()
    t = TOY_DATES[0] if t is None else t
    elig = pd.Series(True, index=TOY_NAMES)
    q_pct, Q = quality_percentiles(panel["cfo_at"].loc[t], panel["gp"].loc[t],
                                   panel["accr_bs"].loc[t], elig)
    out = {}
    for v in VARIANTS:
        tgt, _ = quality_variant_target(panel["composite"].loc[t], elig, TOY_NAMES,
                                        v, 2, 2, q_pct=q_pct, Q=Q,
                                        h52=panel["h52"].loc[t])
        out[v] = tgt
    return out


def toy_name_returns() -> pd.DataFrame:
    """玩具逐股月收益（3形成月；t2 设计为反弹月：空头亏损）。"""
    r1 = {"a": .04, "b": .02, "c": .03, "d": -.01, "e": .01, "f": -.02, "g": -.03, "h": -.05}
    r2 = {"a": -.02, "b": .01, "c": -.01, "d": .02, "e": -.03, "f": .03, "g": .04, "h": .06}
    return pd.DataFrame([r1, r2, r1], index=TOY_DATES, columns=TOY_NAMES, dtype=float)


def toy_core_books() -> dict:
    """逐变体玩具 core book（lev=1/β=0/无carry/无费 → gross=Σ target·r，手算）。

    t1 gross 手算：base=.5(.04+.02)-.5(-.03-.05)=.07；
    short_filter=.03+(-.5)(-.03)+(-.5)(.01)=.04；
    long_boost=.5(.04+.03)+.04=.075；
    cfo_double_sort=.035+(-.5)(-.02-.05)=.07；
    asymmetric=1.0·.04+(-.5)(-.05-.02)=.075。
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
    return {"base": 0.07, "short_filter": 0.04, "long_boost": 0.075,
            "cfo_double_sort": 0.07, "asymmetric": 0.075}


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
    最差实现月 2009-03 = -0.08（动量崩溃反弹），落在 rebound_2009 窗内。"""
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
    names = list(tables) + ["b4_config.json"]
    _guard_outputs(outdir, names, force)
    for nm, df in tables.items():
        df.to_csv(outdir / nm, index=False)
    (outdir / "b4_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[out] {outdir}", flush=True)


def _needs_adjudication() -> dict:
    return {
        "filter_theta": f"THETA={THETA}：坏空头=q_accr>={1-THETA:.2f}或q_cfo<={THETA:.2f}；"
                        f"坏多头=q_cfo<={THETA:.2f}或q_gp<={THETA:.2f}（分位阈值需裁决，未扫参）",
        "double_sort": f"依赖式双重排序：动量扩展池 POOL_MULT={POOL_MULT}×十分位名数内按 "
                       "cfo_at 分位重排（名数不变）；独立 2×3 排序未实现（需裁决是否补）",
        "double_sort_quality": "二维排序质量轴=cfo_at 单信号（按提示词命名）；Q 复合仅用于不对称",
        "asymmetric_thresholds": f"Q>={Q_HI}/high52w>={H52_LONG}（多）；Q<={Q_LO}/high52w<={H52_SHORT}（空）；"
                                 "存活不足名数持有全部存活（名义$1，集中度上升）；零存活回退base端",
        "missing_quality": "过滤(a/b)缺失=保留（防覆盖偏差）；二维排序缺失cfo排最后；"
                           "不对称缺失=不满足掩码；Q要求三项齐全否则NaN",
        "risk_control": "同一生产 target-vol(12%,cap1.5,126日)+rolling36β对冲+共享iv3信号权重；"
                        f"波动比信息带{RISK_BAND}（超出标记不否决，风险可比性需裁决）",
        "capital_configs": "p03 regT(warn)/PB(raise) 两配置沿用 p03_config_*.json；"
                           "ESTIMATE 费率（借券/融资/基差/不可借）需实测",
        "quality_RESTATED": "Compustat RESTATED 非严格 as-reported PIT（固定+6mo滞后缓解），"
                            "与生产特征同源同风险；as-reported 升级前结论降级为待独立样本",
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
            "base": "生产composite十分位（对照）",
            "short_filter": "(a)空头剔除高应计/低CFO，顺延补足名数",
            "long_boost": "(b)多头剔除低CFO/低毛利，顺延补足名数",
            "cfo_double_sort": "(c)动量扩展池内cfo_at分位重排（依赖式双重排序）",
            "asymmetric": "(d)高质量+价格确认多头 vs 低质量+价格恶化空头",
        },
        "params": {"theta": THETA, "pool_mult": POOL_MULT, "q_hi": Q_HI, "q_lo": Q_LO,
                   "h52_long": H52_LONG, "h52_short": H52_SHORT,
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
        "quality_pit": ("characteristics.fundamental_chars(_ext) → merge_comp_crsp "
                        "年报datadate+6mo avail<=t，stale>549日NaN；RESTATED标注"),
    }


# ----------------------------------------------------------------------
# dry-run（合成玩具，手算验证，不加载 CRSP）
# ----------------------------------------------------------------------
def run_dry(outdir: Path, force: bool) -> int:
    print("[dry] 合成玩具：8股×3月，手算质量过滤/二维排序/不对称，不加载 CRSP", flush=True)
    panel = toy_quality_panel()
    t1, t2 = TOY_DATES[0], TOY_DATES[1]
    elig = pd.Series(True, index=TOY_NAMES)

    # --- 1. 手算各变体目标（名单+权重）---
    hand = toy_hand_targets()
    targets = toy_variant_targets()
    for v in VARIANTS:
        hl, hs = hand[v]
        expect = pd.Series({**hl, **hs})
        pd.testing.assert_series_equal(targets[v].sort_index(), expect.sort_index(),
                                       check_names=False, atol=1e-12)
        # 每侧名义 $1（美元中性），含不对称少名数情形。
        assert abs(targets[v][targets[v] > 0].sum() - 1.0) < 1e-12, v
        assert abs(targets[v][targets[v] < 0].sum() + 1.0) < 1e-12, v
    print(f"[dry] 5变体目标手算（含不对称1股多头）+ 每侧名义$1  PASS", flush=True)

    # --- 2. PIT：改未来质量/收益不变过去目标 ---
    panel2 = toy_quality_panel()
    panel2["cfo_at"].loc[t2] = -panel2["cfo_at"].loc[t2]
    panel2["composite"].loc[t2] = panel2["composite"].loc[t2].iloc[::-1].values
    q1, Q1 = quality_percentiles(panel["cfo_at"].loc[t1], panel["gp"].loc[t1],
                                 panel["accr_bs"].loc[t1], elig)
    q2, Q2 = quality_percentiles(panel2["cfo_at"].loc[t1], panel2["gp"].loc[t1],
                                 panel2["accr_bs"].loc[t1], elig)
    for v in VARIANTS:
        a, _ = quality_variant_target(panel["composite"].loc[t1], elig, TOY_NAMES,
                                      v, 2, 2, q_pct=q1, Q=Q1, h52=panel["h52"].loc[t1])
        b, _ = quality_variant_target(panel2["composite"].loc[t1], elig, TOY_NAMES,
                                      v, 2, 2, q_pct=q2, Q=Q2, h52=panel2["h52"].loc[t1])
        pd.testing.assert_series_equal(a, b)
    print("[dry] 未来扰动(t2质量/composite)不变过去(t1)目标  PASS", flush=True)

    # --- 3. 质量 as-of（生产 merge_comp_crsp，合成 link，不加载磁盘数据）---
    from data_loader import merge_comp_crsp, add_avail
    comp = pd.DataFrame({"gvkey": ["001001", "001002"],
                         "datadate": pd.to_datetime(["2014-12-31", "2013-06-30"]),
                         "oancf": [100.0, 50.0], "at": [1000.0, 500.0]})
    link = pd.DataFrame({"gvkey": ["001001", "001002"], "permno": [10001, 10002],
                         "linkdt": pd.to_datetime(["2010-01-01"] * 2),
                         "linkenddt": pd.to_datetime(["2020-12-31"] * 2)})
    me = pd.DataFrame({"permno": [10001, 10001, 10001, 10002],
                       "date": pd.to_datetime(["2015-05-31", "2015-06-30",
                                               "2015-07-31", "2015-07-31"]),
                       "ME": [500.0] * 4})
    merged = merge_comp_crsp(comp, me, freq="a", link=link)
    got = merged.set_index(["permno", "date"])["oancf"]
    assert np.isnan(got.loc[(10001, pd.Timestamp("2015-05-31"))])   # avail 2015-06-30 未到
    assert got.loc[(10001, pd.Timestamp("2015-06-30"))] == 100.0    # avail 当日可见
    assert got.loc[(10001, pd.Timestamp("2015-07-31"))] == 100.0
    assert np.isnan(got.loc[(10002, pd.Timestamp("2015-07-31"))])   # stale>549日
    av = add_avail(comp, "a")
    assert av.loc[0, "avail"] == pd.Timestamp("2015-06-30")         # 年报+6mo
    print("[dry] 质量as-of（avail边界/stale/年报+6mo，生产merge_comp_crsp）  PASS", flush=True)

    # --- 4. 风险控制手算：σ̂ 封闭形式 + lev 公式 + scaled_core ---
    daily, sigma_hand = toy_daily_vol()
    sigma = realized_vol_past(daily, [daily.index[-1]], window=126)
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

    # --- 5. 玩具 core book gross 手算 + 五腿接入（combined_net + p03）---
    books = toy_core_books()
    hg = toy_hand_core_gross_t1()
    for v in VARIANTS:
        assert abs(books[v][t1].gross - hg[v]) < 1e-12, v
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

    # --- 6. 崩溃窗/CVaR 手算 ---
    cm = toy_crash_monthly()
    cs = crash_window_stats(cm)
    assert cs["worst_2009"] == -0.08 and cs["n_2009"] == 5   # 实现03..07
    assert cs["cvar95_2009"] == -0.08
    assert cs["n_2020"] == 0 and np.isnan(cs["worst_2020"])
    assert float(cm["port_net"].min()) == -0.08
    print(f"[dry] 崩溃窗手算：rebound_2009 worst={cs['worst_2009']} "
          f"cvar95={cs['cvar95_2009']}；2020窗无覆盖→NaN  PASS", flush=True)

    # --- 7. 成交时点闸门：形成收盘信号 → 次一交易日收盘成交（首收益 t+2）---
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

    # --- 8. 落盘（玩具产物，独立子目录）---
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
        "hand_core_gross_t1": hg,
        "fiveleg_hand_net_t1": 0.0385,
        "sigma_hand": sigma_hand,
        "scaled_core_hand": toy_scaled_core_hand()["hand"],
        "crash_2009": {k: cs[k] for k in ("worst_2009", "cvar95_2009", "n_2009")},
        "future_perturbation_past_invariant": True,
        "asof_boundary_stale_pass": True,
        "next_close_first_earn_t_plus_2": True,
    }
    tables = {"b4_variants.csv": pd.DataFrame(variant_rows),
              "b4_core_monthly.csv": pd.DataFrame(core_monthly_rows),
              "b4_fiveleg.csv": pd.DataFrame(fiveleg_rows)}
    _write_outputs(outdir, tables, config, force)
    print("[dry] ALL PASS", flush=True)
    return 0


# ----------------------------------------------------------------------
# full（重：两次 CRSP 面板 + Compustat；审查通过后才允许运行，串行防 OOM）
# ----------------------------------------------------------------------
def run_full(outdir: Path, force: bool) -> int:
    # 重导入放全量分支：dry-run 不触碰 CRSP/sklearn/matplotlib 依赖链。
    import exp_combo_methods as ecm
    from factors import FactorData, prepare, raw_momentum
    from portfolio_multifactor import zscore_frame, hedge_series
    from portfolio_multifactor_strategy import build_intra_mom
    from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
    from characteristics import fundamental_chars, fundamental_chars_ext
    from sota_additions import iv3_weights
    from momentum_targetvol import realized_vol as prod_realized_vol
    from data_loader import load_crsp

    checks: dict = {}

    print("[1/8] build_leg_variants(books=True)（重：生产五腿，取其余四腿+生产core对照）...",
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

    print("[3/8] core 信号（zm/zi/zh52）+ iv3 合成（生产口径，全变体共享）...", flush=True)
    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
    g3 = all_chars_alpha3(d)
    h52raw = g3["high52w"].where(d.univ)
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

    print("[4/8] 质量信号（cfo_at/gp/accr_bs，PIT as-of，RESTATED）...", flush=True)
    fund = fundamental_chars(d)
    gp = fund["gp"].where(d.univ)
    del fund
    gc.collect()
    ext = fundamental_chars_ext(d)
    qual = {"cfo_at": ext["cfo_at"].where(d.univ),
            "gp": gp,
            "accr_bs": ext["accr_bs"].where(d.univ)}
    del ext, gp
    gc.collect()

    print("[5/8] 基准 core 目标 + 重构恒等校验（P0 闸门）...", flush=True)
    base_targets = ecm._targets(d, composite, me, "equal")
    base_raw = ecm._target_sleeve(d, base_targets, me, d.close, "next_close")
    base_gross = leg_natural(base_raw, cost=0.0)["net"]
    _, base_beta = hedge_series(base_gross, d, BETA_WIN)
    base_daily = daily_returns_from_targets(base_targets, d.ret, me, execution_lag=1)
    base_sigma = realized_vol_past(base_daily, base_gross.index, VOL_WIN_DAYS)
    # 只读复刻 vs 生产 realized_vol 逐位交叉校验（闸门函数化，入口级可测）。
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

    print("[6/8] 逐变体：增强目标 → 账本 → 同口径风险缩放 → core 指标/崩溃窗...", flush=True)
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
                  "n_short": int((tg < 0).sum()),
                  "long_fallback": False, "short_fallback": False}
                 for t, tg in base_targets.items() if len(tg)])
            gross_v, beta_v, sigma_v, lev_v = base_gross, base_beta, base_sigma, base_lev
            scaled_v = base_scaled
        else:
            targets_v, info_v = build_variant_targets(d, composite, qual, h52raw,
                                                      v, base_targets)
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
                "fallback_months": int(info_v["long_fallback"].sum()
                                       + info_v["short_fallback"].sum()) if len(info_v) else 0}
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
              f"meanLev={risk['mean_leverage']:.3f}", flush=True)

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
        "compustat": "characteristics.fundamental_chars(_ext)，RESTATED 年报固定+6mo PIT",
        "ipca_targets": "results/ipca_full_ols_holdings_20100101.csv(历史发布版 K*=9)",
        "other_legs": "exp_combo_methods.build_leg_variants(books=True) 生产 book（只读）",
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
            "long_fallback_months": int(info_all[v]["long_fallback"].sum()) if len(info_all[v]) else 0,
            "short_fallback_months": int(info_all[v]["short_fallback"].sum()) if len(info_all[v]) else 0}
        for v in VARIANTS}
    config["core_common_window"] = [str(idx0[0].date()), str(idx0[-1].date()), int(len(idx0))]
    tables = {"b4_variants.csv": pd.DataFrame(variant_rows),
              "b4_core_monthly.csv": pd.DataFrame(core_monthly_rows),
              "b4_fiveleg.csv": pd.DataFrame(fiveleg_rows)}
    _write_outputs(outdir, tables, config, force)
    show = pd.DataFrame(variant_rows)
    cols = ["variant", "level", "caliber", "sharpe_rf_excess_STANDARD",
            "sharpe_pure_pnl_DIAGNOSTIC", "port_cagr", "mdd",
            "cvar95", "worst_month", "delta_sharpe_vs_base"]
    print(show[[c for c in cols if c in show.columns]].to_string(index=False), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="B4 盈利质量×动量核心增强")
    ap.add_argument("--dry-run", action="store_true", help="只跑合成玩具，不加载 CRSP")
    ap.add_argument("--force", action="store_true", help="显式允许覆盖本脚本先前落盘同名产物")
    ap.add_argument("--outdir", type=Path, default=None)
    args = ap.parse_args()
    if args.dry_run:
        return run_dry(args.outdir or HERE / "dryrun_b4", args.force)
    return run_full(args.outdir or HERE, args.force)


if __name__ == "__main__":
    raise SystemExit(main())