# -*- coding: utf-8 -*-
"""P0-4 完整边际归因（预注册 PRE_REGISTRATION.md §3 P0-4）。

只读调用生产实现（exp_combo_methods.build_legs / rolling_alloc、
holdings_ledger.combined_net / target_book、p01_baseline 口径与指标），
不修改任何生产文件。本脚本只做归因分解，不产生新的可采纳配比/选参。

收益语义（P1-1 修复，2026-12-02 审计；与 AGENT.md 统一绩效口径一致）
------------------------------------------------
- 腿 / combined_net 输出 = **纯多空 P&L**（自然月、形成月标签、含 10bp 交易费、
  跨月边界 carry 归下月），**未含现金利息/融资/借券**。禁止对其直接机械减 rf。
- 正式绩效口径：LOO / add-one / 基准组合的 combined_net 先接 P03 资本账本
  （pb_capital_config，p03_config_pb.json）形成 total_net（现金rf、proceeds、
  融资、借券各入账一次），再算边际 rf 超额夏普（total_net−实现月rf）。
  freeze 模式释放的现金经 P03 自由现金计息，不再忽略现金利息。
- 风格回归 y = 资本化 total_net − 实现月 rf（PORT 与逐腿均资本化；逐腿按
  独立 $1 权益策略接同一 P03 配置，假设如实标注）。
- 逐股 / 多空贡献口径 = **每股已实现美元 P&L = end_value - target**（Month 自身字段）。
  对单目标月（绝大多数腿每月仅一个形成目标）有 Σ(end_value-target) = Month.gross
  （含边界 carry、含费用加回）。该口径与 combined_net 的差 = 跨腿订单净额化省费
  + carry 归下月时点 + internal/边界费用，作为**信息项**如实报告（不强行抹平）。
  多头贡献 = Σ_{target>0}(end-target)；空头贡献 = Σ_{target<0}(end-target)；
  index_future（core 期货对冲）单列 hedge。三者之和 = 总逐股贡献（恒等式，单元测试）。

八个归因组件
------------
1. leave-one-leg-out：逐一剔腿，**两版权重处理**（需裁决，见下）。
2. add-one-leg-at-a-time：从单腿起按 canonical LEGS 顺序逐腿加入（顺序依赖，如实标注）。
3. 多空分别归因：每腿 / 组合 long / short / hedge 贡献（end_value-target 拆符号）。
4. 风格归因：组合实现月超额对 FF4(mktrf/smb/hml/umd) + 低波/动量/质量/流动性
   特征多空因子 OLS（含截距 alpha）→ β 暴露 + R² + OLS/Newey-West t。行业/市值分组贡献。
5. 最差月逐股逐腿：最差 5 月，各腿贡献 + top 贡献股（含行业/市值档）。
6. 同源腿聚类：腿自然月收益相关矩阵 → |ρ|>阈值 标记重复风险预算 + 贪心聚类。
7. main --dry-run：合成玩具（手算 leave-one-out / 多空拆分 / 风格 β），不加载 CRSP。
8. 落盘 CSV + config（commit/数据版本/窗口/口径/权重处理假设）。

leave-one-out 权重处理假设（**需审查者/用户裁决**）
--------------------------------------------------
剔腿后其余腿权重两版并报，隔离不同经济含义（两版均接 P03 资本账本评分）：
- renorm（重新归一）：W_loo[remaining] = W[remaining] / ΣW[remaining]，保持组合
  总名义敞口=1，隔离该腿的**构成/分散效应**（其余腿按原 iv 相对比例放大）。
- freeze（冻结原 iv 路径）：W_loo[remaining] = W[remaining] 原值不变，被剔腿=0，
  总敞口<1；释放的自由现金经 P03 赚 rf（P1-1 修复：不再忽略现金利息）。
  隔离该腿的**纯边际贡献**（含去杠杆效应），不放大其余腿。
两版 ΔSharpe/ΔCAGR/ΔMDD 都报；主口径默认 renorm（与生产 exp_combo_methods 逐一移除
一致：b[others]/b[others].sum()），freeze 作对照。add-one 同样用 renorm（含腿归一）。

风格因子定义（full 模式构造，dry-run 用合成因子）
------------------------------------------------
- FF4：Data/ff_factors_daily.parquet 的 mktrf/smb/hml/umd 日度按自然月复利。
  mktrf 已是超额（market-rf）；smb/hml/umd 为零投资多空。
- 低波 lowvol：characteristics_alpha3.low_vol（252日总波动 std），信号 = -low_vol
  （EXPECT_SIGN=-1）→ 做多低波/做空高波。
- 动量 mom：factors.raw_momentum（12-1 月动量）→ 做多赢家/做空输家。**与 FF umd
  高度共线**（同源动量），回归报告条件数/VIF 提示，β 方差被放大（如实标注）。
- 质量 qual：characteristics_alpha3.qmj_safety（AQR QMJ 安全分量 = 低 beta+低杠杆，
  EXPECT_SIGN=+1）→ 做多高安全。质量代理，非盈利分量（盈利已证稀释动量，见预注册§5）。
- 流动性 liq：characteristics_alpha3.amihud（21日 |ret|/dollarvol，EXPECT_SIGN=+1）
  → 做多非流动/做空流动（非流动性溢价）。
四个特征因子均用与腿相同的时点安全账本：形成收盘信号 → 次一交易日收盘成交
（target_book next_close），universe=top3000，等权十分位多空，**cost=0**（纯因子
溢价基准，非可交易腿；与 FF 理论因子同口径）。形成月标签 → 实现月(label+1) 与组合对齐。

用法
----
    py -3.14 -B results/fiveleg_improvement_20261201/p04_attribution.py --dry-run
        合成玩具账本（4月×2腿，手算可验证），不加载 CRSP。
    py -3.14 -B results/fiveleg_improvement_20261201/p04_attribution.py
        全量：build_legs(books=True) + 特征因子（重，审查通过后才允许运行，串行防 OOM）。

输出（全量写本目录；dry-run 写 dryrun_p04/ 子目录，不覆盖正式产物）：
    leave_one_out.csv / add_one.csv / long_short_attr.csv / style_betas.csv /
    worst_months.csv / leg_corr.csv / group_attr.csv / p04_config.json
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

# 轻量导入：holdings_ledger / p01_baseline / p03 只依赖 numpy/pandas，不触发 CRSP 加载。
from holdings_ledger import Month, combined_net, target_book  # noqa: E402
import p01_baseline as p01  # noqa: E402
from p01_baseline import (  # noqa: E402
    align_realized, cagr, load_rf_daily, max_drawdown, rf_monthly,
    sharpe_excess, stats_block,
)
import p03_capital_ledger as p03  # noqa: E402

VERSION = "p04-attribution-v1"
LEGS = ["core", "small", "wq40Q", "neissQ", "ipca"]
COST = 0.0010                       # flat 10bp，与生产 C10 / p01 一致
WARMUP, REEST, VOL_WIN = 60, 6, 36   # rolling_alloc("iv") 生产默认
LEG_START = "2010-01-01"
WIN_START, WIN_END = "2015-02-01", "2025-12-31"   # 实现月主窗（131月，与 p01 同）
EXPECTED_N = 131
FUTURE_KEY = "index_future"          # scaled_core 期货对冲标识（与 p03 同）
FF_PATH = ROOT / "Data" / "ff_factors_daily.parquet"
RECON_TOL = 1e-10
STYLE_FACTORS = ["mktrf", "smb", "hml", "umd", "lowvol", "mom", "qual", "liq"]
FF4 = ["mktrf", "smb", "hml", "umd"]
CHAR_FACTORS = ["lowvol", "mom", "qual", "liq"]
WORST_N = 5
CORR_FLAG = 0.70                     # |ρ| 超此值标记重复风险预算
NW_LAG = 6                           # Newey-West t 统计量滞后（月收益自相关）
LOO_MODES = ("renorm", "freeze")     # 两版权重处理（需裁决）


# ----------------------------------------------------------------------
# 通用：窗口掩码 / 单腿自然月 / 指标评估
# ----------------------------------------------------------------------
def window_mask(monthly: pd.DataFrame, start=WIN_START, end=WIN_END) -> pd.Series:
    """实现月窗掩码（用 Period 比较，避免纳秒末边界剔末月，与 p01/p02 同）。"""
    rp = monthly["realized_month"].dt.to_period("M")
    m = pd.Series(True, index=monthly.index)
    if start is not None:
        m &= rp >= pd.Period(str(start)[:7], "M")
    if end is not None:
        m &= rp <= pd.Period(str(end)[:7], "M")
    return m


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


_METRIC_KEYS = ["n_months", "port_cagr", "rf_cagr", "cagr_diff", "geo_excess_cagr",
                "sharpe_rf_excess_STANDARD", "vol_annual", "mdd", "cvar95", "cvar99",
                "worst_month"]


def load_capital_config(fname: str = "p03_config_pb.json") -> p03.CapitalConfig:
    """P03 资本配置（默认 PB，与 p02/b4/rp2 一致）；文件缺失用默认并标注。"""
    cfg = p03.CapitalConfig()
    p = HERE / fname
    if p.exists():
        for k, v in json.loads(p.read_text(encoding="utf-8")).items():
            if not hasattr(cfg, k):
                raise ValueError(f"unknown capital config key {k}")
            setattr(cfg, k, v)
    cfg.validate()
    return cfg


def capital_ledger_frame(holdings: dict, W: pd.DataFrame, rf_m: pd.Series,
                         cfg: p03.CapitalConfig, cost: float = COST):
    """P1-1：组合敞口 → P03 资本账本帧（formation_date 列 + total_net/rf/excess_total）。

    返回 (ledger帧, 对账摘要)。freeze/renorm 权重均经 exposure_from_books 净额化
    提取 L/S/F；释放现金自动进入 free_cash 计息。
    """
    exp = p03.exposure_from_books(holdings, W, cost=cost)
    if len(exp) == 0:
        raise ValueError("empty capital exposures (no valid weights/books)")
    led, recon = p03.build_ledger(exp, rf_m, cfg)
    return led.reset_index(), recon


def evaluate_portfolio(holdings: dict, W: pd.DataFrame, rf_m: pd.Series,
                       cost: float = COST, window=(WIN_START, WIN_END),
                       cap_cfg: p03.CapitalConfig | None = None):
    """组合 → P03 资本账本 → 实现月 rf → 主窗指标块（正式口径，P1-1）。

    返回 (指标 dict, 纯多空 port_net[诊断用], 资本账本帧)。
    指标基于 total_net（现金/融资/借券各入账一次）−实现月rf；
    **不再对纯多空 P&L 直接减 rf**。
    """
    cfg = load_capital_config() if cap_cfg is None else cap_cfg
    led, _ = capital_ledger_frame(holdings, W, rf_m, cfg, cost)
    sub = led.loc[window_mask(led, *window)]
    if len(sub) < 3:
        raise ValueError(f"evaluation window too short: {len(sub)} months")
    sm = {r["metric"]: r["value"] for r in stats_block(sub["total_net"], sub["rf"], "x")}
    metrics = {k: sm[k] for k in _METRIC_KEYS}
    metrics["n_margin_violations"] = int(led["margin_violation"].sum())
    metrics["caliber"] = "total_capital"
    port = combined_net(holdings, W, cost=cost).dropna()
    return metrics, port, led


# ----------------------------------------------------------------------
# 组件1：leave-one-leg-out（两版权重处理）
# ----------------------------------------------------------------------
def loo_weights(W: pd.DataFrame, drop: str, mode: str) -> pd.DataFrame:
    """剔腿权重。renorm=其余腿归一到和1；freeze=其余腿原值不变（被剔腿=0）。

    NaN（热身期）行保持 NaN：renorm 时其余腿和=0 → 除 NaN → 整行 NaN。
    """
    if mode not in LOO_MODES:
        raise ValueError(f"unknown LOO weight mode {mode}")
    if drop not in W.columns:
        raise ValueError(f"drop leg {drop} not in weights")
    W2 = W.copy()
    W2[drop] = 0.0
    if mode == "renorm":
        rs = W2.sum(axis=1)                      # skipna：热身期其余腿 NaN → 和 0
        W2 = W2.div(rs.where(rs > 0), axis=0)    # 和 0 → NaN，保持热身期无效
    # 保持原 NaN（热身期/缺腿）掩码：被剔腿不得在无效行由 NaN 变 0（防误判可交易）。
    W2 = W2.mask(W.isna(), np.nan)
    return W2


def leave_one_out(holdings: dict, W: pd.DataFrame, leg_names, rf_m: pd.Series,
                  cost: float = COST, window=(WIN_START, WIN_END),
                  cap_cfg: p03.CapitalConfig | None = None) -> pd.DataFrame:
    """逐一剔腿 × 两版权重处理（均接 P03 资本账本，P1-1）。Δ = full - loo。

    ΔSharpe 为资本化 rf 超额夏普差（正=该腿有边际价值）；
    ΔMDD = MDD_full - MDD_loo：MDD 为负，Δ>0 表示剔腿后回撤更深（该腿减轻回撤）。
    """
    base, _, _ = evaluate_portfolio(holdings, W, rf_m, cost, window, cap_cfg)
    rows = [{"dropped_leg": "NONE(full)", "weight_mode": "full",
             "caliber": "total_capital",
             **{k: base[k] for k in _METRIC_KEYS},
             "delta_sharpe": 0.0, "delta_cagr": 0.0, "delta_mdd": 0.0,
             "delta_cvar95": 0.0, "delta_worst_month": 0.0}]
    for drop in leg_names:
        for mode in LOO_MODES:
            Wl = loo_weights(W, drop, mode)
            m, _, _ = evaluate_portfolio(holdings, Wl, rf_m, cost, window, cap_cfg)
            rows.append({
                "dropped_leg": drop, "weight_mode": mode,
                "caliber": "total_capital",
                **{k: m[k] for k in _METRIC_KEYS},
                "delta_sharpe": base["sharpe_rf_excess_STANDARD"] - m["sharpe_rf_excess_STANDARD"],
                "delta_cagr": base["port_cagr"] - m["port_cagr"],
                "delta_mdd": base["mdd"] - m["mdd"],
                "delta_cvar95": base["cvar95"] - m["cvar95"],
                "delta_worst_month": base["worst_month"] - m["worst_month"],
            })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 组件2：add-one-leg-at-a-time（canonical 顺序，renorm 权重）
# ----------------------------------------------------------------------
def add_one_weights(W: pd.DataFrame, included) -> pd.DataFrame:
    """仅保留 included 腿，按原 iv 相对比例归一到和1（单腿→权重1）。"""
    included = list(included)
    W2 = W.copy()
    for c in W2.columns:
        if c not in included:
            W2[c] = 0.0
    rs = W2.sum(axis=1)
    return W2.div(rs.where(rs > 0), axis=0)


def add_one(holdings: dict, W: pd.DataFrame, leg_names, rf_m: pd.Series,
            cost: float = COST, window=(WIN_START, WIN_END), order=None,
            cap_cfg: p03.CapitalConfig | None = None) -> pd.DataFrame:
    """从单腿起逐腿加入（均接 P03 资本账本，P1-1）。Δ = step_k - step_{k-1}。

    顺序依赖（canonical LEGS 顺序）；单腿基线亦报。order 可覆盖（玩具/置换用）。
    """
    order = list(leg_names) if order is None else list(order)
    rows = []
    prev = None
    for k in range(1, len(order) + 1):
        included = order[:k]
        Wa = add_one_weights(W, included)
        m, _, _ = evaluate_portfolio(holdings, Wa, rf_m, cost, window, cap_cfg)
        added = included[-1]
        row = {"step": k, "added_leg": added, "included_legs": "|".join(included),
               "n_legs": k, "caliber": "total_capital",
               **{kk: m[kk] for kk in _METRIC_KEYS}}
        if prev is None:
            row.update({"delta_sharpe": np.nan, "delta_cagr": np.nan,
                        "delta_mdd": np.nan, "delta_cvar95": np.nan})
        else:
            row.update({
                "delta_sharpe": m["sharpe_rf_excess_STANDARD"] - prev["sharpe_rf_excess_STANDARD"],
                "delta_cagr": m["port_cagr"] - prev["port_cagr"],
                "delta_mdd": m["mdd"] - prev["mdd"],
                "delta_cvar95": m["cvar95"] - prev["cvar95"],
            })
        rows.append(row)
        prev = m
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 组件3：多空分别归因（end_value - target 拆符号）
# ----------------------------------------------------------------------
def month_long_short(m: Month) -> dict:
    """单腿单月多/空/对冲贡献。c_i = end_value_i - target_i（每股已实现美元 P&L）。

    多头 = Σ_{target>0} c_i；空头 = Σ_{target<0} c_i；hedge = index_future 的 c。
    target==0 但 end!=0（中途建仓/ carried）按 end 符号归类。恒等式 long+short+hedge=total。
    """
    tgt, end = m.target, m.end_value
    keys = tgt.index.union(end.index)
    long = short = hedge = 0.0
    for k in keys:
        t = float(tgt.get(k, 0.0))
        e = float(end.get(k, 0.0))
        c = e - t
        if k == FUTURE_KEY:
            hedge += c
        elif t > 0:
            long += c
        elif t < 0:
            short += c
        elif e > 0:
            long += c
        elif e < 0:
            short += c
    return {"long_contrib": long, "short_contrib": short, "hedge_contrib": hedge,
            "stock_contrib": long + short, "total_contrib": long + short + hedge,
            "gross": float(m.gross)}


def per_stock_contrib(holdings: dict, W: pd.DataFrame, t: pd.Timestamp,
                      include_hedge: bool = False) -> pd.Series:
    """组合逐股贡献（跨腿按 permno 聚合，权重 w）。c_i = Σ_legs w*(end_i-target_i)。

    默认排除 index_future（期货对冲非个股，行业/市值分组不适用）。
    """
    row = W.loc[t]
    c: dict = {}
    for leg, w in row.items():
        if not np.isfinite(w) or w == 0:
            continue
        m = holdings[leg].get(t)
        if m is None:
            continue
        for k in m.target.index.union(m.end_value.index):
            if k == FUTURE_KEY and not include_hedge:
                continue
            ci = float(w) * (float(m.end_value.get(k, 0.0)) - float(m.target.get(k, 0.0)))
            c[k] = c.get(k, 0.0) + ci
    return pd.Series(c, dtype=float)


def long_short_attribution(holdings: dict, W: pd.DataFrame, leg_names,
                           cost: float = COST) -> pd.DataFrame:
    """逐形成月 × (每腿 + PORT) 多/空/对冲贡献（长表）。

    PORT 行 = Σ_legs w*leg 贡献（naive 加权和口径）。附 combined_net 与
    recon_gap = total_contrib - combined_net（信息项：净额化省费+carry时点+费用）。
    """
    det = combined_net(holdings, W, cost=cost, details=True)
    valid = det["net"].dropna().index
    recs = []
    for t in valid:
        row = W.loc[t]
        agg = {"long_contrib": 0.0, "short_contrib": 0.0, "hedge_contrib": 0.0,
               "stock_contrib": 0.0, "total_contrib": 0.0, "weighted_gross": 0.0}
        for leg in leg_names:
            w = float(row.get(leg, 0.0))
            if not np.isfinite(w) or w == 0:
                continue
            m = holdings[leg].get(t)
            if m is None:
                continue
            ls = month_long_short(m)
            recs.append({"date": t, "level": "leg", "leg": leg, "weight": w,
                         **{k: w * ls[k] for k in
                            ("long_contrib", "short_contrib", "hedge_contrib",
                             "stock_contrib", "total_contrib")},
                         "weighted_gross": w * ls["gross"]})
            for k in agg:
                agg[k] += w * ls[k] if k != "weighted_gross" else w * ls["gross"]
        cn = float(det.loc[t, "net"])
        recs.append({"date": t, "level": "PORT", "leg": "PORT", "weight": 1.0,
                     **agg, "combined_net": cn,
                     "recon_gap_informational": agg["total_contrib"] - cn})
    return pd.DataFrame(recs)


# ----------------------------------------------------------------------
# 组件4：风格归因（FF4 + 特征多空因子）+ 行业/市值分组
# ----------------------------------------------------------------------
def ff_monthly4(d) -> pd.DataFrame:
    """FF4 日度按自然月复利（mktrf/smb/hml/umd），PeriodIndex[M]。"""
    per = d.ff.index.to_period("M")
    return (1.0 + d.ff[FF4]).groupby(per).prod() - 1.0


def build_char_factor_nets(d) -> pd.DataFrame:
    """四个特征多空因子自然月 net（形成月标签，cost=0，next_close 时点安全）。

    低波/动量/质量/流动性，universe=top3000 等权十分位多空。重：加载特征面板。
    """
    from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3
    from factors import raw_momentum
    from fiveleg_variant_utils import decile_target as wdt

    g3 = all_chars_alpha3(d)
    me = d.rebal
    signals = {
        "lowvol": (ES3["low_vol"] * g3["low_vol"]).where(d.univ),
        "mom": raw_momentum(d).where(d.univ),
        "qual": (ES3["qmj_safety"] * g3["qmj_safety"]).where(d.univ),
        "liq": (ES3["amihud"] * g3["amihud"]).where(d.univ),
    }
    del g3
    gc.collect()
    empty = pd.Series(dtype=float)
    nets = {}
    for nm, sig in signals.items():
        targets = {}
        for t in me:
            if t in sig.index:
                targets[t] = wdt(sig.loc[t], d.univ.loc[t], d.close.columns,
                                 d.mcap.loc[t], "equal")
        book = target_book(d, lambda t, i: targets.get(t, empty), me, 0.0,
                           execution_prices=d.close, execution_clock="next_close")
        nets[nm] = leg_natural(book, cost=0.0)["net"]
        del book, targets
        gc.collect()
    return pd.DataFrame(nets)


def style_factor_frame(d, formation_index: pd.DatetimeIndex) -> pd.DataFrame:
    """风格因子帧，索引=实现月（与组合 excess 同窗 contemporaneous）。

    FF4 取实现月当月日历收益；特征因子取形成月(=实现月-1)自然月 net（其 P&L 实现于
    实现月）。两者逐行 contemporaneous，无前视（组合 excess 亦实现月）。
    """
    formation_index = pd.DatetimeIndex(formation_index)
    real = formation_index.to_period("M") + 1
    ffm = ff_monthly4(d)
    ff_part = ffm.reindex(real)                       # 实现月日历 FF
    char_nat = build_char_factor_nets(d)
    char_part = char_nat.reindex(formation_index)     # 形成月因子 net（实现于 real）
    out = pd.concat([ff_part.reset_index(drop=True),
                     char_part[CHAR_FACTORS].reset_index(drop=True)], axis=1)
    out.index = real.to_timestamp(how="end")
    out.columns = STYLE_FACTORS
    return out


def _nw_cov(A: np.ndarray, resid: np.ndarray, lag: int) -> np.ndarray:
    """Newey-West HAC 协方差（Bartlett 核）。A 含截距列。pinv 防共线奇异（umd~mom）。"""
    n, k = A.shape
    XtX_inv = np.linalg.pinv(A.T @ A)
    S = (A.T * (resid ** 2)) @ A
    for l in range(1, min(lag, n - 1) + 1):
        w = 1.0 - l / (lag + 1.0)
        for t in range(l, n):
            cross = np.outer(A[t] * resid[t], A[t - l] * resid[t - l])
            S += w * (cross + cross.T)
    return XtX_inv @ S @ XtX_inv


def style_regression(y_excess: pd.Series, X: pd.DataFrame) -> dict:
    """组合实现月超额 y 对风格因子 X 的 OLS（含截距 alpha）。

    返回 alpha(月)/alpha_annual_arith/各 β/R²/OLS t/Newey-West t/条件数/n。
    共线（umd~mom）由条件数提示；β 仍可由 lstsq 识别但方差放大（如实标注）。
    """
    y = pd.Series(y_excess).astype(float)
    X = X.reindex(y.index)
    ok = np.isfinite(y.values) & np.isfinite(X.values).all(axis=1)
    n = int(ok.sum())
    cols = list(X.columns)
    if n < len(cols) + 2:
        return {"n_style": n, "alpha_monthly": np.nan, "alpha_annual_arith": np.nan,
                "style_r2": np.nan, "cond_number": np.nan,
                **{f"beta_{c}": np.nan for c in cols},
                **{f"t_ols_{c}": np.nan for c in ["alpha"] + cols},
                **{f"t_nw_{c}": np.nan for c in ["alpha"] + cols}}
    yv = y.values[ok]
    A = np.column_stack([np.ones(n), X.values[ok]])
    coef = np.linalg.lstsq(A, yv, rcond=None)[0]
    resid = yv - A @ coef
    sst = float(np.sum((yv - yv.mean()) ** 2))
    r2 = 1.0 - float(resid @ resid) / sst if sst > 0 else np.nan
    cond = float(np.linalg.cond(A))
    # OLS t
    dof = n - A.shape[1]
    sigma2 = float(resid @ resid) / dof if dof > 0 else np.nan
    XtX_inv = np.linalg.pinv(A.T @ A)
    se_ols = np.sqrt(np.maximum(np.diag(XtX_inv) * sigma2, 0.0)) if sigma2 > 0 else np.full(A.shape[1], np.nan)
    t_ols = np.where(se_ols > 0, coef / se_ols, np.nan)
    # Newey-West t
    nw = _nw_cov(A, resid, NW_LAG)
    se_nw = np.sqrt(np.maximum(np.diag(nw), 0.0))
    t_nw = np.where(se_nw > 0, coef / se_nw, np.nan)
    names = ["alpha"] + cols
    out = {"n_style": n, "alpha_monthly": float(coef[0]),
           "alpha_annual_arith": float(coef[0] * 12.0), "style_r2": r2,
           "cond_number": cond}
    for j, c in enumerate(cols):
        out[f"beta_{c}"] = float(coef[j + 1])
    for j, nm in enumerate(names):
        out[f"t_ols_{nm}"] = float(t_ols[j])
        out[f"t_nw_{nm}"] = float(t_nw[j])
    return out


def cap_bucket(mcap_row: pd.Series, univ_row: pd.Series) -> pd.Series:
    """市值档（universe 内三分位：small/mid/large），仅用当月滞后市值（无前视）。"""
    m = mcap_row.where(univ_row & mcap_row.notna() & mcap_row.gt(0))
    if m.notna().sum() < 30:
        return pd.Series(index=mcap_row.index, dtype=object)
    q1, q2 = m.quantile([1 / 3, 2 / 3])
    lab = pd.Series(index=m.index, dtype=object)
    lab[m <= q1] = "small"
    lab[(m > q1) & (m <= q2)] = "mid"
    lab[m > q2] = "large"
    return lab.reindex(mcap_row.index)


def group_attribution(holdings: dict, W: pd.DataFrame, d, ind: pd.DataFrame,
                      rf_m: pd.Series, window=(WIN_START, WIN_END)) -> pd.DataFrame:
    """行业（as-of SIC2）/ 市值档分组贡献（主窗聚合）。

    逐股贡献 c_i（跨腿加权聚合）按当月行业/市值档分组求和。Σ组贡献 = 总逐股贡献
    （不含 hedge）。返回聚合表：group_type/group/n_months/total/mean/share。
    """
    port = combined_net(holdings, W, cost=COST).dropna()
    monthly = align_realized(port, rf_m)
    valid = monthly.loc[window_mask(monthly, *window), "formation_date"]
    valid = pd.DatetimeIndex(valid)
    ind = ind.reindex(index=d.rebal, columns=d.close.columns)
    rows = []
    for t in valid:
        if t not in d.rebal:
            continue
        c = per_stock_contrib(holdings, W, t)
        if c.empty:
            continue
        j = d.rebal.get_loc(t)
        sic = ind.loc[t].reindex(c.index)
        cap = cap_bucket(d.mcap.loc[t], d.univ.iloc[j]).reindex(c.index)
        for gt, lab in (("industry", sic), ("cap", cap)):
            grp = c.groupby(lab.fillna("UNKNOWN").values).sum()
            for g, v in grp.items():
                rows.append({"group_type": gt, "group": str(g), "contrib": float(v)})
    if not rows:
        return pd.DataFrame(columns=["group_type", "group", "n_months",
                                     "total_contrib", "mean_contrib", "share_of_total"])
    long = pd.DataFrame(rows)
    out = []
    for gt, sub in long.groupby("group_type"):
        tot = sub["contrib"].sum()
        agg = sub.groupby("group")["contrib"].agg(["sum", "count", "mean"])
        for g, r in agg.iterrows():
            out.append({"group_type": gt, "group": g, "n_months": int(r["count"]),
                        "total_contrib": float(r["sum"]), "mean_contrib": float(r["mean"]),
                        "share_of_total": float(r["sum"] / tot) if tot != 0 else np.nan})
    return pd.DataFrame(out).sort_values(["group_type", "total_contrib"],
                                         ascending=[True, False]).reset_index(drop=True)


# ----------------------------------------------------------------------
# 组件5：最差月逐股逐腿归因
# ----------------------------------------------------------------------
def worst_months(holdings: dict, W: pd.DataFrame, leg_names, rf_m: pd.Series,
                 d=None, ind: pd.DataFrame | None = None, n: int = WORST_N,
                 cost: float = COST, window=(WIN_START, WIN_END),
                 cap_cfg: p03.CapitalConfig | None = None) -> pd.DataFrame:
    """最差 n 月（按资本化 total_net，P1-1）：各腿贡献 + top 贡献股。

    PORT 行 = 资本化 total_net / excess_total（正式口径）；
    腿贡献 = w*leg_natural_net、股贡献 = 跨腿加权 c_i（end-target）均为
    **纯多空美元 P&L 分解**（caliber=pure_pnl_contrib，与 combined 差为
    净额化/费用/carry，信息项；不得与 PORT 资本化行直接加总）。
    """
    cfg = load_capital_config() if cap_cfg is None else cap_cfg
    led, _ = capital_ledger_frame(holdings, W, rf_m, cfg, cost)
    sub = led.loc[window_mask(led, *window)].copy()
    if len(sub) == 0:
        raise ValueError("worst_months: empty evaluation window")
    sub = sub.sort_values("total_net")
    worst = sub.head(min(n, len(sub)))
    leg_nat = leg_natural_frame(holdings, leg_names, cost)
    if ind is not None and d is not None:
        ind = ind.reindex(index=d.rebal, columns=d.close.columns)
    recs = []
    for rank, (_, mr) in enumerate(worst.iterrows(), start=1):
        t = pd.Timestamp(mr["formation_date"])
        rm = mr["realized_month"]
        recs.append({"realized_month": rm, "formation_date": t, "rank": rank,
                     "level": "PORT", "name": "PORT", "weight": 1.0,
                     "caliber": "total_capital",
                     "contrib": float(mr["total_net"]),
                     "excess": float(mr["excess_total"]),
                     "industry": "", "cap_bucket": ""})
        row = W.loc[t]
        for leg in leg_names:
            w = float(row.get(leg, 0.0))
            if not np.isfinite(w) or w == 0:
                continue
            ln = leg_nat[leg].get(t, np.nan)
            ls = month_long_short(holdings[leg][t]) if t in holdings[leg] else {}
            recs.append({"realized_month": rm, "formation_date": t, "rank": rank,
                         "level": "leg", "name": leg, "weight": w,
                         "caliber": "pure_pnl_contrib",
                         "contrib": w * float(ln) if np.isfinite(ln) else np.nan,
                         "long_contrib": w * ls.get("long_contrib", np.nan),
                         "short_contrib": w * ls.get("short_contrib", np.nan),
                         "hedge_contrib": w * ls.get("hedge_contrib", np.nan),
                         "industry": "", "cap_bucket": ""})
        c = per_stock_contrib(holdings, W, t)
        if c.empty:
            continue
        c = c.sort_values()
        picks = list(c.head(n).items()) + list(c.tail(n).items())
        seen = set()
        if ind is not None and d is not None and t in d.rebal:
            j = d.rebal.get_loc(t)
            sic = ind.loc[t]
            cap = cap_bucket(d.mcap.loc[t], d.univ.iloc[j])
        else:
            sic = cap = None
        for k, v in picks:
            if k in seen:
                continue
            seen.add(k)
            recs.append({"realized_month": rm, "formation_date": t, "rank": rank,
                         "level": "stock", "name": str(k), "weight": np.nan,
                         "caliber": "pure_pnl_contrib",
                         "contrib": float(v),
                         "industry": str(sic.get(k, "")) if sic is not None else "",
                         "cap_bucket": str(cap.get(k, "")) if cap is not None else ""})
    return pd.DataFrame(recs)


# ----------------------------------------------------------------------
# 组件6：同源腿聚类（相关矩阵 + 重复风险预算标记）
# ----------------------------------------------------------------------
def leg_correlation(leg_nets: pd.DataFrame, window_idx=None) -> tuple[pd.DataFrame, list, list]:
    """腿自然月收益 Pearson 相关矩阵（对称，对角1）。

    返回 (corr 矩阵, 标记对 [|ρ|>CORR_FLAG], 贪心聚类组)。
    贪心聚类：按 |ρ| 降序合并超阈值腿对（average-linkage 近似），识别同源风险预算。
    """
    X = leg_nets.dropna()
    if window_idx is not None:
        X = X.reindex(pd.DatetimeIndex(window_idx)).dropna()
    if len(X) < 3:
        raise ValueError("leg_correlation: too few common months")
    corr = X.corr()
    corr.index.name = "leg"
    corr.columns.name = "leg"
    legs = list(corr.columns)
    pairs = []
    for i in range(len(legs)):
        for j in range(i + 1, len(legs)):
            r = float(corr.iloc[i, j])
            pairs.append({"leg_a": legs[i], "leg_b": legs[j], "corr": r,
                          "abs_corr": abs(r), "flagged_duplicate_risk": abs(r) > CORR_FLAG})
    pairs.sort(key=lambda x: -x["abs_corr"])
    # 贪心聚类（union-find on |ρ|>阈值）
    parent = {l: l for l in legs}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for p in pairs:
        if p["flagged_duplicate_risk"]:
            ra, rb = find(p["leg_a"]), find(p["leg_b"])
            if ra != rb:
                parent[ra] = rb
    clusters: dict = {}
    for l in legs:
        clusters.setdefault(find(l), []).append(l)
    groups = [sorted(v) for v in clusters.values() if len(v) > 1]
    return corr, pairs, groups


# ----------------------------------------------------------------------
# 合成玩具（dry-run / 单元测试共用；手算可验证，不加载 CRSP）
# ----------------------------------------------------------------------
def toy_books_attr() -> dict:
    """2腿(A=close, B=open)×4形成月，多股多空，carry=0/internal=0 → gross=Σ(end-target)。

    A: target {x:0.5, y:-0.5}（多 x 空 y）。B: target {z:1.0}（纯多）。
    数字设计为手算封闭形式（见 toy_hand_loo_t1）。
    """
    ts = pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31", "2015-04-30"])
    # A 每股 end = target*(1+r)：r_x, r_y 逐月
    ax = [0.04, 0.00, 0.02, -0.04]
    ay = [-0.02, 0.02, -0.01, 0.04]   # y 空头：r_y>0 → 空头亏损
    bz = [0.01, -0.01, 0.03, -0.03]
    A, B = {}, {}
    for i, t in enumerate(ts):
        A[t] = Month(0.5 * ax[i] + (-0.5) * ay[i],
                     pd.Series({"x": 0.5, "y": -0.5}),
                     pd.Series({"x": 0.5 * (1 + ax[i]), "y": -0.5 * (1 + ay[i])}),
                     0.0, 0.0, 0.0, "close")
        B[t] = Month(bz[i], pd.Series({"z": 1.0}), pd.Series({"z": 1.0 + bz[i]}),
                     0.0, 0.0, 0.0, "open")
    return {"A": A, "B": B}


def toy_weights_attr() -> pd.DataFrame:
    books = toy_books_attr()
    idx = pd.DatetimeIndex(sorted(books["A"]))
    return pd.DataFrame({"A": 0.5, "B": 0.5}, index=idx)


def toy_rf_m_attr() -> pd.Series:
    """实现月 rf：形成 2015-01..04 → 实现 2015-02..05。"""
    return pd.Series([0.001, 0.002, 0.0015, 0.002, 0.001, 0.003],
                     index=pd.period_range("2015-01", periods=6, freq="M"))


def toy_hand_loo_t1() -> dict:
    """手算 t1（首月，无 carry/无 prior）leave-one-out 组合 net。cost=10bp。

    A gross=.5*.04+(-.5)*(-.02)=.02+.01=.03；B gross=.01。
    full(.5/.5): gross=.015+.005=.02; vol=.25+.25+.5=1.0; net=.02-.001=.019
    dropB renorm(A=1): gross=.03; vol=.5+.5=1.0; net=.03-.001=.029
    dropB freeze(A=.5): gross=.015; vol=.25+.25=.5; net=.015-.0005=.0145
    dropA renorm(B=1): gross=.01; vol=1.0; net=.01-.001=.009
    dropA freeze(B=.5): gross=.005; vol=.5; net=.005-.0005=.0045
    """
    return {"full": 0.019, "dropB_renorm": 0.029, "dropB_freeze": 0.0145,
            "dropA_renorm": 0.009, "dropA_freeze": 0.0045}


def toy_long_short_t1() -> dict:
    """手算 t1 多空拆分。A: long=0.5*.04=.02, short=(-.5)*(-.02)=.01。B: long=.01。

    PORT(w=.5/.5): long=.5*.02+.5*.01=.015; short=.5*.01=.005; hedge=0; total=.02。
    """
    return {"A_long": 0.02, "A_short": 0.01, "B_long": 0.01,
            "PORT_long": 0.015, "PORT_short": 0.005, "PORT_total": 0.02}


def toy_style_data() -> tuple[pd.Series, pd.DataFrame]:
    """合成风格回归：y = 0.005 + 1.5*f1 - 0.8*f2（无噪声 → β 精确可复）。"""
    idx = pd.period_range("2015-02", periods=6, freq="M").to_timestamp(how="end")
    rng = np.random.default_rng(5)
    f1 = pd.Series(rng.normal(0.01, 0.03, 6), index=idx)
    f2 = pd.Series(rng.normal(0.005, 0.02, 6), index=idx)
    X = pd.DataFrame({"mktrf": f1, "smb": f2})
    y = 0.005 + 1.5 * f1 - 0.8 * f2
    return y, X


def toy_ind_map(d_cols, rebal) -> pd.DataFrame:
    """合成 as-of 行业：x/z→SIC2=10，y→SIC2=20（玩具分组用）。"""
    ind = pd.DataFrame(np.nan, index=rebal, columns=d_cols)
    for c in d_cols:
        ind[c] = 20.0 if c == "y" else 10.0
    return ind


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
    names = list(tables) + ["p04_config.json"]
    _guard_outputs(outdir, names, force)
    for nm, df in tables.items():
        df.to_csv(outdir / nm, index=(nm == "leg_corr.csv"))
    (outdir / "p04_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[out] {outdir}", flush=True)


def _base_config(mode: str) -> dict:
    return {
        "version": VERSION, "mode": mode, "commit": _commit_hash(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
        "semantics": ("正式绩效=P03资本账本total_net(纯多空P&L+现金rf+proceeds+保证金利息"
                      "−融资−借券−基差,各入账一次)−实现月rf；LOO/add-one/风格回归y均资本化；"
                      "freeze释放现金经P03计息。逐股贡献=end_value-target(纯P&L分解,信息项对账)；"
                      "禁止纯多空P&L直接减rf(AGENT.md)"),
        "params": {"legs": LEGS, "cost": COST, "alloc": "iv", "warmup": WARMUP,
                   "reest": REEST, "vol_win": VOL_WIN, "leg_start": LEG_START,
                   "worst_n": WORST_N, "corr_flag": CORR_FLAG, "nw_lag": NW_LAG},
        "window": {"caliber": "实现月(label+1)", "start": WIN_START, "end": WIN_END,
                   "expected_n": EXPECTED_N},
        "loo_weight_assumption_NEEDS_ADJUDICATION": {
            "renorm": "其余腿归一到和1，保持总敞口=1，隔离构成/分散效应（主口径默认）",
            "freeze": "其余腿原iv值不变,被剔腿=0,总敞口<1;释放现金经P03赚rf(P1-1修复),隔离纯边际+去杠杆",
            "add_one": "含腿按原iv相对比例归一(单腿→1)；canonical LEGS顺序,顺序依赖",
            "default_primary": "renorm",
        },
        "style_factors": {
            "ff4": "Data/ff_factors_daily.parquet mktrf/smb/hml/umd 月复利(实现月)",
            "lowvol": "characteristics_alpha3.low_vol(252日std),信号=-low_vol,做多低波",
            "mom": "factors.raw_momentum(12-1),做多赢家;与umd共线(条件数提示)",
            "qual": "characteristics_alpha3.qmj_safety(AQR低beta+低杠杆),做多高安全",
            "liq": "characteristics_alpha3.amihud(21日|ret|/dollarvol),做多非流动",
            "construction": "top3000等权十分位多空,target_book next_close,cost=0(纯因子基准)",
            "regression": "组合实现月超额~FF4+4特征因子,OLS含截距alpha,R²,OLS/Newey-West(lag6)t",
        },
    }


# ----------------------------------------------------------------------
# dry-run（合成玩具，手算验证，不加载 CRSP）
# ----------------------------------------------------------------------
def run_dry(outdir: Path, force: bool) -> int:
    print("[dry] 合成玩具：4形成月×2腿(A close/B open)，不加载 CRSP", flush=True)
    books = toy_books_attr()
    W = toy_weights_attr()
    rf_m = toy_rf_m_attr()
    leg_names = ["A", "B"]
    t1 = W.index[0]

    # --- 组件1：leave-one-out 手算（t1 首月净敞口）---
    hand = toy_hand_loo_t1()
    full = combined_net(books, W, cost=COST)
    assert abs(full.loc[t1] - hand["full"]) < 1e-12, "full t1 net"
    for drop, mode, key in [("B", "renorm", "dropB_renorm"), ("B", "freeze", "dropB_freeze"),
                            ("A", "renorm", "dropA_renorm"), ("A", "freeze", "dropA_freeze")]:
        Wl = loo_weights(W, drop, mode)
        net = combined_net(books, Wl, cost=COST)
        assert abs(net.loc[t1] - hand[key]) < 1e-12, f"{key} t1 net"
        if mode == "renorm":
            rs = Wl.loc[t1].sum()
            assert abs(rs - 1.0) < 1e-12, "renorm weights sum to 1"
        else:
            keep = [c for c in leg_names if c != drop]
            assert abs(Wl.loc[t1, keep[0]] - W.loc[t1, keep[0]]) < 1e-12, "freeze keeps original"
            assert Wl.loc[t1, drop] == 0.0
    print(f"[dry] leave-one-out 手算(t1): {hand}  PASS", flush=True)

    loo = leave_one_out(books, W, leg_names, rf_m, window=(None, None))
    assert len(loo) == 1 + 2 * len(leg_names)   # full + 2腿×2版
    print(f"[dry] leave_one_out 表 {len(loo)} 行（full+2腿×renorm/freeze，P03资本化）  PASS", flush=True)

    # --- 组件1b：P1-1 资本化手算（t1，独立封闭形式，不调用 ledger_month）---
    # t1 净敞口：A(close) x+.25/y-.25，B(open) z+.5 → L=.75 S=.25 F=0。
    cfg_dry = load_capital_config()
    m_S = cfg_dry.margin_short
    L1, S1, rf1 = 0.75, 0.25, 0.002
    C1 = 1.0 - L1 - m_S * S1                      # B=0（need<0）
    interest1 = rf1 * (C1 + S1 + (m_S * S1 if cfg_dry.short_margin_earns_rf else 0.0))
    fee1 = sum(cfg_dry.monthly_bp(cfg_dry.borrow_tiers_bp[t])
               * S1 * (1.0 - cfg_dry.unborrowable_frac) * cfg_dry.short_mix[t]
               for t in cfg_dry.short_mix)
    unb1 = (cfg_dry.monthly_bp(cfg_dry.unborrowable_penalty_bp) * S1
            * cfg_dry.unborrowable_frac
            if cfg_dry.unborrowable_policy == "penalty" else 0.0)
    hand_total_t1 = hand["full"] + interest1 - fee1 - unb1
    metrics_cap, _, led_dry = evaluate_portfolio(books, W, rf_m, window=(None, None),
                                                 cap_cfg=cfg_dry)
    got_total_t1 = float(led_dry.loc[led_dry["formation_date"] == t1, "total_net"].iloc[0])
    assert abs(got_total_t1 - hand_total_t1) < 1e-12, (got_total_t1, hand_total_t1)
    # 经济语义反例：资本化 excess != 纯多空机械减 rf（dollar-neutral 部分 rf 只入账一次）。
    wrong_excess_t1 = hand["full"] - rf1
    got_excess_t1 = float(led_dry.loc[led_dry["formation_date"] == t1, "excess_total"].iloc[0])
    assert abs(got_excess_t1 - wrong_excess_t1) > 1e-9, "P1-1 counterexample failed"
    print(f"[dry] P03资本化手算(t1): total_net={got_total_t1:.10f}==手算；"
          f"机械减rf错误口径必不同  PASS", flush=True)

    # --- 组件2：add-one ---
    add = add_one(books, W, leg_names, rf_m, window=(None, None))
    assert len(add) == 2 and add.iloc[0]["n_legs"] == 1
    assert np.isnan(add.iloc[0]["delta_sharpe"])   # 单腿无 Δ
    print(f"[dry] add_one 表 {len(add)} 步（A→A+B）  PASS", flush=True)

    # --- 组件3：多空拆分手算 + 恒等式 ---
    hs = toy_long_short_t1()
    lsA = month_long_short(books["A"][t1])
    lsB = month_long_short(books["B"][t1])
    assert abs(lsA["long_contrib"] - hs["A_long"]) < 1e-12
    assert abs(lsA["short_contrib"] - hs["A_short"]) < 1e-12
    assert abs(lsB["long_contrib"] - hs["B_long"]) < 1e-12
    lsa = long_short_attribution(books, W, leg_names)
    port_t1 = lsa[(lsa["level"] == "PORT") & (lsa["date"] == t1)].iloc[0]
    assert abs(port_t1["long_contrib"] - hs["PORT_long"]) < 1e-12
    assert abs(port_t1["short_contrib"] - hs["PORT_short"]) < 1e-12
    assert abs(port_t1["total_contrib"] - hs["PORT_total"]) < 1e-12
    # 恒等式：long+short+hedge=total（所有行）
    resid = (lsa["long_contrib"] + lsa["short_contrib"] + lsa["hedge_contrib"]
             - lsa["total_contrib"]).abs().max()
    assert resid < 1e-12, f"long+short+hedge != total: {resid}"
    # 逐股贡献和 = stock_contrib（PORT）
    c = per_stock_contrib(books, W, t1)
    assert abs(c.sum() - port_t1["stock_contrib"]) < 1e-12
    print(f"[dry] 多空拆分手算(t1) + 恒等式 long+short+hedge=total (max resid {resid:.1e})  PASS",
          flush=True)

    # --- 组件4：风格回归 β 手算 ---
    y, X = toy_style_data()
    st = style_regression(y, X)
    assert abs(st["beta_mktrf"] - 1.5) < 1e-9, st["beta_mktrf"]
    assert abs(st["beta_smb"] - (-0.8)) < 1e-9, st["beta_smb"]
    assert abs(st["alpha_monthly"] - 0.005) < 1e-9, st["alpha_monthly"]
    assert abs(st["style_r2"] - 1.0) < 1e-9
    print(f"[dry] 风格回归 β 手算: mktrf={st['beta_mktrf']:.4f}(=1.5) "
          f"smb={st['beta_smb']:.4f}(=-0.8) alpha={st['alpha_monthly']:.4f}(=.005) "
          f"R2={st['style_r2']:.6f}  PASS", flush=True)
    style_betas = pd.DataFrame([{"series": "toy_PORT", **st}])

    # --- 组件4b：行业/市值分组（合成 d/ind）---
    from types import SimpleNamespace
    cols = pd.Index(["x", "y", "z"])
    rebal = W.index
    mcap = pd.DataFrame({"x": [100.0] * 4, "y": [50.0] * 4, "z": [200.0] * 4}, index=rebal)
    univ = pd.DataFrame(True, index=rebal, columns=cols)
    d_toy = SimpleNamespace(rebal=rebal, mcap=mcap, univ=univ, close=pd.DataFrame(index=rebal, columns=cols))
    ind_toy = toy_ind_map(cols, rebal)
    # 分组贡献和 = 总逐股贡献（逐月）
    for t in rebal:
        cc = per_stock_contrib(books, W, t)
        sic = ind_toy.loc[t].reindex(cc.index)
        gsum = cc.groupby(sic.values).sum().sum()
        assert abs(gsum - cc.sum()) < 1e-12
    print("[dry] 行业分组贡献和 = 总逐股贡献  PASS", flush=True)
    ind_totals: dict = {}
    for t in rebal:
        cc = per_stock_contrib(books, W, t)
        sic = ind_toy.loc[t].reindex(cc.index)
        for g, v in cc.groupby(sic.values).sum().items():
            ind_totals[str(g)] = ind_totals.get(str(g), 0.0) + float(v)
    grand = sum(ind_totals.values())
    group_attr = pd.DataFrame([
        {"group_type": "industry", "group": g, "n_months": len(rebal),
         "total_contrib": v, "mean_contrib": v / len(rebal),
         "share_of_total": v / grand if grand != 0 else np.nan}
        for g, v in sorted(ind_totals.items())])

    # --- 组件5：最差月（PORT 按资本化 total_net 排序，P1-1）---
    wm = worst_months(books, W, leg_names, rf_m, d=d_toy, ind=ind_toy, n=2,
                      window=(None, None), cap_cfg=cfg_dry)
    worst_t = pd.Timestamp(led_dry.sort_values("total_net").iloc[0]["formation_date"])
    assert pd.Timestamp(wm[wm["level"] == "PORT"].iloc[0]["formation_date"]) == worst_t
    assert (wm["level"] == "stock").any() and (wm["level"] == "leg").any()
    print(f"[dry] 最差月逐股逐腿: worst={worst_t.date()} {len(wm)} 行  PASS", flush=True)

    # --- 组件6：相关矩阵对称 ---
    leg_nets = leg_natural_frame(books, leg_names)
    corr, pairs, groups = leg_correlation(leg_nets)
    np.testing.assert_allclose(corr.values, corr.values.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(corr.values), 1.0, atol=1e-12)
    assert len(pairs) == 1   # 2腿→1对
    print(f"[dry] 腿相关矩阵对称/对角1: ρ(A,B)={pairs[0]['corr']:.4f}  PASS", flush=True)

    # --- 未来扰动不变过去逐月归因 ---
    books2 = toy_books_attr()
    tlast = W.index[-1]
    m = books2["A"][tlast]
    books2["A"][tlast] = Month(m.gross + 0.5, m.target * 2, m.end_value * 3,
                               m.internal_cost, m.internal_turnover, m.overnight_carry,
                               m.execution_clock)
    lsa2 = long_short_attribution(books2, W, leg_names)
    past = lsa[lsa["date"] < tlast]
    past2 = lsa2[lsa2["date"] < tlast]
    pd.testing.assert_frame_equal(past.reset_index(drop=True), past2.reset_index(drop=True))
    print("[dry] 未来扰动(末月A)不变过去逐月多空归因  PASS", flush=True)

    config = _base_config("dry-run-toy")
    config["note"] = "合成玩具账本，非生产数据；正式归因须全量模式经审查后运行"
    config["toy_legs"] = leg_names
    config["dry_checks"] = {
        "loo_hand_t1": hand, "long_short_hand_t1": hs,
        "capital_total_net_hand_t1": hand_total_t1,
        "capital_vs_mechanical_rf_diff_t1": got_excess_t1 - wrong_excess_t1,
        "style_beta_recovery": {"mktrf": st["beta_mktrf"], "smb": st["beta_smb"],
                                "alpha": st["alpha_monthly"], "r2": st["style_r2"]},
        "ls_identity_max_resid": float(resid),
        "corr_AB": pairs[0]["corr"],
        "future_perturbation_past_invariant": True,
    }
    tables = {
        "leave_one_out.csv": loo, "add_one.csv": add, "long_short_attr.csv": lsa,
        "style_betas.csv": style_betas, "worst_months.csv": wm,
        "leg_corr.csv": corr, "group_attr.csv": group_attr,
    }
    _write_outputs(outdir, tables, config, force)
    print("[dry] ALL PASS", flush=True)
    return 0


# ----------------------------------------------------------------------
# full（重：build_legs + 特征因子；审查通过后才允许运行，串行防 OOM）
# ----------------------------------------------------------------------
def run_full(outdir: Path, force: bool) -> int:
    from exp_combo_methods import build_legs, rolling_alloc   # noqa: E402
    from factors import prepare                                # noqa: E402
    from factor_fundamentals_ext import load_industry_map      # noqa: E402

    print("[1/7] build_legs(books=True)（重：CRSP 全量面板）...", flush=True)
    legs_all, cand, holdings = build_legs(books=True)
    leg_nets = leg_natural_frame(holdings, LEGS)
    l5 = leg_nets.loc[LEG_START:].dropna()
    print(f"      腿自然月 {len(l5)}: {l5.index[0].date()} .. {l5.index[-1].date()}", flush=True)

    print("[2/7] rolling_alloc iv + 组合基准（P03资本化）...", flush=True)
    W = rolling_alloc(l5, "iv", warmup=WARMUP, reest=REEST, vol_win=VOL_WIN)
    rf_m = rf_monthly(load_rf_daily())
    cap_cfg = load_capital_config()
    base, port, monthly = evaluate_portfolio(holdings, W, rf_m, cap_cfg=cap_cfg)
    n_win = int(window_mask(monthly).sum())
    if n_win != EXPECTED_N:
        print(f"[warn] 主窗实现月数 {n_win} != 预期 {EXPECTED_N}，请核查数据末端", flush=True)
    print(f"      基准 资本化rf超额夏普={base['sharpe_rf_excess_STANDARD']:.4f} "
          f"CAGR={base['port_cagr']:.4f} MDD={base['mdd']:.4f} n={n_win}", flush=True)

    print("[3/7] leave-one-out（renorm+freeze，均接P03）+ add-one ...", flush=True)
    loo = leave_one_out(holdings, W, LEGS, rf_m, cap_cfg=cap_cfg)
    add = add_one(holdings, W, LEGS, rf_m, cap_cfg=cap_cfg)

    print("[4/7] 多空分别归因 ...", flush=True)
    lsa = long_short_attribution(holdings, W, LEGS)

    print("[5/7] 风格因子构造 + 回归（y=资本化total_net−rf）+ 行业/市值分组...", flush=True)
    # 风格回归用主窗形成月（与组合 excess_total 同窗）。
    formation_win = pd.DatetimeIndex(
        monthly.loc[window_mask(monthly), "formation_date"])
    d = prepare(None, None, top_univ=3000)
    sf = style_factor_frame(d, formation_win)
    excess_realized = monthly.set_index("realized_month")["excess_total"]
    st = style_regression(excess_realized, sf)
    style_betas = pd.DataFrame([{"series": "PORT_fiveleg", "caliber": "total_capital", **st}])
    # 逐腿风格暴露（同窗）：单腿作为独立 $1 权益策略接同一 P03 配置（假设标注），
    # y = 单腿资本化 total_net − 实现月 rf（P1-1：不再用纯多空 net−rf）。
    for leg in LEGS:
        W_leg = pd.DataFrame({leg: 1.0},
                             index=pd.DatetimeIndex(sorted(holdings[leg])))
        led_leg, _ = capital_ledger_frame({leg: holdings[leg]}, W_leg, rf_m, cap_cfg)
        lm = led_leg.loc[window_mask(led_leg)]
        sl = style_regression(lm.set_index("realized_month")["excess_total"],
                              sf.reindex(lm["realized_month"]))
        style_betas = pd.concat([style_betas,
                                 pd.DataFrame([{"series": f"leg_{leg}",
                                                "caliber": "total_capital_standalone",
                                                **sl}])],
                                ignore_index=True)
    ind = load_industry_map(d.close.columns, d.rebal)
    group_attr = group_attribution(holdings, W, d, ind, rf_m)

    print("[6/7] 最差月逐股逐腿 + 腿相关聚类 ...", flush=True)
    # 复用同一 d（mcap/univ/rebal）供 worst_months 行业/市值档，避免二次 prepare（防 OOM）。
    wm = worst_months(holdings, W, LEGS, rf_m, d=d, ind=ind, n=WORST_N, cap_cfg=cap_cfg)
    del d, ind
    gc.collect()
    corr, pairs, groups = leg_correlation(leg_nets, window_idx=formation_win)

    print("[7/7] 落盘 ...", flush=True)
    config = _base_config("full")
    config["data"] = {
        "ff": {"path": str(FF_PATH), "sha256_16": _sha16(FF_PATH)},
        "crsp": "data_loader.load_crsp（运行时加载，版本随仓库 Data 目录）",
        "ipca_targets": "results/ipca_full_ols_holdings_20100101.csv(历史发布版 K*=9)",
        "industry": "Data/Compustat/raw/crsp_secinfo.parquet as-of SIC2(load_industry_map)",
        "char_factors": "characteristics_alpha3(RESTATED 基本面 qual/lev；CRSP 日频 lowvol/liq/mom)",
    }
    config["baseline_metrics"] = base
    config["n_window_months"] = n_win
    from dataclasses import asdict
    config["capital_config"] = asdict(cap_cfg)
    config["capital_estimate_flags"] = p03._estimate_flags()
    config["caliber_policy"] = {
        "formal": "基准/LOO/add-one/PORT风格回归/最差月PORT行 = P03 total_capital(PB)",
        "leg_style": "单腿独立$1权益资本化（ASSUMPTION，同一PB配置）",
        "diagnostic": "多空/逐股/行业/市值贡献与腿相关 = 纯多空美元P&L分解（不减rf）",
    }
    config["leg_corr_flagged_pairs"] = [p for p in pairs if p["flagged_duplicate_risk"]]
    config["leg_corr_clusters"] = groups
    config["style_collinearity_note"] = (
        f"条件数={st['cond_number']:.1f}；umd 与 mom 同源动量高度共线，β 方差放大，"
        "解释单个 β 须谨慎（联合暴露/R² 更稳健）")
    config["recon_note"] = (
        "逐股/多空贡献=end_value-target(含carry)；与 combined_net 差=订单净额化省费"
        "+carry归下月时点+internal/边界费，long_short_attr.csv recon_gap_informational 列如实报告")
    tables = {
        "leave_one_out.csv": loo, "add_one.csv": add, "long_short_attr.csv": lsa,
        "style_betas.csv": style_betas, "worst_months.csv": wm,
        "leg_corr.csv": corr, "group_attr.csv": group_attr,
    }
    _write_outputs(outdir, tables, config, force)
    print(loo[["dropped_leg", "weight_mode", "sharpe_rf_excess_STANDARD",
               "delta_sharpe", "delta_cagr", "delta_mdd"]].to_string(index=False), flush=True)
    print(f"[style] alpha(月)={st['alpha_monthly']:.5f} R2={st['style_r2']:.4f} "
          f"cond={st['cond_number']:.1f}", flush=True)
    print(f"[corr] 重复风险预算标记对: {config['leg_corr_flagged_pairs']}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="P0-4 完整边际归因")
    ap.add_argument("--dry-run", action="store_true", help="只跑合成玩具，不加载 CRSP")
    ap.add_argument("--force", action="store_true", help="显式允许覆盖本脚本先前落盘同名产物")
    ap.add_argument("--outdir", type=Path, default=None)
    args = ap.parse_args()
    if args.dry_run:
        return run_dry(args.outdir or HERE / "dryrun_p04", args.force)
    return run_full(args.outdir or HERE, args.force)


if __name__ == "__main__":
    raise SystemExit(main())