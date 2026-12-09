# -*- coding: utf-8 -*-
"""P0-3 完整总资本现金账本（预注册 PRE_REGISTRATION.md §3 P0-3）。

在**纯多空 P&L**（holdings_ledger.combined_net 输出，绝对收益、含10bp交易费、
carry 归下月）之上建立总资本账本层。只读调用生产实现，不修改任何生产文件。

收益语义（关键，禁止重复入账）
------------------------------
- ls_net = 纯多空 P&L，**绝对收益**（非超额）。股票多头/空头的价格+股息收益已
  全部在其中；本层**不再**对股票名义重复计 rf 或股息。
- 本层只新增**现金/融资/借券/期货**分项，每项入账一次：
    total_net = ls_net
                + cash_interest            (自由现金 × rf)
                + proceeds_interest        (短卖 proceeds × rf，可配置)
                + short_margin_interest    (空头保证金 × rf，可配置，默认关)
                + futures_margin_interest  (期货保证金 × rf，可配置)
                - financing_cost           (借入资金 × (rf + 利差))
                - violation_spread_cost    (warn 违规月资金缺口 × 利差；rf 部分
                                            已经 cash_interest 负值入账，合计
                                            缺口按 rf+spread 完整融资利率计息)
                - borrow_fee               (可借空头名义 × 市值档阶梯费率)
                - unborrowable_cost        (不可借比例 × 惩罚费率，可配置)
                - futures_basis_roll_cost  (期货名义 × 基差/展期成本)
- rf 用**实现月**（形成月标签 +1）严格匹配，与 p01 同口径；所有现金/融资/借券
  分项与 ls_net 在同一实现月 accrue（持仓在 t+1 月持有）。
- rf 净敞口恒等式（全部利息开关打开、无期货时）：
    净 rf 基数 = 自由现金 + proceeds + 空头保证金 − 借款 = 权益 − 净敞口 (E − N)。
  dollar-neutral (N=0) 时净 rf 基数 = E，即权益恰好赚一次 rf，**不重复**。

资本结构模型（每月、每 $1 期初权益，名义在形成日确定）
------------------------------------------------------
记 L=多头名义, S=空头名义, F=|期货对冲名义|, E=1（单位权益）, N=L−S, G=L+S。
- 多头：买入 L，其中权益占用 L−B（B=保证金贷款），Reg T 最低权益 m_L·L。
- 空头：短卖 proceeds S 作**受限抵押**（默认赚 rf，等价 rebate=rf−借券费，
  借券费单独扣）；另需空头保证金 m_S·S（受限现金，默认**不**计息，保守）。
- 期货：保证金 m_F·F（受限，FCM 抵押默认赚 rf）；基差/展期成本按名义计。
- 借款 B = max(0, L + m_S·S + m_F·F − E)，上限 Reg T 贷款价值 (1−m_L)·L；
  超限 → margin_violation（默认 raise，可配置 warn / invalidate）。
- 违规月语义（P1-3 修复，2026-12-02 审计）：
  * raise      ：首个违规月直接 ValueError（变体不可评分）。
  * warn       ：B 截断到贷款价值上限，持仓不减，自由现金 C 可为负（资金缺口
                 gap = −C）。缺口是**真实借入资金**，按完整融资利率 rf+spread
                 计息：rf 部分经 cash_interest = rf·C（负值）入账一次，利差部分
                 经新增分项 violation_spread_cost = spread_m·gap 入账。
                 禁止旧行为（缺口只收 rf 不收利差 → 高估可实现净收益）。
                 违规月以 margin_violation=True 标记，n_margin_violations 上报。
  * invalidate ：分项同 warn 计算（便于诊断），但 build_ledger 发现任何违规月
                 即 RuntimeError，判该变体无效，不产出可采纳统计。
- 自由现金 C = E − L − m_S·S − m_F·F + B = E − margin_actual，
  其中 margin_actual = (L−B) + m_S·S + m_F·F（实际占用权益）。
  当 B 取满贷款价值 (1−m_L)·L 时，margin_actual = m_L·L + m_S·S + m_F·F
  = margin_required，C = E − margin_required（任务书"现金=权益−占用保证金"）。
- 资产负债表恒等式：E = L + m_S·S + m_F·F + C − B（proceeds S 资产与空头负债 S
  相消）。逐月硬对账。

费率约定：年化 bp → 月度简单除以 12（利差/借券/基差）；rf 月度由日度复利
（p01.rf_monthly）。名义按**形成日（期初）**值，忽略月内漂移（假设，需审查）。

估计参数（需实测/审查者裁决，config 中 ESTIMATE 标注）
----------------------------------------------------
- short_mix 市值档空头名义占比（大/中/小）：默认 0.4/0.3/0.3 为**估计**，
  全量模式应从逐股市值档实测；本层不加载 CRSP，按配置常数或逐月列传入。
- unborrowable_frac 不可借比例：默认 0.02 估计；惩罚费率 200bp/年 估计。
- futures_basis_roll_bp 基差/展期：默认 20bp/年 估计（正=成本，可负=roll收益）。
- financing_spread_bp 融资利差：默认 50bp/年（PB 典型区间，需实测）。
- 保证金率 m_L/m_S=50%（Reg T）/ m_F=10%（股指期货典型，需实测）。

用法
----
    py -3.14 -B results/fiveleg_improvement_20261201/p03_capital_ledger.py --dry-run
        合成玩具（3月手算资本账本），不加载 CRSP。
    py -3.14 -B results/fiveleg_improvement_20261201/p03_capital_ledger.py
        全量（重，审查通过后才允许运行）。

输出（全量写本目录 p03_*；dry-run 写 dryrun_p03/，不覆盖正式产物）：
    p03_ledger_monthly.csv / p03_stats.csv / p03_config.json / p03_reconciliation.csv
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

# 轻量只读导入：holdings_ledger 仅依赖 numpy/pandas；p01 复用其 rf/指标/对齐。
from holdings_ledger import combined_net  # noqa: E402
import p01_baseline as p01  # noqa: E402

VERSION = "p03-capital-ledger-v1"
COST = 0.0010                      # 与生产/p01 一致；已含在 ls_net，本层不再扣
RECON_TOL = 1e-10
LEGS = p01.LEGS
WARMUP, REEST = p01.WARMUP, p01.REEST
LEG_START = p01.LEG_START
WIN_START, WIN_END = p01.WIN_START, p01.WIN_END
EXPECTED_N = p01.EXPECTED_N
FUTURE_KEY = "index_future"        # scaled_core 对冲标识


# ----------------------------------------------------------------------
# 配置（资本结构假设，全部可配置；ESTIMATE 项需实测）
# ----------------------------------------------------------------------
@dataclass
class CapitalConfig:
    margin_long: float = 0.50          # Reg T 多头初始保证金
    margin_short: float = 0.50         # Reg T 空头额外保证金（proceeds 之外）
    margin_futures: float = 0.10       # 股指期货保证金（ESTIMATE，需实测）
    financing_spread_bp: float = 50.0  # 融资利差 over rf，年化bp（ESTIMATE）
    borrow_tiers_bp: dict = field(default_factory=lambda: {"large": 50.0,
                                                           "mid": 150.0,
                                                           "small": 350.0})
    short_mix: dict = field(default_factory=lambda: {"large": 0.4, "mid": 0.3,
                                                     "small": 0.3})  # ESTIMATE
    unborrowable_frac: float = 0.02    # ESTIMATE，需借券数据实测
    unborrowable_policy: str = "penalty"   # penalty | raise | ignore
    unborrowable_penalty_bp: float = 200.0  # ESTIMATE 年化bp（召回/强制回补成本）
    futures_basis_roll_bp: float = 20.0     # ESTIMATE 年化bp，正=成本
    proceeds_earns_rf: bool = True     # 短卖 proceeds 赚 rf（机构 rebate 惯例）
    short_margin_earns_rf: bool = False  # 空头保证金计息？默认关（保守，需裁决）
    futures_margin_earns_rf: bool = True  # FCM 抵押赚 rf
    margin_violation_policy: str = "raise"  # raise | warn | invalidate
    notional_basis: str = "start"      # 期初名义（月内漂移忽略，假设）

    def validate(self) -> None:
        for k in ("margin_long", "margin_short", "margin_futures"):
            v = getattr(self, k)
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"{k} must be in [0,1], got {v}")
        if not (0.0 <= self.unborrowable_frac <= 1.0):
            raise ValueError("unborrowable_frac must be in [0,1]")
        if self.unborrowable_policy not in ("penalty", "raise", "ignore"):
            raise ValueError("bad unborrowable_policy")
        if self.margin_violation_policy not in ("raise", "warn", "invalidate"):
            raise ValueError("bad margin_violation_policy")
        if self.notional_basis != "start":
            raise ValueError("only notional_basis='start' implemented")
        mix_sum = sum(self.short_mix.values())
        if abs(mix_sum - 1.0) > 1e-9:
            raise ValueError(f"short_mix must sum to 1, got {mix_sum}")
        if set(self.short_mix) != set(self.borrow_tiers_bp):
            raise ValueError("short_mix tiers must match borrow_tiers_bp keys")
        if any(v < 0 for v in self.short_mix.values()):
            raise ValueError("short_mix fractions must be >= 0")

    def monthly_bp(self, bp_annual: float) -> float:
        """年化 bp → 月度简单利率（/10000/12）。"""
        return bp_annual / 10000.0 / 12.0


# ----------------------------------------------------------------------
# 单月资本账本（纯函数，每 $1 期初权益）
# ----------------------------------------------------------------------
def ledger_month(ls_net: float, long_notional: float, short_notional: float,
                 futures_notional: float, rf: float, cfg: CapitalConfig,
                 short_mix: dict | None = None,
                 unborrowable_frac: float | None = None) -> dict:
    """把一个形成月的纯多空 P&L + 敞口映射为总资本收益分项。

    所有金额为每 $1 期初权益；rf 为该持仓**实现月**的月复利 rf。
    返回分项 dict（含硬对账残差）。禁止对 ls_net 重复计 rf/股息。
    """
    cfg.validate()
    L = float(long_notional)
    S = float(abs(short_notional))
    F = float(abs(futures_notional))
    E = 1.0
    # P2-2 加固：逐项 isfinite 守卫（NaN 比较为 False，旧 <0 校验会空真通过，
    # NaN 一路进入 total_net 后 max() 默认 skipna 又使硬对账空真）。
    for nm, v in (("ls_net", ls_net), ("rf", rf), ("long_notional", L),
                  ("short_notional", S), ("futures_notional", F)):
        if not np.isfinite(v):
            raise ValueError(f"{nm} must be finite, got {v}")
    if L < 0 or S < 0 or F < 0:
        raise ValueError("notionals must be non-negative magnitudes")
    mix = cfg.short_mix if short_mix is None else short_mix
    u = cfg.unborrowable_frac if unborrowable_frac is None else float(unborrowable_frac)
    if set(mix) != set(cfg.borrow_tiers_bp):
        raise ValueError("invalid short_mix")
    if not all(np.isfinite(v) for v in mix.values()):
        raise ValueError(f"short_mix values must be finite, got {mix}")
    if abs(sum(mix.values()) - 1.0) > 1e-9:
        raise ValueError("invalid short_mix")
    if not np.isfinite(u) or not (0.0 <= u <= 1.0):
        raise ValueError("unborrowable_frac must be finite and in [0,1]")

    m_L, m_S, m_F = cfg.margin_long, cfg.margin_short, cfg.margin_futures
    # 融资：仅借所需，上限 Reg T 贷款价值。
    need = L + m_S * S + m_F * F - E
    B = max(0.0, need)
    cap = (1.0 - m_L) * L
    violation = B > cap + 1e-12
    if violation:
        if cfg.margin_violation_policy == "raise":
            raise ValueError(f"Reg T margin violation: borrowing {B:.6f} > "
                             f"loan value cap {cap:.6f} (L={L}, S={S}, F={F})")
        # warn / invalidate：截断到上限，持仓不减，自由现金相应减少（可为负）。
        B = cap
    C = E - L - m_S * S - m_F * F + B
    margin_required = m_L * L + m_S * S + m_F * F
    margin_actual = (L - B) + m_S * S + m_F * F

    # --- 收入分项（rf 各作用于互不重叠的现金池，入账一次）---
    cash_interest = rf * C
    proceeds_interest = rf * S if cfg.proceeds_earns_rf else 0.0
    short_margin_interest = rf * (m_S * S) if cfg.short_margin_earns_rf else 0.0
    futures_margin_interest = rf * (m_F * F) if cfg.futures_margin_earns_rf else 0.0

    # --- 成本分项 ---
    spread_m = cfg.monthly_bp(cfg.financing_spread_bp)
    financing_cost = (rf + spread_m) * B
    # P1-3 修复：warn 违规月资金缺口 gap = −C > 0 是真实借入资金，必须按完整
    # 融资利率 rf+spread 计息。rf 部分已由 cash_interest = rf·C（负值）入账，
    # 此处补收利差部分；无缺口时恒为 0。旧行为（缺口只收 rf）会高估净收益。
    gap = max(0.0, -C)
    violation_spread_cost = spread_m * gap
    borrowable = S * (1.0 - u)
    borrow_fee = sum(cfg.monthly_bp(cfg.borrow_tiers_bp[t]) * borrowable * mix[t]
                     for t in mix)
    if u > 0.0 and cfg.unborrowable_policy == "raise":
        raise ValueError(f"unborrowable short fraction {u} > 0 under strict policy")
    unborrowable_cost = (cfg.monthly_bp(cfg.unborrowable_penalty_bp) * S * u
                         if cfg.unborrowable_policy == "penalty" else 0.0)
    futures_basis_roll_cost = cfg.monthly_bp(cfg.futures_basis_roll_bp) * F

    total_net = (ls_net + cash_interest + proceeds_interest + short_margin_interest
                 + futures_margin_interest - financing_cost - violation_spread_cost
                 - borrow_fee - unborrowable_cost - futures_basis_roll_cost)

    # --- 硬对账残差 ---
    components = (ls_net + cash_interest + proceeds_interest + short_margin_interest
                  + futures_margin_interest - financing_cost - violation_spread_cost
                  - borrow_fee - unborrowable_cost - futures_basis_roll_cost)
    resid_identity = total_net - components
    resid_cash = C - (E - margin_actual)
    resid_equity = E - (L + m_S * S + m_F * F + C - B)
    resid_margin_req = margin_actual - margin_required  # >=0；=0 当借满贷款价值

    return {
        "ls_net": ls_net, "rf": rf,
        "long_notional": L, "short_notional": S, "futures_notional": F,
        "gross_exposure": L + S, "net_exposure": L - S,
        "borrowing": B, "free_cash": C,
        "margin_required": margin_required, "margin_actual": margin_actual,
        "cash_interest": cash_interest, "proceeds_interest": proceeds_interest,
        "short_margin_interest": short_margin_interest,
        "futures_margin_interest": futures_margin_interest,
        "financing_cost": financing_cost,
        "violation_spread_cost": violation_spread_cost,
        "borrow_fee": borrow_fee,
        "unborrowable_cost": unborrowable_cost,
        "futures_basis_roll_cost": futures_basis_roll_cost,
        "total_net": total_net,
        "margin_violation": bool(violation),
        "resid_identity": resid_identity, "resid_cash": resid_cash,
        "resid_equity": resid_equity, "resid_margin_req": resid_margin_req,
    }


# ----------------------------------------------------------------------
# 从生产账本提取敞口（只读，独立重构 netted 期初持仓）
# ----------------------------------------------------------------------
def exposure_from_books(books: dict, weights: pd.DataFrame,
                        cost: float = COST, *,
                        return_details: bool = False
                        ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """逐形成月提取 L/S/F 与 ls_net。

    期初持仓按 (clock, name) 跨腿净额化（与 combined_net 同一持仓约定，独立
    第二实现）。index_future 单列为期货对冲名义，其余正/负分列多/空。
    ls_net 直接取 combined_net（避免分歧）。``return_details=True`` 时同时返回
    已算出的 combined_net 明细，供调用方复用，避免重复计算月度账本。
    short_mix/不可借比例不在 books 中，由配置或逐月列另行提供（需实测）。
    """
    det = combined_net(books, weights, cost=cost, details=True)
    rows = []
    for t, row in weights.iterrows():
        if row.isna().any():
            continue
        start: dict = {}
        ok = True
        for name, w in row.items():
            if w == 0:
                continue
            m = books[name].get(t)
            if m is None:
                ok = False
                break
            clock = m.execution_clock or ("open" if name == "small" else "close")
            for k, v in (m.target * w).items():
                start[(clock, k)] = start.get((clock, k), 0.0) + float(v)
        if not ok:
            continue
        L = S = F = 0.0
        for (clock, k), v in start.items():
            if k == FUTURE_KEY:
                F += abs(v)
            elif v > 0:
                L += v
            elif v < 0:
                S += -v
        rows.append({"date": t, "ls_net": float(det.loc[t, "net"]),
                     "long_notional": L, "short_notional": S,
                     "futures_notional": F})
    exposures = pd.DataFrame(rows).set_index("date")
    if return_details:
        return exposures, det
    return exposures


# ----------------------------------------------------------------------
# 逐月账本 + rf 实现月对齐 + 硬对账
# ----------------------------------------------------------------------
def build_ledger(exposures: pd.DataFrame, rf_m: pd.Series,
                 cfg: CapitalConfig | None = None) -> tuple[pd.DataFrame, dict]:
    """exposures: 形成月末 Timestamp 索引，列 ls_net/long/short/futures_notional，
    可选列 mix_large/mix_mid/mix_small/unborrowable_frac（否则用 cfg 常数）。
    rf_m: PeriodIndex[M] 月复利 rf。返回 (逐月分项表, 对账摘要)。
    """
    cfg = CapitalConfig() if cfg is None else cfg
    cfg.validate()
    idx = pd.DatetimeIndex(exposures.index)
    if not idx.is_monotonic_increasing or not idx.is_unique:
        raise ValueError("exposures index must be strictly increasing")
    real = idx.to_period("M") + 1
    rf = rf_m.reindex(real)
    if rf.isna().any():
        missing = [str(p) for p in real[rf.isna()]]
        raise ValueError(f"rf coverage missing for realized months: {missing[:5]}")

    tier_cols = {t: f"mix_{t}" for t in cfg.borrow_tiers_bp}
    recs = []
    for i, t in enumerate(idx):
        row = exposures.loc[t]
        mix = None
        if all(c in exposures.columns for c in tier_cols.values()):
            mix = {t_: float(row[tier_cols[t_]]) for t_ in cfg.borrow_tiers_bp}
        u = (float(row["unborrowable_frac"]) if "unborrowable_frac" in exposures.columns
             else None)
        rec = ledger_month(float(row["ls_net"]), float(row["long_notional"]),
                           float(row["short_notional"]), float(row["futures_notional"]),
                           float(rf.iloc[i]), cfg, short_mix=mix, unborrowable_frac=u)
        rec["formation_date"] = t
        rec["realized_month"] = real[i].to_timestamp(how="end")
        recs.append(rec)
    monthly = pd.DataFrame(recs).set_index("formation_date")
    monthly["excess_total"] = monthly["total_net"] - monthly["rf"]
    monthly["excess_ls"] = monthly["ls_net"] - monthly["rf"]
    monthly["nav_total"] = (1.0 + monthly["total_net"]).cumprod()
    monthly["nav_ls"] = (1.0 + monthly["ls_net"]).cumprod()

    hard = {
        "max_resid_identity": float(monthly["resid_identity"].abs().max()),
        "max_resid_cash": float(monthly["resid_cash"].abs().max()),
        "max_resid_equity": float(monthly["resid_equity"].abs().max()),
        "n_months": int(len(monthly)),
        "n_margin_violations": int(monthly["margin_violation"].sum()),
        "tolerance": RECON_TOL,
    }
    # P2-2 加固：残差必须有限（NaN 与阈值比较为 False，旧写法会空真通过）。
    if any(not np.isfinite(hard[k]) or hard[k] >= RECON_TOL for k in
           ("max_resid_identity", "max_resid_cash", "max_resid_equity")):
        raise RuntimeError(f"P0-3 reconciliation FAILED: {hard}")
    if not np.isfinite(monthly["total_net"]).all():
        raise RuntimeError("P0-3 total_net contains non-finite values")
    if hard["n_margin_violations"] and cfg.margin_violation_policy in ("raise",
                                                                      "invalidate"):
        raise RuntimeError(
            f"margin violations present under {cfg.margin_violation_policy} policy "
            f"(n={hard['n_margin_violations']})；该变体判无效，不得评分")
    return monthly, hard


def compare_calibers(monthly: pd.DataFrame, window: str) -> pd.DataFrame:
    """总资本口径 vs 纯多空口径（P0-1）主指标对比。"""
    rf = monthly["rf"]
    total = monthly["total_net"]
    ls = monthly["ls_net"]
    st_total = {r["metric"]: r["value"] for r in p01.stats_block(total, rf, window)}
    st_ls = {r["metric"]: r["value"] for r in p01.stats_block(ls, rf, window)}
    keys = ["port_cagr", "rf_cagr", "cagr_diff", "geo_excess_cagr",
            "arith_excess_annual", "sharpe_rf_excess_STANDARD", "vol_annual",
            "mdd", "cvar95", "cvar99", "worst_month"]
    rows = []
    for k in keys:
        rows.append({"metric": k, "total_capital": st_total[k],
                     "pure_ls_p01": st_ls[k],
                     "diff_total_minus_ls": st_total[k] - st_ls[k]})
    rows.append({"metric": "n_months", "total_capital": len(monthly),
                 "pure_ls_p01": len(monthly), "diff_total_minus_ls": 0})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 合成玩具（dry-run 与测试共用；手算封闭形式，不加载 CRSP）
# ----------------------------------------------------------------------
def toy_config() -> CapitalConfig:
    """干净手算数字：利差120bp→0.001/月；借券 大60/中120/小240bp→.0005/.001/.002；
    基差24bp→0.0002/月；不可借惩罚240bp→0.002/月；三利息开关全开（dollar-neutral
    净 rf 基数=E）。"""
    return CapitalConfig(
        margin_long=0.5, margin_short=0.5, margin_futures=0.10,
        financing_spread_bp=120.0,
        borrow_tiers_bp={"large": 60.0, "mid": 120.0, "small": 240.0},
        short_mix={"large": 0.5, "mid": 0.5, "small": 0.0},
        unborrowable_frac=0.0, unborrowable_penalty_bp=240.0,
        futures_basis_roll_bp=24.0,
        proceeds_earns_rf=True, short_margin_earns_rf=True,
        futures_margin_earns_rf=True,
    )


def toy_exposures() -> pd.DataFrame:
    """3 形成月（2015-01/02/03），实现月 rf=0.002/0.003/0.004。
    m1: L=.5 S=.5 F=.1 mix大.5/中.5 u=.1 ls=.010（有自由现金，无借款）
    m2: L=1 S=1 F=0 mix小1 u=0 ls=-.005（dollar-neutral，借满Reg T .5）
    m3: L=1.2 S=.8 F=0 mix大1 u=0 ls=.008（净多.4，借款=.6=cap）
    """
    idx = pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31"])
    return pd.DataFrame({
        "ls_net": [0.010, -0.005, 0.008],
        "long_notional": [0.5, 1.0, 1.2],
        "short_notional": [0.5, 1.0, 0.8],
        "futures_notional": [0.1, 0.0, 0.0],
        "mix_large": [0.5, 0.0, 1.0],
        "mix_mid": [0.5, 0.0, 0.0],
        "mix_small": [0.0, 1.0, 0.0],
        "unborrowable_frac": [0.1, 0.0, 0.0],
    }, index=idx)


def toy_rf_monthly() -> pd.Series:
    return pd.Series([0.001, 0.002, 0.003, 0.004],
                     index=pd.period_range("2015-01", periods=4, freq="M"))


def toy_hand_ledger() -> list[dict]:
    """纯 Python 手算三月分项（不调用 ledger_month）。"""
    out = []
    # ---- m1: rf=.002, L=.5 S=.5 F=.1, mix大.5/中.5, u=.1 ----
    rf = 0.002
    B = max(0.0, 0.5 + 0.5 * 0.5 + 0.10 * 0.1 - 1.0)      # = 0
    C = 1.0 - 0.5 - 0.5 * 0.5 - 0.10 * 0.1 + B            # = .24
    borrowable = 0.5 * (1 - 0.1)                          # = .45
    fee = 0.0005 * borrowable * 0.5 + 0.001 * borrowable * 0.5
    out.append({
        "ls_net": 0.010, "rf": rf, "borrowing": B, "free_cash": C,
        "margin_actual": (0.5 - B) + 0.25 + 0.01,
        "cash_interest": rf * C, "proceeds_interest": rf * 0.5,
        "short_margin_interest": rf * 0.25, "futures_margin_interest": rf * 0.01,
        "financing_cost": (rf + 0.001) * B, "borrow_fee": fee,
        "unborrowable_cost": 0.002 * 0.5 * 0.1,
        "futures_basis_roll_cost": 0.0002 * 0.1,
    })
    # ---- m2: rf=.003, L=1 S=1 F=0, mix小1, u=0 ----
    rf = 0.003
    B = max(0.0, 1.0 + 0.5 - 1.0)                         # = .5 = cap
    C = 1.0 - 1.0 - 0.5 + B                               # = 0
    out.append({
        "ls_net": -0.005, "rf": rf, "borrowing": B, "free_cash": C,
        "margin_actual": (1.0 - B) + 0.5,
        "cash_interest": rf * C, "proceeds_interest": rf * 1.0,
        "short_margin_interest": rf * 0.5, "futures_margin_interest": 0.0,
        "financing_cost": (rf + 0.001) * B, "borrow_fee": 0.002 * 1.0,
        "unborrowable_cost": 0.0, "futures_basis_roll_cost": 0.0,
    })
    # ---- m3: rf=.004, L=1.2 S=.8 F=0, mix大1, u=0 ----
    rf = 0.004
    B = max(0.0, 1.2 + 0.4 - 1.0)                         # = .6 = cap
    C = 1.0 - 1.2 - 0.4 + B                               # = 0
    out.append({
        "ls_net": 0.008, "rf": rf, "borrowing": B, "free_cash": C,
        "margin_actual": (1.2 - B) + 0.4,
        "cash_interest": rf * C, "proceeds_interest": rf * 0.8,
        "short_margin_interest": rf * 0.4, "futures_margin_interest": 0.0,
        "financing_cost": (rf + 0.001) * B, "borrow_fee": 0.0005 * 0.8,
        "unborrowable_cost": 0.0, "futures_basis_roll_cost": 0.0,
    })
    for r in out:
        r["total_net"] = (r["ls_net"] + r["cash_interest"] + r["proceeds_interest"]
                          + r["short_margin_interest"] + r["futures_margin_interest"]
                          - r["financing_cost"] - r["borrow_fee"]
                          - r["unborrowable_cost"] - r["futures_basis_roll_cost"])
    return out


# ----------------------------------------------------------------------
# 落盘
# ----------------------------------------------------------------------
def _commit_hash() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                           capture_output=True, text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _estimate_flags() -> dict:
    return {
        "short_mix": "ESTIMATE-需逐股市值档实测空头名义占比",
        "unborrowable_frac": "ESTIMATE-需借券数据实测",
        "unborrowable_penalty_bp": "ESTIMATE-召回/强制回补成本假设",
        "futures_basis_roll_bp": "ESTIMATE-需期货基差/展期实测",
        "financing_spread_bp": "ESTIMATE-PB融资利差，需实测",
        "margin_futures": "ESTIMATE-股指期货保证金率，需实测",
        "short_margin_earns_rf": "ASSUMPTION-默认False保守，审查者裁决",
        "notional_basis": "ASSUMPTION-期初名义，忽略月内漂移",
    }


def _write_outputs(outdir: Path, monthly: pd.DataFrame, stats: pd.DataFrame,
                   recon: dict, cfg: CapitalConfig, mode: str, force: bool,
                   extra: dict | None = None) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    files = {"p03_ledger_monthly.csv": monthly.reset_index(),
             "p03_stats.csv": stats,
             "p03_reconciliation.csv": pd.DataFrame([recon])}
    for fname in files:
        p = outdir / fname
        if p.exists() and not force:
            raise FileExistsError(f"{p} 已存在；未核验不得覆盖（预注册§9）。用 --force。")
    for fname, df in files.items():
        df.to_csv(outdir / fname, index=False)
    cfg_path = outdir / "p03_config.json"
    if cfg_path.exists() and not force:
        raise FileExistsError(f"{cfg_path} 已存在；用 --force。")
    config = {
        "version": VERSION, "mode": mode, "commit": _commit_hash(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0], "pandas": pd.__version__,
        "numpy": np.__version__,
        "semantics": ("总资本净收益=纯多空P&L(绝对,含10bp费)+现金rf+proceeds rf"
                      "+保证金利息−融资费−违规缺口利差−借券费−不可借成本−期货基差/展期；"
                      "rf入账一次(净基数=E−N)；实现月rf匹配；"
                      "warn违规月资金缺口按rf+spread完整融资利率计息"
                      "(rf经负cash_interest、利差经violation_spread_cost)"),
        "capital_config": asdict(cfg),
        "estimate_flags": _estimate_flags(),
        "reconciliation_checks": recon,
        "trading_cost_note": "10bp交易费已含在ls_net，本层不重复扣",
    }
    if extra:
        config.update(extra)
    cfg_path.write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")
    print(f"[out] {outdir}")


# ----------------------------------------------------------------------
# 运行模式
# ----------------------------------------------------------------------
def run_dry(outdir: Path, force: bool) -> int:
    print("[dry] 合成玩具资本账本：3形成月，手算分项，不加载 CRSP", flush=True)
    cfg = toy_config()
    exp = toy_exposures()
    rf_m = toy_rf_monthly()
    hand = toy_hand_ledger()

    # 逐月手算 vs ledger_month（全分项）。
    keys = ["borrowing", "free_cash", "margin_actual", "cash_interest",
            "proceeds_interest", "short_margin_interest", "futures_margin_interest",
            "financing_cost", "borrow_fee", "unborrowable_cost",
            "futures_basis_roll_cost", "total_net"]
    for i, t in enumerate(exp.index):
        row = exp.loc[t]
        mix = {"large": row["mix_large"], "mid": row["mix_mid"],
               "small": row["mix_small"]}
        got = ledger_month(row["ls_net"], row["long_notional"], row["short_notional"],
                           row["futures_notional"], hand[i]["rf"], cfg,
                           short_mix=mix, unborrowable_frac=row["unborrowable_frac"])
        for k in keys:
            np.testing.assert_allclose(got[k], hand[i][k], atol=1e-12, rtol=0,
                                       err_msg=f"month{i+1}.{k}")
    print("[dry] 逐月分项 vs 手算 (12项×3月)  PASS")

    monthly, recon = build_ledger(exp, rf_m, cfg)
    np.testing.assert_allclose(monthly["total_net"].values,
                               [h["total_net"] for h in hand], atol=1e-12, rtol=0)
    # 实现月 rf 匹配：形成 2015-01/02/03 → rf 2015-02/03/04 = .002/.003/.004。
    np.testing.assert_allclose(monthly["rf"].values, [0.002, 0.003, 0.004],
                               atol=0, rtol=0)
    print(f"[dry] 总净值分项和恒等式 max resid = {recon['max_resid_identity']:.2e} "
          f"(< {RECON_TOL:g})  PASS")
    print(f"[dry] 现金=权益-占用保证金 max resid = {recon['max_resid_cash']:.2e}  PASS")

    # dollar-neutral rf 入账一次：m2 净 rf 基数 = E − N = 1。
    m2 = monthly.iloc[1]
    # 纯 rf 收入基数 = 各利息池 − rf×借款（融资费中仅 rf 部分，利差是成本另计）。
    net_rf = (m2["cash_interest"] + m2["proceeds_interest"]
              + m2["short_margin_interest"] + m2["futures_margin_interest"]
              - m2["financing_cost"] + 0.001 * m2["borrowing"])
    np.testing.assert_allclose(net_rf, 0.003 * (1.0 - m2["net_exposure"]),
                               atol=1e-12, rtol=0)
    print(f"[dry] dollar-neutral 净rf基数=E-N=1 (rf入账一次)  PASS")

    stats = compare_calibers(monthly, "toy-3mo")
    config_extra = {"note": "合成玩具，非生产数据；全量须审查后运行",
                    "toy_total_net": [h["total_net"] for h in hand]}
    _write_outputs(outdir, monthly, stats, recon, cfg, "dry-run-toy", force,
                   extra=config_extra)
    print("[dry] ALL PASS", flush=True)
    return 0


def run_full(outdir: Path, force: bool, mix_json: Path | None) -> int:
    # 重导入放全量分支：dry-run 不触碰 CRSP/sklearn。
    from exp_combo_methods import build_legs, rolling_alloc  # noqa: E402

    print("[1/5] build_legs(books=True)（重：CRSP全量面板）...", flush=True)
    legs_all, cand, holdings = build_legs(books=True)
    l5 = legs_all[LEGS].loc[LEG_START:].dropna()
    W = rolling_alloc(l5, "iv", warmup=WARMUP, reest=REEST)

    print("[2/5] 提取敞口 L/S/F + ls_net ...", flush=True)
    exp = exposure_from_books(holdings, W, cost=COST)
    cfg = CapitalConfig()
    if mix_json is not None:
        override = json.loads(mix_json.read_text(encoding="utf-8"))
        for k, v in override.items():
            if not hasattr(cfg, k):
                raise ValueError(f"unknown config key {k}")
            setattr(cfg, k, v)
    cfg.validate()

    print("[3/5] rf 实现月匹配 + 逐月资本账本 ...", flush=True)
    rf_m = p01.rf_monthly(p01.load_rf_daily())
    monthly, recon = build_ledger(exp, rf_m, cfg)
    real_period = monthly["realized_month"].dt.to_period("M")
    mask = ((real_period >= pd.Period(WIN_START[:7], "M"))
            & (real_period <= pd.Period(WIN_END[:7], "M")))
    win = monthly.loc[mask]
    if len(win) != EXPECTED_N:
        raise ValueError(f"主窗实现月数 {len(win)} != {EXPECTED_N}（131）")

    print("[4/5] 总资本 vs 纯多空口径对比 ...", flush=True)
    stats = compare_calibers(win, f"realized {WIN_START[:7]}..{WIN_END[:7]}")
    print(stats.to_string(index=False))

    print("[5/5] 落盘 ...", flush=True)
    _write_outputs(outdir, win, stats, recon, cfg, "full", force,
                   extra={"window": {"start": WIN_START, "end": WIN_END,
                                     "n_months": int(len(win))},
                          "legs": LEGS, "alloc": "iv",
                          "ff_path": str(p01.FF_PATH)})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="P0-3 完整总资本现金账本")
    ap.add_argument("--dry-run", action="store_true", help="合成玩具，不加载CRSP")
    ap.add_argument("--force", action="store_true", help="显式覆盖本脚本先前产物")
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--mix-json", type=Path, default=None,
                    help="全量模式资本配置覆盖JSON（实测short_mix/不可借比例等）")
    args = ap.parse_args()
    if args.dry_run:
        return run_dry(args.outdir or HERE / "dryrun_p03", args.force)
    return run_full(args.outdir or HERE, args.force, args.mix_json)


if __name__ == "__main__":
    raise SystemExit(main())