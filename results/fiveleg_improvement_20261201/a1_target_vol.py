# -*- coding: utf-8 -*-
"""A1 组合级目标波动（预注册 PRE_REGISTRATION.md §4 第二批 / trial_registry A1-1）。

在**五腿纯多空基准**（build_legs books + rolling_alloc iv + combined_net）之上施加
组合级 target-vol 杠杆 overlay，并接入 P0-3 总资本账本计现金 rf/保证金/融资/借券。
只读调用生产实现与 p01/p03，不修改任何生产文件。**本脚本默认不启动全量回测**
（预注册§6：审查通过后才允许 run_full）。

收益语义（关键，禁止重复入账）
------------------------------
- ls_net = combined_net 输出 = **绝对**纯多空 P&L（含10bp交易费、carry 归下月）。
- 杠杆施加方式：W'_t = k_t × W_t（腿权重整体缩放），ls_net' = combined_net(books, W')。
  **不是**解析 k×ls_net：缩放权重后生产账本自动对杠杆变动产生的订单收 10bp 费，
  carry/(1+net) 归一分母也随缩放变化 → ls_net' 与 k×ls_net 有小额差异（信息项报告）。
- 期初名义 L/S/F 对权重**严格线性**：exposure_from_books(books, k×W) 的 L'/S'/F'
  = k×L/S/F（跨腿净额化是线性运算）。run_cell 逐月硬校验（rtol 1e-12）。
- 总资本净收益 = p03.build_ledger(ls_net', L', S', F', rf实现月, CapitalConfig)：
  现金rf + proceeds rf + 保证金利息 − 融资(rf+利差)×B − 借券 − 不可借 − 基差展期。
  rf 入账一次（净基数 E−N），本层不再对 ls_net 重复扣 rf/股息/10bp。
- 主指标：总资本 rf 超额标准夏普 = sqrt(12)*mean(total−rf)/std(total−rf, ddof=1)，
  rf 用**实现月**（形成月标签+1）日度复利严格匹配（p01 口径）。

波动估计与 PIT（审查重点）
--------------------------
- sigma_hat_t 只用**已实现**日频组合收益 ≤ t（daily.loc[:t]，与生产
  momentum_targetvol.realized_vol 同约定）。形成日 t 收盘决策，新杠杆作用于
  t 形成的账本（次日收盘/开盘成交，t+2 起 earning）→ 决策时信息集严格已知。
- 日频组合收益 = **代理序列**：跨腿净额化后的期初合并目标（含 index_future=mktrf），
  经生产 fiveleg_variant_utils.daily_returns_from_targets（execution_lag=1）重构。
  仅用于 sigma 估计，**绝不**用于收益入账（收益权威 = combined_net）。
  近似：small 腿 next_open 成交在代理中按 next_close 处理（≤1日错位，ASSUMPTION）；
  代理月聚合与 combined_net 的相关性/波动比在全量模式作信息项校验。
- sigma 基于**无杠杆基准**组合（k=1），杠杆不进入自身波动估计（无反馈回路）。
- 估计器：window（trailing 窗 std×sqrt252）/ ewma（halflife 63）/
  max_short_long（max(短窗60, 长窗252)）/ stress_max（当前窗与**历史最差**窗波动
  取大 = expanding max，PIT）/ shrink（向 expanding 长期均值收缩，lambda=0.5）。
- min_obs=60（生产 momentum_targetvol 约定）：日频代理自 2015-01 组合成立起，
  前 ~3 个月 sigma NaN → 杠杆=1（warmup），所有 cell 共享同一 warmup。

杠杆决策与缓冲
--------------
- desired_t = min(target_vol / sigma_hat_t, cap)；sigma NaN → k=1（warmup）。
- 月度调整 + 相对缓冲：|desired − k_prev| ≤ band×k_prev → 不调（k=k_prev），
  否则 k=desired。band 默认 0.10（10%），敏感性 0.00/0.20。warmup 杠杆 1.0 作为
  首个有效月的 k_prev 参与缓冲。允许 k<1（高波动去杠杆），无下限（ASSUMPTION）。

融资盈亏平衡点
--------------
- total_net(spread) = total_net(spread0) − (spread−spread0)/120000 × B（B 与利差无关）。
- 算术盈亏平衡：mean(excess)=0 → spread_be = spread0 + 120000×mean(excess0)/mean(B)
  （封闭形式）。几何盈亏平衡：geo_excess_cagr(spread)=0，二分法（单调递减）。
- mean(B)=0（无借款）→ 融资无关，盈亏平衡 = NaN（note 标注）。

保证金制度（需裁决）
--------------------
- 主口径 = PB 机构保证金 15%/15%（与 p03_pb 验收产物一致，锚点夏普 1.3662）。
  dollar-neutral 净额账本 L≈0.54/S≈0.55 → k≤~6 才触 Reg T 型贷款上限，帽 2.5 可行。
- Reg T 50/50 仅作**可行性诊断**（逐月 need>cap 计数，不重跑账本）：净额账本
  k≤~1.8 可行，帽 2.0/2.5 部分月超限 → 如实报告 regT_violation_months。

压力期
------
- 预注册 2008/2020/2022。**2008 不在样本**（books 自 2010、组合自 2015-01）→
  a1_stress.csv 中 n_months=0、status=OUT_OF_SAMPLE，如实标注不伪造。
- 补充窗 2015-08..2016-02、2018-10..2018-12（supplementary，非预注册）。

稀疏网格（预注册§8：粗网格先行，报曲面非只最优）
------------------------------------------------
- 主网格 27 cell：target{5,7.5,10%} × cap{1.5,2,2.5} × window{60,126,252}。
- 变体面板 4 cell（参考点 7.5%/2.0/126）：ewma / max_short_long / stress_max / shrink。
- 缓冲敏感性 2 cell（参考点）：band 0.00 / 0.20。基准 1 cell（k=1）。共 34。
- 有平台才细化（本脚本不自动细化；细化须另预注册）。

用法
----
    py -3.14 -B results/fiveleg_improvement_20261201/a1_target_vol.py --dry-run
        合成玩具（手算 sigma/杠杆/缓冲/融资/盈亏平衡），不加载 CRSP。
    py -3.14 -B results/fiveleg_improvement_20261201/a1_target_vol.py
        全量（重，审查通过后才允许运行；串行防 OOM）。

输出（全量写本目录 a1_*；dry-run 写 dryrun_a1/，不覆盖正式产物；--force 显式覆盖）：
    a1_grid.csv / a1_monthly.csv / a1_stress.csv / a1_surface.csv / a1_config.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

# 轻量只读导入（numpy/pandas 级，不触发 CRSP/sklearn）。
from holdings_ledger import combined_net  # noqa: E402
from fiveleg_variant_utils import daily_returns_from_targets  # noqa: E402
import p01_baseline as p01  # noqa: E402
import p03_capital_ledger as p03  # noqa: E402

VERSION = "a1-target-vol-v1"
COST = p01.COST
LEGS = p01.LEGS
WARMUP, REEST = p01.WARMUP, p01.REEST
LEG_START = p01.LEG_START
WIN_START, WIN_END = p01.WIN_START, p01.WIN_END
EXPECTED_N = p01.EXPECTED_N
RECON_TOL = 1e-10
SQRT252 = float(np.sqrt(252.0))

TARGETS = (0.05, 0.075, 0.10)
CAPS = (1.5, 2.0, 2.5)
WINDOWS = (60, 126, 252)
REF_TARGET, REF_CAP, REF_WINDOW = 0.075, 2.0, 126
BAND_DEFAULT = 0.10
ESTIMATORS = ("window", "ewma", "max_short_long", "stress_max", "shrink")

# 压力窗（实现月口径）。2008 不在样本 → OUT_OF_SAMPLE 如实标注。
STRESS_WINDOWS = {
    "2008-09_2009-06": ("2008-09", "2009-06", "pre_registered"),
    "2020-02_2020-06": ("2020-02", "2020-06", "pre_registered"),
    "2022-01_2022-12": ("2022-01", "2022-12", "pre_registered"),
    "2015-08_2016-02": ("2015-08", "2016-02", "supplementary"),
    "2018-10_2018-12": ("2018-10", "2018-12", "supplementary"),
}

# p03_pb 验收锚点（同管线同数据应复现；软校验）。
PB_ANCHOR = {"sharpe_total": 1.3662483821428273, "cagr_total": 0.06244440393676953,
             "source": "p03_pb/p03_stats.csv (commit 7563246, 131月)"}


# ----------------------------------------------------------------------
# 配置
# ----------------------------------------------------------------------
@dataclass
class TargetVolConfig:
    target_vol: float = 0.075        # 年化目标波动
    cap: float = 2.0                 # 杠杆帽
    window: int = 126                # trailing 日频窗（交易日）
    estimator: str = "window"        # window|ewma|max_short_long|stress_max|shrink
    band: float = 0.10               # 相对缓冲：|d-k_prev|<=band*k_prev 不调
    ewma_halflife: int = 63          # EWMA 半衰期（日，ASSUMPTION/选择）
    short_window: int = 60           # max_short_long 短窗
    long_window: int = 252           # max_short_long 长窗
    shrink_lambda: float = 0.5       # 向长期均值收缩权重
    min_obs: int = 60                # 最少日频观测（生产 momentum_targetvol 约定）
    warmup_leverage: float = 1.0     # sigma NaN 期杠杆

    def validate(self) -> None:
        if not (self.target_vol > 0.0):
            raise ValueError("target_vol must be > 0")
        if not (self.cap > 0.0):
            raise ValueError("cap must be > 0")
        if not (isinstance(self.window, int) and self.window >= 20):
            raise ValueError("window must be int >= 20")
        if self.estimator not in ESTIMATORS:
            raise ValueError(f"estimator must be one of {ESTIMATORS}")
        if not (0.0 <= self.band < 1.0):
            raise ValueError("band must be in [0,1)")
        if not (0.0 <= self.shrink_lambda <= 1.0):
            raise ValueError("shrink_lambda must be in [0,1]")
        if self.ewma_halflife <= 0 or self.min_obs < 20:
            raise ValueError("ewma_halflife must be > 0 and min_obs >= 20")
        if not (0 < self.short_window < self.long_window):
            raise ValueError("require 0 < short_window < long_window")
        if self.warmup_leverage <= 0:
            raise ValueError("warmup_leverage must be > 0")

    def signature(self) -> tuple:
        """sigma 缓存键（与 target/cap/band 无关）。"""
        return (self.estimator, self.window, self.ewma_halflife, self.short_window,
                self.long_window, self.shrink_lambda, self.min_obs)


def pb_capital_config(spread_bp: float = 50.0) -> p03.CapitalConfig:
    """主口径 PB 机构保证金（与 p03_pb 验收配置一致；spread 默认 50bp ESTIMATE）。"""
    return p03.CapitalConfig(
        margin_long=0.15, margin_short=0.15, margin_futures=0.10,
        financing_spread_bp=spread_bp,
        proceeds_earns_rf=True, short_margin_earns_rf=True,
        futures_margin_earns_rf=True, margin_violation_policy="raise",
    )


# ----------------------------------------------------------------------
# 已实现波动（PIT：仅 ≤t）与杠杆日程（缓冲）
# ----------------------------------------------------------------------
def realized_vol_daily(daily: pd.Series, decisions: pd.DatetimeIndex,
                       cfg: TargetVolConfig) -> pd.Series:
    """每个形成日 t 的已实现年化波动：仅用 daily.loc[:t]（≤t，PIT）。

    window: tail(window).std(ddof=1)*sqrt252（生产 realized_vol 同约定）。
    ewma:   hist.ewm(halflife, adjust=True).std() 末值*sqrt252。
    max_short_long: max(tail(short).std, tail(long).std)*sqrt252。
    stress_max: max(当前窗, 历史最差窗) = base.expanding().max()（含当前，PIT）。
    shrink: (1-lambda)*base + lambda*base.expanding().mean()（长期均值，PIT）。
    观测 < min_obs → NaN（warmup）。
    """
    cfg.validate()
    s = pd.Series(daily).dropna().sort_index()
    idx = pd.DatetimeIndex(s.index)
    if not idx.is_monotonic_increasing or not idx.is_unique:
        raise ValueError("daily index must be strictly increasing")
    decisions = pd.DatetimeIndex(decisions)
    base: dict = {}
    for t in decisions:
        hist = s.loc[:t]                      # 严格 ≤t：未来收益不可见
        if len(hist) < cfg.min_obs:
            base[t] = np.nan
            continue
        if cfg.estimator == "ewma":
            v = float(hist.ewm(halflife=cfg.ewma_halflife, adjust=True).std().iloc[-1])
        elif cfg.estimator == "max_short_long":
            v = max(float(hist.tail(cfg.short_window).std(ddof=1)),
                    float(hist.tail(cfg.long_window).std(ddof=1)))
        else:
            v = float(hist.tail(cfg.window).std(ddof=1))
        base[t] = v * SQRT252
    out = pd.Series(base, index=decisions, name="sigma_hat")
    if cfg.estimator == "stress_max":
        out = out.expanding(min_periods=1).max()
    elif cfg.estimator == "shrink":
        lr = out.expanding(min_periods=1).mean()
        out = (1.0 - cfg.shrink_lambda) * out + cfg.shrink_lambda * lr
    return out


def leverage_schedule(sigma: pd.Series, cfg: TargetVolConfig) -> pd.DataFrame:
    """目标波动杠杆 + 相对缓冲。返回 k/desired/adjusted/valid（同 sigma 索引）。

    desired = min(target/sigma, cap)；sigma NaN → k=warmup(1.0)。
    |desired − k_prev| ≤ band×k_prev → 持有 k_prev（缓冲区内不调）。
    k_prev 初值 = warmup_leverage（首个有效月也参与缓冲）。
    """
    cfg.validate()
    k_prev = cfg.warmup_leverage
    recs = []
    for t, sv in sigma.items():
        sv = float(sv)
        if not np.isfinite(sv) or sv <= 0.0:
            k, d, adj, valid = cfg.warmup_leverage, np.nan, False, False
        else:
            d = min(cfg.target_vol / sv, cfg.cap)
            if abs(d - k_prev) <= cfg.band * k_prev:
                k, adj = k_prev, False
            else:
                k, adj = d, True
            valid = True
        k_prev = k
        recs.append({"date": t, "k": k, "desired": d, "adjusted": adj, "valid": valid})
    return pd.DataFrame(recs).set_index("date")


# ----------------------------------------------------------------------
# 日频组合代理（仅用于 sigma；收益权威 = combined_net）
# ----------------------------------------------------------------------
def combined_start_targets(books: dict, weights: pd.DataFrame) -> dict:
    """逐形成月跨腿净额化期初合并目标（按 name 求和，跨 clock 合并）。

    与 p03.exposure_from_books 同一持仓约定，但**跨执行时钟合并**（代理近似：
    small next_open 按 next_close 处理，≤1日错位，仅影响 sigma 估计）。
    index_future 保留原键（日频面板中映射 mktrf）。
    """
    out: dict = {}
    for t, row in weights.iterrows():
        if row.isna().any():
            continue
        agg: dict = {}
        ok = True
        for name, w in row.items():
            if w == 0:
                continue
            m = books[name].get(t)
            if m is None:
                ok = False
                break
            for k, v in (m.target * w).items():
                agg[k] = agg.get(k, 0.0) + float(v)
        if ok:
            out[t] = pd.Series(agg, dtype=float)
    return out


def build_daily_proxy(targets: dict, ret_panel: pd.DataFrame,
                      mktrf_daily: pd.Series, formations: pd.DatetimeIndex) -> pd.Series:
    """生产 daily_returns_from_targets（execution_lag=1）重构日频组合代理。

    ret_panel: CRSP tot_ret 日频面板（列=permno）；index_future 列 = mktrf
    （reindex 到面板日历，缺失填 0，与生产 _delayed_market 同约定）。
    代理收益 = pnl/nav（权益日收益），持仓月内漂移、执行日再平衡到 target×nav。
    """
    panel = ret_panel.copy()
    panel["index_future"] = (pd.Series(mktrf_daily).reindex(panel.index)
                             .fillna(0.0).astype(float))
    return daily_returns_from_targets(targets, panel, pd.DatetimeIndex(formations),
                                      execution_lag=1)


def proxy_monthly_check(proxy: pd.Series, det_base: pd.DataFrame) -> dict:
    """信息项：代理月聚合 vs combined_net（实现月对齐）相关/波动比。非硬闸门。"""
    pm = (1.0 + proxy).groupby(proxy.index.to_period("M")).prod() - 1.0
    base = det_base["net"].dropna()
    base_real = pd.Series(base.values, index=base.index.to_period("M") + 1)
    common = pm.index.intersection(base_real.index)
    if len(common) < 12:
        return {"n_common": int(len(common)), "corr": np.nan, "vol_ratio": np.nan}
    a, b = pm.reindex(common), base_real.reindex(common)
    corr = float(a.corr(b))
    vr = float(a.std(ddof=1) / b.std(ddof=1)) if b.std(ddof=1) > 0 else np.nan
    return {"n_common": int(len(common)), "corr": corr, "vol_ratio": vr}


# ----------------------------------------------------------------------
# 融资盈亏平衡 / Reg T 诊断 / 压力窗
# ----------------------------------------------------------------------
def financing_breakeven(win: pd.DataFrame, spread0_bp: float) -> dict:
    """使 rf 超额=0 的融资利差（年化 bp over rf）。

    算术：mean(total−rf)=0 封闭形式。几何：geo_excess_cagr=0 二分（单调递减）。
    total(spread) = total0 − (spread−spread0)/120000×B；B 与利差无关。
    mean(B)=0 → 融资无关 → NaN + note。
    """
    B = win["borrowing"].to_numpy(dtype=float)
    rf = win["rf"].to_numpy(dtype=float)
    tot0 = win["total_net"].to_numpy(dtype=float)
    n = len(win)
    mB = float(B.mean()) if n else 0.0
    out = {"mean_borrowing": mB, "breakeven_spread_bp_arith": np.nan,
           "breakeven_spread_bp_geo": np.nan, "breakeven_note": ""}
    if n == 0 or mB <= 1e-14:
        out["breakeven_note"] = "no_borrowing_financing_irrelevant"
        return out
    e0 = tot0 - rf
    out["breakeven_spread_bp_arith"] = float(spread0_bp + 120000.0 * e0.mean() / mB)

    def geo(sp: float) -> float:
        tot = tot0 - (sp - spread0_bp) / 120000.0 * B
        if np.any(1.0 + tot <= 0.0):
            return -1.0
        return float((np.prod(1.0 + tot) / np.prod(1.0 + rf)) ** (12.0 / n) - 1.0)

    lo, hi = -2000.0, 30000.0
    glo, ghi = geo(lo), geo(hi)
    if glo <= 0.0:
        out["breakeven_spread_bp_geo"] = lo
        out["breakeven_note"] = "geo_excess<=0_even_at_-2000bp"
    elif ghi >= 0.0:
        out["breakeven_spread_bp_geo"] = hi
        out["breakeven_note"] = "geo_excess>0_even_at_30000bp"
    else:
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if geo(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        out["breakeven_spread_bp_geo"] = float(0.5 * (lo + hi))
    return out


def regT_violation_months(exp_win: pd.DataFrame) -> int:
    """Reg T 50/50 可行性诊断（不重跑账本）：need = L+0.5S+0.1F−1 > cap = 0.5L。"""
    need = (exp_win["long_notional"] + 0.5 * exp_win["short_notional"]
            + 0.1 * exp_win["futures_notional"] - 1.0)
    cap = 0.5 * exp_win["long_notional"]
    return int((need > cap + 1e-12).sum())


def stress_rows(cell_id: str, win: pd.DataFrame, k: pd.Series,
                spread0_bp: float = 50.0) -> list[dict]:
    """压力窗（实现月口径）：杠杆/融资/回撤/盈亏平衡。2008 不在样本如实标注。"""
    real = win["realized_month"].dt.to_period("M")
    rows = []
    for name, (s, e, fam) in STRESS_WINDOWS.items():
        mask = (real >= pd.Period(s, "M")) & (real <= pd.Period(e, "M"))
        sub = win.loc[mask]
        row = {"cell_id": cell_id, "window": name, "family": fam,
               "n_months": int(len(sub))}
        if len(sub) == 0:
            row["status"] = ("OUT_OF_SAMPLE_books_start_2010"
                             if name.startswith("2008") else "no_months_in_window")
            row.update({"mean_leverage": np.nan, "financing_cost_sum": np.nan,
                        "financing_cost_mean": np.nan, "borrow_fee_mean": np.nan,
                        "cum_total": np.nan, "geo_excess": np.nan,
                        "mdd_window": np.nan, "worst_month": np.nan,
                        "breakeven_spread_bp_arith": np.nan})
            rows.append(row)
            continue
        kk = k.reindex(sub.index)
        be = financing_breakeven(sub, spread0_bp)
        row.update({
            "status": "ok",
            "mean_leverage": float(kk.mean()),
            "financing_cost_sum": float(sub["financing_cost"].sum()),
            "financing_cost_mean": float(sub["financing_cost"].mean()),
            "borrow_fee_mean": float(sub["borrow_fee"].mean()),
            "cum_total": float((1.0 + sub["total_net"]).prod() - 1.0),
            "geo_excess": float(((1.0 + sub["total_net"]).prod()
                                 / (1.0 + sub["rf"]).prod()) ** (12.0 / len(sub)) - 1.0),
            "mdd_window": p01.max_drawdown(sub["total_net"]),
            "worst_month": float(sub["total_net"].min()),
            "breakeven_spread_bp_arith": be["breakeven_spread_bp_arith"],
        })
        rows.append(row)
    return rows


# ----------------------------------------------------------------------
# 单 cell 运行（dry-run 与全量共用同一代码路径）
# ----------------------------------------------------------------------
def run_cell(cell_id: str, family: str, books: dict, W: pd.DataFrame,
             exp_base: pd.DataFrame, det_base: pd.DataFrame, daily_proxy: pd.Series,
             rf_m: pd.Series, tv_cfg: TargetVolConfig | None,
             cap_cfg: p03.CapitalConfig, expected_n: int | None, window_label: str,
             sigma_cache: dict | None = None) -> tuple[dict, pd.DataFrame, list[dict]]:
    """一个 (target, cap, window, estimator, band) cell 的完整账本+指标。

    tv_cfg=None → 无杠杆基准 k=1。返回 (grid行, 逐月表, 压力行)。
    硬校验：缩放敞口线性 L'/S'/F'=k×L/S/F；p03 账本对账；主窗月数。
    """
    formations = exp_base.index
    if tv_cfg is None:
        sigma = pd.Series(np.nan, index=formations, name="sigma_hat")
        sched = pd.DataFrame({"k": 1.0, "desired": np.nan, "adjusted": False,
                              "valid": False}, index=formations)
        k = sched["k"]
        Wk = W.loc[formations]
        det_k = det_base.loc[formations]
        exp_k = exp_base
    else:
        tv_cfg.validate()
        key = tv_cfg.signature()
        if sigma_cache is not None and key in sigma_cache:
            sigma = sigma_cache[key]
        else:
            sigma = realized_vol_daily(daily_proxy, formations, tv_cfg)
            if sigma_cache is not None:
                sigma_cache[key] = sigma
        sched = leverage_schedule(sigma, tv_cfg)
        k = sched["k"]
        Wk = W.loc[formations].mul(k, axis=0)
        det_k = combined_net(books, Wk, cost=COST, details=True)
        exp_k = p03.exposure_from_books(books, Wk, cost=COST)
        # 硬校验：期初名义对权重严格线性（净额化是线性运算）。
        for c in ("long_notional", "short_notional", "futures_notional"):
            np.testing.assert_allclose(exp_k[c].values, (k * exp_base[c]).values,
                                       rtol=1e-12, atol=1e-12,
                                       err_msg=f"{cell_id}: exposure linearity {c}")

    monthly, recon = p03.build_ledger(exp_k, rf_m, cap_cfg)
    real = monthly["realized_month"].dt.to_period("M")
    mask = ((real >= pd.Period(WIN_START[:7], "M"))
            & (real <= pd.Period(WIN_END[:7], "M")))
    win = monthly.loc[mask]
    if expected_n is not None and len(win) != expected_n:
        raise ValueError(f"{cell_id}: 主窗实现月数 {len(win)} != {expected_n}")
    win = win.copy()
    kw = k.reindex(win.index)

    st_t = {r["metric"]: r["value"] for r in p01.stats_block(win["total_net"], win["rf"], window_label)}
    st_l = {r["metric"]: r["value"] for r in p01.stats_block(win["ls_net"], win["rf"], window_label)}
    be = financing_breakeven(win, cap_cfg.financing_spread_bp)
    exp_win = exp_k.reindex(win.index)
    base_ls = exp_base["ls_net"].reindex(win.index)
    to_k = det_k["turnover"].reindex(win.index)
    valid = sched["valid"].reindex(win.index)
    adj = sched["adjusted"].reindex(win.index)

    row = {
        "cell_id": cell_id, "family": family,
        "target_vol": tv_cfg.target_vol if tv_cfg else np.nan,
        "cap": tv_cfg.cap if tv_cfg else np.nan,
        "window": tv_cfg.window if tv_cfg else np.nan,
        "estimator": tv_cfg.estimator if tv_cfg else "none",
        "band": tv_cfg.band if tv_cfg else np.nan,
        "margin_regime": f"PB{cap_cfg.margin_long:g}/{cap_cfg.margin_short:g}",
        "financing_spread_bp": cap_cfg.financing_spread_bp,
        "n_months": int(len(win)),
        "mean_leverage": float(kw.mean()), "median_leverage": float(kw.median()),
        "max_leverage": float(kw.max()), "min_leverage": float(kw.min()),
        "lev_turnover_annual": float(kw.diff().abs().sum() * 12.0 / len(win)),
        "buffer_hold_frac": float((~adj[valid]).mean()) if valid.any() else np.nan,
        "sharpe_total": st_t["sharpe_rf_excess_STANDARD"],
        "sharpe_ls": st_l["sharpe_rf_excess_STANDARD"],
        "cagr_total": st_t["port_cagr"], "cagr_ls": st_l["port_cagr"],
        "rf_cagr": st_t["rf_cagr"], "cagr_diff_total": st_t["cagr_diff"],
        "geo_excess_total": st_t["geo_excess_cagr"],
        "arith_excess_annual_total": st_t["arith_excess_annual"],
        "vol_total": st_t["vol_annual"], "vol_ls": st_l["vol_annual"],
        "mdd_total": st_t["mdd"], "mdd_ls": st_l["mdd"],
        "cvar95_total": st_t["cvar95"], "cvar99_total": st_t["cvar99"],
        "worst_month_total": st_t["worst_month"], "skew_total": st_t["skew"],
        "longest_recovery_total": st_t["longest_recovery_months"],
        "turnover_mean": float(to_k.mean()), "turnover_annual": float(to_k.mean() * 12.0),
        "turnover_base_mean": float(det_base["turnover"].reindex(win.index).mean()),
        "financing_cost_annual": float(win["financing_cost"].mean() * 12.0),
        "borrow_fee_annual": float(win["borrow_fee"].mean() * 12.0),
        "financing_drag_bp_on_equity": float(win["financing_cost"].mean() * 12.0 * 10000.0),
        "mean_borrowing": be["mean_borrowing"],
        "mean_free_cash": float(win["free_cash"].mean()),
        "mean_gross": float(win["gross_exposure"].mean()),
        "breakeven_spread_bp_arith": be["breakeven_spread_bp_arith"],
        "breakeven_spread_bp_geo": be["breakeven_spread_bp_geo"],
        "breakeven_note": be["breakeven_note"],
        "regT_violation_months": regT_violation_months(exp_win),
        "ls_gap_vs_k_base_mean_abs": float((win["ls_net"] - kw * base_ls).abs().mean()),
        "max_resid_identity": recon["max_resid_identity"],
    }

    mon = win.reset_index()
    mon.insert(0, "cell_id", cell_id)
    mon["sigma_hat"] = sigma.reindex(win.index).values
    mon["leverage"] = kw.values
    mon["desired_leverage"] = sched["desired"].reindex(win.index).values
    mon["adjusted"] = adj.values
    mon["turnover"] = to_k.values
    stresses = stress_rows(cell_id, win, k, cap_cfg.financing_spread_bp)
    return row, mon, stresses


def default_cells(band: float = BAND_DEFAULT) -> list[tuple]:
    """稀疏网格：基准1 + 主网格27 + 变体4 + 缓冲敏感性2 = 34 cell。"""
    cells: list[tuple] = [("BASE", "baseline", None)]
    for tgt in TARGETS:
        for cap in CAPS:
            for win in WINDOWS:
                cid = f"TV{tgt * 100:g}_C{cap:g}_W{win}"
                cells.append((cid, "grid", TargetVolConfig(target_vol=tgt, cap=cap,
                                                           window=win, band=band)))
    ref = dict(target_vol=REF_TARGET, cap=REF_CAP, window=REF_WINDOW, band=band)
    cells.append(("VAR_EWMA_hl63", "variant",
                  TargetVolConfig(estimator="ewma", **ref)))
    cells.append(("VAR_MAXSL_60_252", "variant",
                  TargetVolConfig(estimator="max_short_long", **ref)))
    cells.append(("VAR_STRESSMAX", "variant",
                  TargetVolConfig(estimator="stress_max", **ref)))
    cells.append(("VAR_SHRINK_l0.5", "variant",
                  TargetVolConfig(estimator="shrink", **ref)))
    cells.append(("BAND_0.00", "band", TargetVolConfig(band=0.0, **{k: v for k, v in ref.items() if k != "band"})))
    cells.append(("BAND_0.20", "band", TargetVolConfig(band=0.20, **{k: v for k, v in ref.items() if k != "band"})))
    return cells


SURFACE_METRICS = ("sharpe_total", "cagr_diff_total", "mdd_total",
                   "breakeven_spread_bp_arith", "mean_leverage")


def run_grid(cells: list[tuple], books: dict, W: pd.DataFrame,
             daily_proxy: pd.Series, rf_m: pd.Series, cap_cfg: p03.CapitalConfig,
             expected_n: int | None, window_label: str) -> tuple:
    """跑全部 cell（基准先行），返回 (grid, monthly, stress, surface)。"""
    exp_base = p03.exposure_from_books(books, W, cost=COST)
    det_base = combined_net(books, W, cost=COST, details=True)
    if not exp_base.index.equals(det_base["net"].dropna().index):
        raise RuntimeError("exposure/combined_net valid-month index mismatch")
    sigma_cache: dict = {}
    rows, monthlies, stresses = [], [], []
    base_row = None
    for cid, fam, tv in cells:
        row, mon, st = run_cell(cid, fam, books, W, exp_base, det_base, daily_proxy,
                                rf_m, tv, cap_cfg, expected_n, window_label, sigma_cache)
        if fam == "baseline":
            base_row = row
        rows.append(row)
        monthlies.append(mon)
        stresses.extend(st)
        print(f"[cell] {cid:22s} sharpe_total={row['sharpe_total']:.4f} "
              f"cagr={row['cagr_total']:.4f} mdd={row['mdd_total']:.4f} "
              f"mean_lev={row['mean_leverage']:.3f} "
              f"be_arith={row['breakeven_spread_bp_arith']:.0f}bp", flush=True)
    if base_row is None:
        raise RuntimeError("baseline cell missing")
    for row in rows:
        row["sharpe_total_minus_base"] = row["sharpe_total"] - base_row["sharpe_total"]
        row["cagr_total_minus_base"] = row["cagr_total"] - base_row["cagr_total"]
        row["mdd_total_minus_base"] = row["mdd_total"] - base_row["mdd_total"]
        row["geo_excess_minus_base"] = row["geo_excess_total"] - base_row["geo_excess_total"]
    grid = pd.DataFrame(rows)
    monthly = pd.concat(monthlies, ignore_index=True)
    stress = pd.DataFrame(stresses)
    surf = []
    g = grid[grid["family"] == "grid"]
    for metric in SURFACE_METRICS:
        for _, r in g.iterrows():
            surf.append({"window": int(r["window"]), "metric": metric,
                         "target_vol": r["target_vol"], "cap": r["cap"],
                         "value": r[metric]})
    surface = pd.DataFrame(surf)
    return grid, monthly, stress, surface


# ----------------------------------------------------------------------
# 合成玩具（dry-run 与测试共用；手算封闭形式，不加载 CRSP）
# ----------------------------------------------------------------------
def toy_cap_config() -> p03.CapitalConfig:
    """干净手算费率：利差120bp→0.001/月；借券大60bp→0.0005/月；基差24bp→0.0002；
    PB 保证金 0.15/0.15/0.10；三利息开关全开；mix 大1；u=0。"""
    return p03.CapitalConfig(
        margin_long=0.15, margin_short=0.15, margin_futures=0.10,
        financing_spread_bp=120.0,
        borrow_tiers_bp={"large": 60.0, "mid": 120.0, "small": 240.0},
        short_mix={"large": 1.0, "mid": 0.0, "small": 0.0},
        unborrowable_frac=0.0, unborrowable_penalty_bp=240.0,
        futures_basis_roll_bp=24.0,
        proceeds_earns_rf=True, short_margin_earns_rf=True,
        futures_margin_earns_rf=True, margin_violation_policy="raise",
    )


def toy_formations() -> pd.DatetimeIndex:
    return pd.to_datetime(["2015-01-31", "2015-02-28", "2015-03-31"])


def toy_daily_sigma003() -> pd.Series:
    """交替 ±a 日收益，tail(126) 样本 std=a*sqrt(126/125) → 年化恰 0.03。
    a = 0.03/(sqrt252*sqrt(126/125))。2014-01-01..2015-03-31 工作日（≥126 观测）。"""
    a = 0.03 / (SQRT252 * np.sqrt(126.0 / 125.0))
    days = pd.bdate_range("2014-01-01", "2015-03-31")
    vals = np.where(np.arange(len(days)) % 2 == 0, a, -a)
    return pd.Series(vals, index=days, name="toy_port_daily")


def toy_books() -> dict:
    """2腿 dollar-neutral：A(close) x+0.6/z-0.4；B(open) y+0.5/w-0.5。
    W=0.5/0.5 → L=0.55 S=0.45 F=0。gross/carry 沿用 p01 玩具数字。"""
    from holdings_ledger import Month
    t1, t2, t3 = toy_formations()
    ta = pd.Series({"x": 0.6, "z": -0.4})
    tb = pd.Series({"y": 0.5, "w": -0.5})
    A = {
        t1: Month(0.012, ta, ta * 1.012, 0.0, 0.0, 0.002, "close"),
        t2: Month(0.0065, ta, ta * 1.0065, 0.0005, 0.0, 0.001, "close"),
        t3: Month(0.004, ta, ta * 1.004, 0.0, 0.0, 0.0, "close"),
    }
    B = {
        t1: Month(0.020, tb, tb * 1.020, 0.0, 0.0, 0.004, "open"),
        t2: Month(-0.010, tb, tb * 0.990, 0.0, 0.0, -0.002, "open"),
        t3: Month(0.008, tb, tb * 1.008, 0.0, 0.0, 0.0, "open"),
    }
    return {"A": A, "B": B}


def toy_weights() -> pd.DataFrame:
    return pd.DataFrame({"A": 0.5, "B": 0.5}, index=toy_formations())


def toy_ledger_exposures(k: float) -> pd.DataFrame:
    """合成敞口（隔离资本层手算）：L=0.55k S=0.45k F=0，ls=k×[.010,-.005,.008]。"""
    return pd.DataFrame({
        "ls_net": k * np.array([0.010, -0.005, 0.008]),
        "long_notional": 0.55 * k, "short_notional": 0.45 * k,
        "futures_notional": 0.0,
        "mix_large": 1.0, "mix_mid": 0.0, "mix_small": 0.0,
        "unborrowable_frac": 0.0,
    }, index=toy_formations())


def toy_hand_ledger(k: float) -> list[dict]:
    """纯 Python 手算三月资本分项（不调用 ledger_month）。PB 0.15/0.15，
    利差0.001/月，借券大0.0005/月，rf实现月 .002/.003/.004，全利息开关。"""
    out = []
    ls = [0.010 * k, -0.005 * k, 0.008 * k]
    for i, rf in enumerate([0.002, 0.003, 0.004]):
        L, S = 0.55 * k, 0.45 * k
        B = max(0.0, L + 0.15 * S - 1.0)
        C = 1.0 - L - 0.15 * S + B
        r = {
            "ls_net": ls[i], "rf": rf, "borrowing": B, "free_cash": C,
            "cash_interest": rf * C, "proceeds_interest": rf * S,
            "short_margin_interest": rf * 0.15 * S, "futures_margin_interest": 0.0,
            "financing_cost": (rf + 0.001) * B, "borrow_fee": 0.0005 * S,
            "unborrowable_cost": 0.0, "futures_basis_roll_cost": 0.0,
        }
        r["total_net"] = (r["ls_net"] + r["cash_interest"] + r["proceeds_interest"]
                          + r["short_margin_interest"] + r["futures_margin_interest"]
                          - r["financing_cost"] - r["borrow_fee"]
                          - r["unborrowable_cost"] - r["futures_basis_roll_cost"])
        out.append(r)
    return out


def toy_rf_monthly() -> pd.Series:
    return p03.toy_rf_monthly()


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
    flags = dict(p03._estimate_flags())
    flags.update({
        "daily_proxy_clock": "ASSUMPTION-small next_open 在 sigma 代理中按 next_close（≤1日错位）；代理仅用于波动估计",
        "sigma_source": "无杠杆基准日频代理（k=1），杠杆不进入自身波动估计（无反馈）",
        "min_obs": "60 日（生产 momentum_targetvol 约定）；窗>可用观测时用可用观测",
        "warmup_leverage": "sigma NaN 期 k=1.0；组合自 2015-01 成立，前~3月 warmup",
        "band_semantics": "相对缓冲 |desired-k_prev|<=band*k_prev；warmup 1.0 参与首月缓冲",
        "stress_max_interpretation": "压力波动=历史最差窗波动（expanding max，PIT），与当前取大",
        "shrink_interpretation": "向 expanding 长期均值收缩（lambda=0.5）",
        "ewma_halflife": "63 日（选择/ASSUMPTION，变体面板）",
        "margin_regime": "主口径 PB 15/15（p03_pb 锚点）；Reg T 50/50 仅可行性诊断（需裁决）",
        "stress_2008": "OUT_OF_SAMPLE-books 自 2010、组合自 2015-01；2008 压力不可得，如实标注",
        "leverage_floor": "无下限（允许 k<1 去杠杆）；帽仅上限",
        "ls_scaling": "W'=k*W 过生产 combined_net（杠杆变动订单收10bp），非解析 k*ls_net",
    })
    return flags


def _write_outputs(outdir: Path, grid: pd.DataFrame, monthly: pd.DataFrame,
                   stress: pd.DataFrame, surface: pd.DataFrame, mode: str,
                   force: bool, extra: dict) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    files = {"a1_grid.csv": grid, "a1_monthly.csv": monthly,
             "a1_stress.csv": stress, "a1_surface.csv": surface}
    for fname in files:
        p = outdir / fname
        if p.exists() and not force:
            raise FileExistsError(f"{p} 已存在；未核验不得覆盖（预注册§9）。用 --force。")
    for fname, df in files.items():
        df.to_csv(outdir / fname, index=False)
    cfg_path = outdir / "a1_config.json"
    if cfg_path.exists() and not force:
        raise FileExistsError(f"{cfg_path} 已存在；用 --force。")
    config = {
        "version": VERSION, "mode": mode, "commit": _commit_hash(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0], "pandas": pd.__version__,
        "numpy": np.__version__,
        "semantics": ("总资本净收益=缩放后纯多空P&L(绝对,含10bp费,杠杆变动订单收费)"
                      "+现金rf+proceeds rf+保证金利息-融资(rf+利差)*B-借券-不可借-基差展期；"
                      "rf入账一次(净基数E-N)；实现月rf匹配；标准夏普ddof=1"),
        "grid": {"targets": list(TARGETS), "caps": list(CAPS), "windows": list(WINDOWS),
                 "reference": {"target_vol": REF_TARGET, "cap": REF_CAP, "window": REF_WINDOW},
                 "variants": ["ewma_hl63", "max_short_long_60_252", "stress_max", "shrink_l0.5"],
                 "band_sensitivity": [0.0, BAND_DEFAULT, 0.20],
                 "n_cells": int(len(grid)), "policy": "粗网格先行，有平台才细化（另预注册）"},
        "estimate_flags": _estimate_flags(),
        "stress_windows": {k: {"start": v[0], "end": v[1], "family": v[2]}
                           for k, v in STRESS_WINDOWS.items()},
        "pb_anchor": PB_ANCHOR,
    }
    config.update(extra)
    cfg_path.write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")
    print(f"[out] {outdir}")


# ----------------------------------------------------------------------
# 运行模式
# ----------------------------------------------------------------------
def run_dry(outdir: Path, force: bool) -> int:
    print("[dry] A1 合成玩具：手算 sigma/杠杆/缓冲/融资/盈亏平衡，不加载 CRSP", flush=True)
    formations = toy_formations()
    daily = toy_daily_sigma003()
    books, W = toy_books(), toy_weights()
    rf_m = toy_rf_monthly()
    cap_cfg = toy_cap_config()

    # ---- 1. sigma 手算：交替 ±a → tail(126) std=a*sqrt(126/125) → 年化 0.03 ----
    tv = TargetVolConfig(target_vol=0.075, cap=2.5, window=126, band=0.10)
    sigma = realized_vol_daily(daily, formations, tv)
    a = 0.03 / (SQRT252 * np.sqrt(126.0 / 125.0))
    hand_sigma = a * np.sqrt(126.0 / 125.0) * SQRT252
    np.testing.assert_allclose(sigma.values, hand_sigma, atol=1e-12, rtol=0)
    np.testing.assert_allclose(sigma.values, 0.03, atol=1e-12, rtol=0)
    print(f"[dry] sigma_hat 手算 = {hand_sigma:.6f} == 0.03  PASS")

    # ---- 2. 杠杆手算：min(0.075/0.03, 2.5)=2.5（帽binding）；缓冲持有 ----
    sched = leverage_schedule(sigma, tv)
    np.testing.assert_allclose(sched["k"].values, [2.5, 2.5, 2.5], atol=1e-12, rtol=0)
    assert list(sched["adjusted"]) == [True, False, False]
    print("[dry] leverage = min(target/sigma, cap) = 2.5；缓冲区内不调  PASS")

    # ---- 3. 缓冲手算序列：sigma=[.05,.052,.08,.075] target .075 band .10 ----
    sig_b = pd.Series([0.05, 0.052, 0.08, 0.075],
                      index=pd.to_datetime(["2015-01-31", "2015-02-28",
                                            "2015-03-31", "2015-04-30"]))
    sb = leverage_schedule(sig_b, TargetVolConfig(target_vol=0.075, cap=2.0, band=0.10))
    # desired=[1.5,1.4423,0.9375,1.0] → k=[1.5,1.5(3.8%<10%),0.9375(37.5%>10%),0.9375(6.7%<10%)]
    np.testing.assert_allclose(sb["k"].values, [1.5, 1.5, 0.9375, 0.9375], atol=1e-12, rtol=0)
    assert list(sb["adjusted"]) == [True, False, True, False]
    print("[dry] 缓冲手算 k=[1.5,1.5,0.9375,0.9375]  PASS")

    # ---- 4. 缩放敞口线性 + 首月 combined_net 精确线性 ----
    exp_base = p03.exposure_from_books(books, W, cost=COST)
    np.testing.assert_allclose(exp_base["long_notional"].values, 0.55, atol=1e-12, rtol=0)
    np.testing.assert_allclose(exp_base["short_notional"].values, 0.45, atol=1e-12, rtol=0)
    for k in (1.5, 2.5):
        exp_k = p03.exposure_from_books(books, W.mul(k, axis=0), cost=COST)
        for c in ("long_notional", "short_notional", "futures_notional"):
            np.testing.assert_allclose(exp_k[c].values, k * exp_base[c].values,
                                       atol=1e-12, rtol=0)
    det_b = combined_net(books, W, cost=COST, details=True)
    det_k = combined_net(books, W.mul(2.5, axis=0), cost=COST, details=True)
    np.testing.assert_allclose(det_k["net"].iloc[0], 2.5 * det_b["net"].iloc[0],
                               atol=1e-12, rtol=0)
    print("[dry] 敞口 L'/S'/F'=k*L/S/F 精确线性；首月 net 精确线性  PASS")

    # ---- 5. 手算资本账本 k=2.5 vs k=1（融资随杠杆）----
    for k in (1.0, 2.5):
        hand = toy_hand_ledger(k)
        exp = toy_ledger_exposures(k)
        monthly, recon = p03.build_ledger(exp, rf_m, cap_cfg)
        keys = ["borrowing", "free_cash", "cash_interest", "proceeds_interest",
                "short_margin_interest", "financing_cost", "borrow_fee", "total_net"]
        for i in range(3):
            for key in keys:
                np.testing.assert_allclose(monthly[key].iloc[i], hand[i][key],
                                           atol=1e-12, rtol=0, err_msg=f"k={k} m{i+1}.{key}")
        assert recon["max_resid_identity"] < RECON_TOL
    h25, h1 = toy_hand_ledger(2.5), toy_hand_ledger(1.0)
    np.testing.assert_allclose(h25[0]["borrowing"], 0.54375, atol=1e-12, rtol=0)
    np.testing.assert_allclose(h25[0]["total_net"], 0.02539375, atol=1e-12, rtol=0)
    np.testing.assert_allclose(h1[0]["borrowing"], 0.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(h1[0]["total_net"], 0.011575, atol=1e-12, rtol=0)
    assert h25[0]["financing_cost"] > 0.0 == h1[0]["financing_cost"]
    np.testing.assert_allclose(h25[0]["borrow_fee"], 2.5 * h1[0]["borrow_fee"],
                               atol=1e-12, rtol=0)
    print("[dry] 手算账本 k=2.5: B=0.54375 total=0.02539375；k=1: B=0 total=0.011575；"
          "融资/借券随杠杆  PASS")

    # ---- 6. 融资盈亏平衡：封闭形式 vs 函数；在 be 利差处 mean excess=0 ----
    hand = toy_hand_ledger(2.5)
    win_hand = pd.DataFrame({"borrowing": [h["borrowing"] for h in hand],
                             "rf": [h["rf"] for h in hand],
                             "total_net": [h["total_net"] for h in hand]})
    be = financing_breakeven(win_hand, 120.0)
    e0 = np.array([h["total_net"] - h["rf"] for h in hand])
    closed = 120.0 + 120000.0 * e0.mean() / 0.54375
    np.testing.assert_allclose(be["breakeven_spread_bp_arith"], closed, atol=1e-9, rtol=0)
    cfg_be = toy_cap_config()
    cfg_be.financing_spread_bp = be["breakeven_spread_bp_arith"]
    m_be, _ = p03.build_ledger(toy_ledger_exposures(2.5), rf_m, cfg_be)
    np.testing.assert_allclose((m_be["total_net"] - m_be["rf"]).mean(), 0.0,
                               atol=1e-12, rtol=0)
    print(f"[dry] 融资盈亏平衡 arith={closed:.2f}bp（封闭形式一致；该利差下 mean excess=0）PASS")

    # ---- 7. PIT：未来日收益扰动不变过去 sigma/杠杆 ----
    daily_ext = pd.concat([daily, pd.Series(0.0, index=pd.bdate_range("2015-04-01", "2015-06-30"))])
    sig_ext = realized_vol_daily(daily_ext, formations, tv)
    np.testing.assert_allclose(sig_ext.values, sigma.values, atol=0, rtol=0)
    pert = daily_ext.copy()
    pert.loc[pert.index > pd.Timestamp("2015-02-28")] *= 10.0
    sig_p = realized_vol_daily(pert, formations, tv)
    np.testing.assert_allclose(sig_p.values[:2], sigma.values[:2], atol=0, rtol=0)
    assert abs(sig_p.iloc[2] - sigma.iloc[2]) > 1e-6
    k_p = leverage_schedule(sig_p, tv)["k"]
    np.testing.assert_allclose(k_p.values[:2], sched["k"].values[:2], atol=0, rtol=0)
    print("[dry] PIT：未来扰动不变过去 sigma/杠杆（末月应变）  PASS")

    # ---- 8. 端到端 toy grid（同一 run_cell 代码路径）+ 夏普 ddof=1 手算 ----
    cells = [("BASE", "baseline", None),
             ("TOY_TV75_C25_W126", "grid", tv),
             ("TOY_TV5_C15_W126", "grid", TargetVolConfig(target_vol=0.05, cap=1.5,
                                                          window=126, band=0.10))]
    grid, monthly, stress, surface = run_grid(cells, books, W, daily, rf_m, cap_cfg,
                                              expected_n=3, window_label="toy-3mo")
    base = grid[grid["cell_id"] == "BASE"].iloc[0]
    np.testing.assert_allclose(base["mean_leverage"], 1.0, atol=0, rtol=0)
    toy_cell = grid[grid["cell_id"] == "TOY_TV75_C25_W126"].iloc[0]
    np.testing.assert_allclose(toy_cell["mean_leverage"], 2.5, atol=1e-12, rtol=0)
    mon = monthly[monthly["cell_id"] == "TOY_TV75_C25_W126"]
    np.testing.assert_allclose(mon["rf"].values, [0.002, 0.003, 0.004], atol=0, rtol=0)
    e = (mon["total_net"] - mon["rf"]).values
    hand_sharpe = float(np.sqrt(12) * e.mean() / np.std(e, ddof=1))
    np.testing.assert_allclose(toy_cell["sharpe_total"], hand_sharpe, atol=1e-12, rtol=0)
    s2008 = stress[(stress["cell_id"] == "BASE") & (stress["window"].str.startswith("2008"))]
    assert int(s2008["n_months"].iloc[0]) == 0
    assert "OUT_OF_SAMPLE" in str(s2008["status"].iloc[0])
    print(f"[dry] toy grid 夏普 ddof=1 手算 {hand_sharpe:.6f} 一致；rf 实现月匹配；"
          "2008 OUT_OF_SAMPLE  PASS")

    extra = {"note": "合成玩具，非生产数据；全量须审查后运行",
             "toy_hand_constants": {"sigma": 0.03, "leverage_cap_binding": 2.5,
                                    "k25_m1_borrowing": 0.54375,
                                    "k25_m1_total_net": 0.02539375,
                                    "k1_m1_total_net": 0.011575,
                                    "breakeven_arith_bp": closed},
             "capital_config": asdict(cap_cfg)}
    _write_outputs(outdir, grid, monthly, stress, surface, "dry-run-toy", force, extra)
    print("[dry] ALL PASS", flush=True)
    return 0


def run_full(outdir: Path, force: bool, spread_bp: float | None,
             band: float, mix_json: Path | None) -> int:
    # 重导入放全量分支：dry-run 不触碰 CRSP/sklearn。
    from exp_combo_methods import build_legs, rolling_alloc  # noqa: E402
    from data_loader import load_crsp  # noqa: E402

    print("[1/6] build_legs(books=True)（重：CRSP全量面板）...", flush=True)
    legs_all, cand, holdings = build_legs(books=True)
    l5 = legs_all[LEGS].loc[LEG_START:].dropna()
    W = rolling_alloc(l5, "iv", warmup=WARMUP, reest=REEST)

    print("[2/6] 基准敞口 + 日频组合代理（sigma 专用，非收益权威）...", flush=True)
    exp_base = p03.exposure_from_books(holdings, W, cost=COST)
    det_base = combined_net(holdings, W, cost=COST, details=True)
    formations = exp_base.index
    targets = combined_start_targets(holdings, W)
    names = sorted({int(k) for s in targets.values() for k in s.index
                    if k != "index_future"})
    start = (formations[0] - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    px = load_crsp(columns=["permno", "date", "tot_ret", "exchcd"],
                   start=start, permnos=names, float32=True)
    px = px[px["exchcd"].isin([1, 2, 3])]
    ret_panel = px.pivot(index="date", columns="permno", values="tot_ret").sort_index()
    del px
    mktrf = pd.read_parquet(p01.FF_PATH, columns=["date", "mktrf"]).set_index("date")["mktrf"]
    proxy = build_daily_proxy(targets, ret_panel, mktrf, formations)
    del ret_panel
    pcheck = proxy_monthly_check(proxy, det_base)
    print(f"      代理月聚合 vs combined_net: corr={pcheck['corr']:.4f} "
          f"vol_ratio={pcheck['vol_ratio']:.4f} (信息项)", flush=True)
    if not np.isfinite(pcheck["corr"]) or pcheck["corr"] < 0.90:
        print("[warn] 代理与基准月收益相关 <0.90，sigma 估计代表性需人工核查", flush=True)

    print("[3/6] rf 实现月 + 资本配置（PB 主口径）...", flush=True)
    rf_m = p01.rf_monthly(p01.load_rf_daily())
    cap_cfg = pb_capital_config(50.0 if spread_bp is None else spread_bp)
    if mix_json is not None:
        override = json.loads(mix_json.read_text(encoding="utf-8"))
        for key, v in override.items():
            if not hasattr(cap_cfg, key):
                raise ValueError(f"unknown config key {key}")
            setattr(cap_cfg, key, v)
    cap_cfg.validate()

    print("[4/6] 稀疏网格 34 cell（基准+27网格+4变体+2缓冲）...", flush=True)
    cells = default_cells(band)
    grid, monthly, stress, surface = run_grid(cells, holdings, W, proxy, rf_m,
                                              cap_cfg, EXPECTED_N,
                                              f"realized {WIN_START[:7]}..{WIN_END[:7]}")

    print("[5/6] 基准复现 p03_pb 锚点（软校验）...", flush=True)
    base = grid[grid["cell_id"] == "BASE"].iloc[0]
    repro = {"sharpe_diff_vs_p03_pb": float(base["sharpe_total"] - PB_ANCHOR["sharpe_total"]),
             "cagr_diff_vs_p03_pb": float(base["cagr_total"] - PB_ANCHOR["cagr_total"])}
    ok = (abs(repro["sharpe_diff_vs_p03_pb"]) < 1e-6
          and abs(repro["cagr_diff_vs_p03_pb"]) < 1e-6)
    print(f"      复现 p03_pb: {'PASS' if ok else 'WARN 需人工核查'} {repro}", flush=True)

    print("[6/6] 落盘 ...", flush=True)
    show = grid[["cell_id", "family", "mean_leverage", "sharpe_total", "cagr_total",
                 "mdd_total", "financing_cost_annual", "breakeven_spread_bp_arith",
                 "regT_violation_months"]]
    print(show.round(4).to_string(index=False))
    _write_outputs(outdir, grid, monthly, stress, surface, "full", force,
                   extra={"window": {"start": WIN_START, "end": WIN_END,
                                     "n_months": EXPECTED_N},
                          "legs": LEGS, "alloc": "iv",
                          "capital_config": asdict(cap_cfg),
                          "proxy_check_INFORMATIONAL": pcheck,
                          "reproduction_vs_p03_pb": repro,
                          "reproduction_pass": bool(ok),
                          "ff_path": str(p01.FF_PATH),
                          "daily_panel": {"start": start, "n_permnos": len(names),
                                          "source": "CRSP tot_ret + FF mktrf (index_future)"}})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="A1 组合级目标波动（预注册第二批）")
    ap.add_argument("--dry-run", action="store_true", help="合成玩具，不加载CRSP")
    ap.add_argument("--force", action="store_true", help="显式覆盖本脚本先前产物")
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--spread-bp", type=float, default=None,
                    help="全量融资利差覆盖（年化bp over rf，默认50 ESTIMATE）")
    ap.add_argument("--band", type=float, default=BAND_DEFAULT,
                    help="主网格相对缓冲（默认0.10；敏感性0.00/0.20已含）")
    ap.add_argument("--mix-json", type=Path, default=None,
                    help="全量资本配置覆盖JSON（实测short_mix/不可借等）")
    args = ap.parse_args()
    if args.dry_run:
        return run_dry(args.outdir or HERE / "dryrun_a1", args.force)
    return run_full(args.outdir or HERE, args.force, args.spread_bp, args.band,
                    args.mix_json)


if __name__ == "__main__":
    raise SystemExit(main())