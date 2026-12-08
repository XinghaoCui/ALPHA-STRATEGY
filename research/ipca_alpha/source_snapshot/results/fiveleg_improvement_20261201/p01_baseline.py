# -*- coding: utf-8 -*-
"""P0-1 新口径生产基准复现 + 对账（预注册 PRE_REGISTRATION.md §3 P0-1）。

只读调用生产实现（exp_combo_methods.build_legs / rolling_alloc、
holdings_ledger.combined_net / book_series），不修改任何生产文件。

收益语义
--------
- legs / combined_net 输出 = **纯多空 P&L**（自然月、形成月标签、含10bp交易费、
  跨月边界 carry 归下月），**未含未占用现金 rf**。
- 本脚本口径 = 纯多空 P&L 相对同期 rf 的超额（预注册 §1 过渡口径）。
  完整"总资本现金账本"（现金获 rf、保证金、融资/借券费）属 P0-3，不在此实现。
- 形成月标签 t 的持有收益在 t+1 自然月实现 → rf 按**实现月**（label+1）严格匹配。
- 标准夏普 = sqrt(12)*mean(port_net - rf)/std(port_net - rf, ddof=1)。
  旧 mean/std 夏普仅作 deprecated 对照，禁止冒充标准夏普。

主窗：实现月 2015-02 .. 2025-12（131 月；形成月标签 2015-01 .. 2025-11）。

用法
----
    py -3.14 -B results/fiveleg_improvement_20261201/p01_baseline.py --dry-run
        合成玩具账本（3个月×2腿，手算可验证），不加载 CRSP。
    py -3.14 -B results/fiveleg_improvement_20261201/p01_baseline.py
        全量：build_legs(books=True)（重，审查通过后才允许运行）。

输出（全量写入本目录；dry-run 写入 dryrun/ 子目录，不覆盖正式产物）：
    baseline_monthly.csv / baseline_stats.csv / baseline_config.json /
    reconciliation.csv / caliber_mapping.csv
"""
from __future__ import annotations

import argparse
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

# 轻量导入：holdings_ledger 只依赖 numpy/pandas，不触发 CRSP 加载。
from holdings_ledger import Month, book_series, combined_net  # noqa: E402

VERSION = "p01-baseline-v1"
LEGS = ["core", "small", "wq40Q", "neissQ", "ipca"]
COST = 0.0010                 # flat 10bp，与生产 C10 一致
WARMUP, REEST, VOL_WIN = 60, 6, 36   # rolling_alloc("iv") 生产默认
LEG_START = "2010-01-01"
WIN_START, WIN_END = "2015-02-01", "2025-12-31"   # 实现月主窗（131月）
EXPECTED_N = 131
FF_PATH = ROOT / "Data" / "ff_factors_daily.parquet"
RECON_TOL = 1e-10

# 11-30 时点安全基准（results/旧五腿时点修复与参数实验_2026-11-30.md），
# 同一收益路径、形成月标签 2015-01..2025-11。仅作复现软校验锚点。
DOC_1130 = {"cagr": 0.0514, "sharpe_mean_std": 1.687, "mdd": -0.0387}
# 11-26 官方旧版（riskparity_baseline_series/stats.csv，待刷新，deprecated）。
DOC_1126 = {"cagr": 0.0508, "sharpe_mean_std": 1.707, "mdd": -0.0406}


# ----------------------------------------------------------------------
# rf 与口径转换
# ----------------------------------------------------------------------
def load_rf_daily(path: Path = FF_PATH) -> pd.Series:
    """日度 rf（小数收益），DatetimeIndex 严格递增无重复无缺失。"""
    daily = pd.read_parquet(path, columns=["date", "rf"])
    s = daily.set_index("date").sort_index()["rf"].astype(float)
    if s.index.has_duplicates or s.isna().any() or not s.index.is_monotonic_increasing:
        raise ValueError("Invalid daily risk-free rate")
    return s


def rf_monthly(daily: pd.Series) -> pd.Series:
    """日度 rf 按自然月复利：(1+rf).groupby(period M).prod()-1，PeriodIndex[M]。"""
    per = daily.index.to_period("M")
    return (1.0 + daily).groupby(per).prod() - 1.0


def align_realized(port_net: pd.Series, rf_m: pd.Series) -> pd.DataFrame:
    """形成月标签 → 实现月(+1 period) 严格匹配 rf。

    port_net: 形成月末时间戳索引（combined_net 输出）。
    rf_m:     PeriodIndex[M] 月复利 rf。
    返回列: formation_date / realized_month / port_net / rf / excess。
    任何实现月缺 rf 直接报错（禁止静默丢月/错配）。
    """
    port_net = port_net.dropna()
    idx = pd.DatetimeIndex(port_net.index)
    if not idx.is_monotonic_increasing or not idx.is_unique:
        raise ValueError("port_net index must be strictly increasing")
    lab = idx.to_period("M")
    real = lab + 1
    rf = rf_m.reindex(real)
    if rf.isna().any():
        missing = [str(p) for p in real[rf.isna()]]
        raise ValueError(f"rf coverage missing for realized months: {missing[:5]}")
    out = pd.DataFrame({
        "formation_date": idx,
        "realized_month": real.to_timestamp(how="end"),
        "port_net": port_net.values,
        "rf": rf.values,
    })
    out["excess"] = out["port_net"] - out["rf"]
    return out


# ----------------------------------------------------------------------
# 指标（新口径）
# ----------------------------------------------------------------------
def cagr(r: pd.Series) -> float:
    r = pd.Series(r).dropna()
    return float((1.0 + r).prod() ** (12.0 / len(r)) - 1.0)


def sharpe_excess(port: pd.Series, rf: pd.Series) -> float:
    """标准 rf 超额夏普：sqrt(12)*mean(e)/std(e, ddof=1)。"""
    e = (pd.Series(port).values - pd.Series(rf).values)
    e = pd.Series(e).dropna()
    sd = e.std(ddof=1)
    return float(np.sqrt(12.0) * e.mean() / sd) if len(e) > 2 and sd > 0 else float("nan")


def sharpe_mean_std_deprecated(r: pd.Series) -> float:
    """旧口径 mean/std 夏普（deprecated，仅同口径历史对照，禁止作标准夏普）。"""
    r = pd.Series(r).dropna()
    sd = r.std(ddof=1)
    return float(np.sqrt(12.0) * r.mean() / sd) if len(r) > 2 and sd > 0 else float("nan")


def max_drawdown(r: pd.Series) -> float:
    """MDD 含起始净值 1：cummax.clip(lower=1)，首月亏损立即计入回撤。"""
    c = (1.0 + pd.Series(r).dropna()).cumprod()
    return float((c / c.cummax().clip(lower=1.0) - 1.0).min())


def cvar(r: pd.Series, q: float) -> float:
    """历史 CVaR：<=q 分位尾部收益的均值（负值=损失）。"""
    r = pd.Series(r).dropna()
    thr = float(np.quantile(r.values, q))
    tail = r[r <= thr]
    return float(tail.mean())


def longest_recovery(r: pd.Series) -> tuple[int, bool]:
    """最长恢复期（月）：净值低于历史峰值（含起始1）的最长连续月数。

    返回 (最长水下月数, 期末是否仍水下/右删失)。
    """
    nav = np.concatenate([[1.0], np.cumprod(1.0 + np.asarray(r, dtype=float))])
    peak = np.maximum.accumulate(nav)
    under = nav < peak
    best = cur = 0
    for u in under[1:]:
        cur = cur + 1 if u else 0
        best = max(best, cur)
    return int(best), bool(under[-1])


def stats_block(port: pd.Series, rf: pd.Series, window: str) -> list[dict]:
    """主指标块。port/rf 已按实现月严格对齐、同窗。"""
    port = pd.Series(port).dropna()
    rf = pd.Series(rf).reindex(port.index) if isinstance(rf, pd.Series) else rf
    e = port - rf
    n = len(port)
    geo_ex = float(((1.0 + port).prod() / (1.0 + rf).prod()) ** (12.0 / n) - 1.0)
    rec, censored = longest_recovery(port)
    rows = [
        ("n_months", n, "count"),
        ("port_cagr", cagr(port), "纯多空P&L几何年化"),
        ("rf_cagr", cagr(rf), "rf几何年化"),
        ("cagr_diff", cagr(port) - cagr(rf), "CAGR差"),
        ("geo_excess_cagr", geo_ex, "相对现金几何年化"),
        ("arith_excess_annual", float(e.mean() * 12.0), "算术超额年化"),
        ("sharpe_rf_excess_STANDARD", sharpe_excess(port, rf),
         "sqrt(12)*mean(e)/std(e,ddof=1)，实现月rf"),
        ("sharpe_mean_std_DEPRECATED", sharpe_mean_std_deprecated(port),
         "旧口径，仅历史对照，禁止冒充标准夏普"),
        ("vol_annual", float(port.std(ddof=1) * np.sqrt(12.0)), "年化波动"),
        ("mdd", max_drawdown(port), "含起始净值1"),
        ("cvar95", cvar(port, 0.05), "历史5%尾部均值"),
        ("cvar99", cvar(port, 0.01), "历史1%尾部均值"),
        ("worst_month", float(port.min()), "最差月"),
        ("skew", float(port.skew()), "样本偏度(调整Fisher-Pearson)"),
        ("longest_recovery_months", rec, "最长水下月数(含起始1)"),
        ("recovery_right_censored", int(censored), "期末仍水下=1"),
    ]
    return [{"metric": k, "value": v, "window": window, "caliber": note}
            for k, v, note in rows]


# ----------------------------------------------------------------------
# 对账：从 Month 分量独立重构 combined_net / 逐腿 natural net
# ----------------------------------------------------------------------
def _single_leg_natural(book: dict, cost: float) -> pd.DataFrame:
    """独立重构单腿自然月 net（carry 归下月），并给出 book_series 桥接校验。

    natural_t = rc_{t-1} + (gross_t - carry_t) - internal_t - cost*vol_nat_t
    rc_{t-1}  = carry_{t-1} / (1 + natural_{t-1})
    book_series（旧约定，carry 含当月）桥接：
    natural_t - bs_t = rc_{t-1} - carry_t + cost*(vol_bs_t - vol_nat_t)
    """
    dates = pd.DatetimeIndex(sorted(book))
    rows = []
    prev_end_nat: dict = {}
    prev_end_bs: dict = {}
    rc = 0.0
    for t in dates:
        m = book[t]
        start = m.target.to_dict()
        vol_nat = sum(abs(start.get(k, 0.0) - prev_end_nat.get(k, 0.0))
                      for k in set(start) | set(prev_end_nat))
        vol_bs = sum(abs(start.get(k, 0.0) - prev_end_bs.get(k, 0.0))
                     for k in set(start) | set(prev_end_bs))
        nat = rc + (m.gross - m.overnight_carry) - m.internal_cost - cost * vol_nat
        bs = m.gross - m.internal_cost - cost * vol_bs
        bridge = rc - m.overnight_carry + cost * (vol_bs - vol_nat)
        rows.append({
            "date": t, "gross": m.gross, "carry": m.overnight_carry,
            "internal_cost": m.internal_cost,
            "recon_natural_net": nat, "recon_book_series_net": bs,
            "carry_bridge_expected_diff": bridge,
        })
        prev_end_nat = {k: v / (1.0 + nat) for k, v in m.end_value.items()}
        prev_end_bs = {k: v / (1.0 + bs) for k, v in m.end_value.items()}
        rc = m.overnight_carry / (1.0 + nat)
    return pd.DataFrame(rows).set_index("date")


def _combined_recon(holdings: dict, W: pd.DataFrame, cost: float) -> pd.DataFrame:
    """独立重构 combined_net：跨腿同 session 订单净额化 + carry/(1+net) 归一。

    用 (clock, name) 字典独立实现订单簿，不复用 combined_net 内部代码路径。
    """
    rows = []
    prev: dict = {}
    rc = 0.0
    for t, row in W.iterrows():
        if row.isna().any():
            continue
        gross, internal, carry = rc, 0.0, 0.0
        start: dict = {}
        end: dict = {}
        for name, w in row.items():
            if w == 0:
                continue
            m = holdings[name].get(t)
            if m is None:
                raise ValueError(f"Missing active sleeve {name} at {t}")
            clock = m.execution_clock or ("open" if name == "small" else "close")
            for k, v in (m.target * w).items():
                start[(clock, k)] = start.get((clock, k), 0.0) + float(v)
            for k, v in (m.end_value * w).items():
                end[(clock, k)] = end.get((clock, k), 0.0) + float(v)
            gross += w * (m.gross - m.overnight_carry)
            carry += w * m.overnight_carry
            internal += abs(w) * m.internal_cost
        vol = sum(abs(start.get(k, 0.0) - prev.get(k, 0.0))
                  for k in set(start) | set(prev))
        charge = cost * vol
        net = gross - internal - charge
        rows.append({
            "date": t, "recon_net": net, "recon_cost": internal + charge,
            "recon_turnover": vol / 2.0, "carry_in": rc,
            "internal_cost": internal, "boundary_charge": charge,
        })
        prev = {k: v / (1.0 + net) for k, v in end.items()}
        rc = carry / (1.0 + net)
    return pd.DataFrame(rows).set_index("date")


def reconcile(holdings: dict, W: pd.DataFrame, legs: pd.DataFrame | None = None,
              cost: float = COST) -> tuple[pd.DataFrame, dict]:
    """逐项对账。返回 (对账表, 校验摘要)。

    硬校验（<1e-10，否则 RuntimeError，P0 闸门）：
      1. 逐腿 natural net：独立重构 vs legs 列（若提供）vs 单腿 combined_net。
      2. 逐腿 book_series 桥接：natural - bs == rc_prev - carry + cost*(vol_bs-vol_nat)。
      3. 组合 net/cost/turnover：独立重构 vs combined_net(details=True)。
    信息项（不设阈值，如实报告）：
      naive_weighted_sum = Σ w_i * leg_natural_i 与 combined_net 的差，
      来源 = 跨腿订单净额化省费 + carry 归一分母(组合net vs 单腿net)不同。
    """
    recs = []
    checks: dict = {}
    leg_names = list(W.columns)

    # --- 逐腿 ---
    max_leg_diff = 0.0
    max_bridge_diff = 0.0
    leg_natural: dict[str, pd.Series] = {}
    for name in leg_names:
        book = holdings[name]
        idx = pd.DatetimeIndex(sorted(book))
        rec = _single_leg_natural(book, cost)
        single = combined_net({name: book},
                              pd.DataFrame({name: 1.0}, index=idx),
                              cost=cost, details=True)
        bs = book_series(book, cost=cost)
        nat = single["net"]
        leg_natural[name] = nat
        d1 = float((rec["recon_natural_net"] - nat).abs().max())
        d2 = float((rec["recon_book_series_net"] - bs["net"]).abs().max())
        d3 = float(((nat - bs["net"]) - rec["carry_bridge_expected_diff"]).abs().max())
        max_leg_diff = max(max_leg_diff, d1, d2)
        max_bridge_diff = max(max_bridge_diff, d3)
        if legs is not None and name in legs.columns:
            ref = legs[name].reindex(idx)
            d4 = float((nat - ref).abs().max())
            max_leg_diff = max(max_leg_diff, d4)
        else:
            d4 = float("nan")
        for t in idx:
            recs.append({
                "level": "leg", "leg": name, "date": t,
                "gross": rec.loc[t, "gross"],
                "carry": rec.loc[t, "carry"],
                "internal_cost": rec.loc[t, "internal_cost"],
                "book_series_net": bs.loc[t, "net"],
                "natural_net": nat.loc[t],
                "recon_natural_net": rec.loc[t, "recon_natural_net"],
                "diff_vs_legs_column": d4,
            })

    # --- 组合 ---
    det = combined_net(holdings, W, cost=cost, details=True)
    rec = _combined_recon(holdings, W, cost)
    valid = det["net"].dropna().index
    rec = rec.reindex(valid)
    dnet = float((rec["recon_net"] - det.loc[valid, "net"]).abs().max())
    dcost = float((rec["recon_cost"] - det.loc[valid, "cost"]).abs().max())
    dto = float((rec["recon_turnover"] - det.loc[valid, "turnover"]).abs().max())
    naive = sum(W[name] * leg_natural[name] for name in leg_names).reindex(valid)
    gap = det.loc[valid, "net"] - naive
    for t in valid:
        recs.append({
            "level": "combined", "leg": "PORT", "date": t,
            "combined_net": det.loc[t, "net"],
            "recon_net": rec.loc[t, "recon_net"],
            "combined_cost": det.loc[t, "cost"],
            "recon_cost": rec.loc[t, "recon_cost"],
            "carry_in": rec.loc[t, "carry_in"],
            "internal_cost": rec.loc[t, "internal_cost"],
            "boundary_charge": rec.loc[t, "boundary_charge"],
            "turnover": det.loc[t, "turnover"],
            "naive_weighted_sum": naive.loc[t],
            "netting_carry_gap": gap.loc[t],
        })

    checks.update({
        "max_leg_recon_diff": max_leg_diff,
        "max_leg_book_series_bridge_diff": max_bridge_diff,
        "max_combined_net_diff": dnet,
        "max_combined_cost_diff": dcost,
        "max_combined_turnover_diff": dto,
        "max_naive_weighted_gap_INFORMATIONAL": float(gap.abs().max()),
        "n_combined_months": int(len(valid)),
        "tolerance": RECON_TOL,
    })
    hard = [checks[k] for k in ("max_leg_recon_diff", "max_leg_book_series_bridge_diff",
                                "max_combined_net_diff", "max_combined_cost_diff",
                                "max_combined_turnover_diff")]
    if any(not np.isfinite(v) or v >= RECON_TOL for v in hard):
        raise RuntimeError(f"P0 reconciliation FAILED: {checks}")
    return pd.DataFrame(recs), checks


# ----------------------------------------------------------------------
# 合成玩具账本（dry-run 与单元测试共用；手算可验证，不加载 CRSP）
# ----------------------------------------------------------------------
def toy_books() -> dict:
    """2腿(A=close时钟, B=open时钟)×3个形成月。数字设计为手算封闭形式。

    gross 约定与 target_book 一致：gross = 主段P&L + carry + internal_cost（费用加回）。
    A: t1 主段.010 carry.002；t2 主段.005 carry.001 internal.0005；t3 主段.004 carry 0。
    B: t1 主段.016 carry.004；t2 主段-.008 carry-.002；t3 主段.008 carry 0。
    """
    t1, t2, t3 = (pd.Timestamp("2015-01-31"), pd.Timestamp("2015-02-28"),
                  pd.Timestamp("2015-03-31"))
    A = {
        t1: Month(0.012, pd.Series({"x": 1.0}), pd.Series({"x": 1.012}),
                  0.0, 0.0, 0.002, "close"),
        t2: Month(0.0065, pd.Series({"x": 1.0}), pd.Series({"x": 1.0065}),
                  0.0005, 0.0, 0.001, "close"),
        t3: Month(0.004, pd.Series({"x": 1.0}), pd.Series({"x": 1.004}),
                  0.0, 0.0, 0.0, "close"),
    }
    B = {
        t1: Month(0.020, pd.Series({"y": 1.0}), pd.Series({"y": 1.020}),
                  0.0, 0.0, 0.004, "open"),
        t2: Month(-0.010, pd.Series({"y": 1.0}), pd.Series({"y": 0.990}),
                  0.0, 0.0, -0.002, "open"),
        t3: Month(0.008, pd.Series({"y": 1.0}), pd.Series({"y": 1.008}),
                  0.0, 0.0, 0.0, "open"),
    }
    return {"A": A, "B": B}


def toy_hand_net() -> list[float]:
    """玩具组合 net 的纯 Python 手算（不调用任何生产函数）。w=0.5/0.5, cost=10bp。

    previous 库存 = 上月末值×w / (1+上月组合net)（注意带权重0.5）。
    """
    c = 0.001
    net1 = 0.5 * 0.010 + 0.5 * 0.016 - c * (0.5 + 0.5)
    rc2 = (0.5 * 0.002 + 0.5 * 0.004) / (1 + net1)
    prev_x1 = 0.5 * 1.012 / (1 + net1)
    prev_y1 = 0.5 * 1.020 / (1 + net1)
    vol2 = abs(0.5 - prev_x1) + abs(0.5 - prev_y1)
    net2 = rc2 + 0.5 * 0.005 + 0.5 * (-0.008) - c * vol2   # 主段.005已扣internal .5*.0005
    prev_x2 = 0.5 * 1.0065 / (1 + net2)
    prev_y2 = 0.5 * 0.990 / (1 + net2)
    rc3 = (0.5 * 0.001 + 0.5 * (-0.002)) / (1 + net2)
    vol3 = abs(0.5 - prev_x2) + abs(0.5 - prev_y2)
    net3 = rc3 + 0.5 * 0.004 + 0.5 * 0.008 - c * vol3
    return [net1, net2, net3]


def toy_rf_daily() -> pd.Series:
    """合成日度 rf：2015-01..04 各月不同水平，便于检验实现月(+1)匹配。"""
    days = pd.bdate_range("2015-01-01", "2015-04-30")
    level = {1: 0.0001, 2: 0.0002, 3: 0.0003, 4: 0.00015}
    return pd.Series([level[d.month] for d in days], index=days, name="rf")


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


def _ff_version() -> dict:
    daily = load_rf_daily()
    h = hashlib.sha256(FF_PATH.read_bytes()).hexdigest()[:16]
    return {"path": str(FF_PATH), "sha256_16": h, "n_rows": int(len(daily)),
            "start": str(daily.index.min().date()), "end": str(daily.index.max().date())}


def _write_outputs(outdir: Path, monthly: pd.DataFrame, stats: list[dict],
                   recon: pd.DataFrame, checks: dict, mapping: pd.DataFrame,
                   config: dict, force: bool) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    files = {
        "baseline_monthly.csv": monthly,
        "baseline_stats.csv": pd.DataFrame(stats),
        "reconciliation.csv": recon,
        "caliber_mapping.csv": mapping,
    }
    for fname in files:
        p = outdir / fname
        if p.exists() and not force:
            raise FileExistsError(f"{p} 已存在；未核验不得覆盖（预注册§9）。用 --force 显式覆盖。")
    for fname, df in files.items():
        df.to_csv(outdir / fname, index=False)
    cfg_path = outdir / "baseline_config.json"
    if cfg_path.exists() and not force:
        raise FileExistsError(f"{cfg_path} 已存在；用 --force 显式覆盖。")
    config["reconciliation_checks"] = checks
    cfg_path.write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")
    print(f"[out] {outdir}")


def _caliber_mapping(sharpe_realized: float, sharpe_label: float,
                     cagr_new: float, mdd_new: float) -> pd.DataFrame:
    rows = [
        {"caliber": "旧mean/std夏普(11-26官方版)", "source": "riskparity_baseline_stats.csv(11-26)",
         "sharpe": DOC_1126["sharpe_mean_std"], "cagr": DOC_1126["cagr"],
         "mdd": DOC_1126["mdd"], "rf_matching": "无rf",
         "status": "DEPRECATED-待刷新", "note": "旧账本+旧口径，禁止与新标准夏普混报"},
        {"caliber": "旧mean/std夏普(11-30时点安全版)", "source": "旧五腿时点修复与参数实验_2026-11-30.md",
         "sharpe": DOC_1130["sharpe_mean_std"], "cagr": DOC_1130["cagr"],
         "mdd": DOC_1130["mdd"], "rf_matching": "无rf",
         "status": "DEPRECATED-仅旧实验内部同口径比较", "note": "收益路径与本次相同，仅标签月2015-01..2025-11"},
        {"caliber": "新标准rf超额夏普(实现月label+1)", "source": "p01_baseline.py 本次计算",
         "sharpe": sharpe_realized, "cagr": cagr_new, "mdd": mdd_new,
         "rf_matching": "实现月严格匹配(预注册§1主口径)",
         "status": "CURRENT-唯一主口径", "note": "sqrt(12)*mean(port-rf)/std(port-rf,ddof=1)"},
        {"caliber": "rf超额夏普(标签月匹配)", "source": "p01_baseline.py 本次计算",
         "sharpe": sharpe_label, "cagr": cagr_new, "mdd": mdd_new,
         "rf_matching": "标签月(错配,仅映射参考)",
         "status": "REFERENCE-ONLY", "note": "预注册§1: 标签月~1.007 vs 实现月~0.987，差~0.02；不作主口径"},
    ]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 运行模式
# ----------------------------------------------------------------------
def run_dry(outdir: Path, force: bool) -> int:
    print("[dry] 合成玩具账本：3形成月×2腿，不加载 CRSP", flush=True)
    books = toy_books()
    idx = pd.DatetimeIndex(sorted(books["A"]))
    W = pd.DataFrame({"A": 0.5, "B": 0.5}, index=idx)

    port = combined_net(books, W, cost=COST)
    hand = toy_hand_net()
    np.testing.assert_allclose(port.values, hand, atol=1e-12, rtol=0)
    print(f"[dry] combined_net vs 手算: {port.values} == {hand}  PASS")

    recon, checks = reconcile(books, W)
    print(f"[dry] 对账硬校验 max diff = "
          f"{max(checks['max_leg_recon_diff'], checks['max_combined_net_diff']):.2e} "
          f"(< {RECON_TOL:g})  PASS")

    rf_m = rf_monthly(toy_rf_daily())
    monthly = align_realized(port, rf_m)
    # 手算实现月匹配：形成月 2015-01/02/03 → rf 取 2015-02/03/04。
    expect_rf = [float(rf_m.loc[pd.Period(p, "M")]) for p in ("2015-02", "2015-03", "2015-04")]
    np.testing.assert_allclose(monthly["rf"].values, expect_rf, atol=0, rtol=0)
    np.testing.assert_allclose(monthly["excess"].values,
                               np.array(hand) - np.array(expect_rf), atol=1e-12, rtol=0)
    print(f"[dry] 实现月rf匹配: {list(monthly['realized_month'].dt.strftime('%Y-%m'))}  PASS")

    stats = stats_block(monthly["port_net"], monthly["rf"], "toy-3mo")
    sm = {row["metric"]: row["value"] for row in stats}
    e = np.array(hand) - np.array(expect_rf)
    hand_sharpe = float(np.sqrt(12) * e.mean() / np.std(e, ddof=1))
    assert abs(sm["sharpe_rf_excess_STANDARD"] - hand_sharpe) < 1e-12
    print(f"[dry] 标准夏普公式(ddof=1): {sm['sharpe_rf_excess_STANDARD']:.6f} == 手算 "
          f"{hand_sharpe:.6f}  PASS")

    mapping = _caliber_mapping(sm["sharpe_rf_excess_STANDARD"], float("nan"),
                               sm["port_cagr"], sm["mdd"])
    config = {
        "version": VERSION, "mode": "dry-run-toy", "commit": _commit_hash(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "semantics": "纯多空P&L+rf超额(过渡口径)；总资本现金账本属P0-3",
        "params": {"legs": ["A", "B"], "cost": COST, "weights": "fixed 0.5/0.5"},
        "note": "合成玩具账本，非生产数据；正式基准须全量模式经审查后运行",
    }
    _write_outputs(outdir, monthly, stats, recon, checks, mapping, config, force)
    print("[dry] ALL PASS", flush=True)
    return 0


def run_full(outdir: Path, force: bool) -> int:
    # 重导入放在全量分支：dry-run 不触碰 CRSP/sklearn 依赖链。
    from exp_combo_methods import build_legs, rolling_alloc  # noqa: E402

    print("[1/5] build_legs(books=True)（重：CRSP全量面板）...", flush=True)
    legs_all, cand, holdings = build_legs(books=True)
    l5 = legs_all[LEGS].loc[LEG_START:].dropna()
    print(f"      l5: {len(l5)} 月 {l5.index[0].date()} .. {l5.index[-1].date()}")

    print("[2/5] rolling_alloc iv (warmup=60, reest=6, vol_win=36) + combined_net ...",
          flush=True)
    W = rolling_alloc(l5, "iv", warmup=WARMUP, reest=REEST)
    port = combined_net(holdings, W, cost=COST).dropna()
    if len(port) != EXPECTED_N:
        print(f"[warn] 有效月数 {len(port)} != 预期 {EXPECTED_N}（131），请核查数据末端")

    print("[3/5] 逐项对账 ...", flush=True)
    recon, checks = reconcile(holdings, W, legs=legs_all[LEGS])
    print(f"      硬校验 max diff = {checks['max_combined_net_diff']:.2e} "
          f"(< {RECON_TOL:g})  PASS")
    print(f"      naive加权和差(信息项,订单净额化+carry归一) max = "
          f"{checks['max_naive_weighted_gap_INFORMATIONAL']:.2e}")

    print("[4/5] rf 实现月匹配 + 新口径指标 ...", flush=True)
    rf_m = rf_monthly(load_rf_daily())
    monthly = align_realized(port, rf_m)
    # P1修复：用Period比较避免to_timestamp(how="end")纳秒末>午夜边界剔末月
    real_period = monthly["realized_month"].dt.to_period("M")
    mask = ((real_period >= pd.Period(WIN_START[:7], "M"))
            & (real_period <= pd.Period(WIN_END[:7], "M")))
    win = monthly.loc[mask]
    if len(win) != EXPECTED_N:
        raise ValueError(f"主窗实现月数 {len(win)} != {EXPECTED_N}（131），窗口边界错误")
    stats = stats_block(win["port_net"], win["rf"],
                        f"realized {WIN_START[:7]}..{WIN_END[:7]}")
    sm = {row["metric"]: row["value"] for row in stats}

    # 标签月匹配 rf 超额夏普：仅作旧→新映射参考（预注册§1 ~1.007）。
    rf_label = rf_m.reindex(port.index.to_period("M"))
    lab_mask = ((port.index >= pd.Timestamp("2015-01-01"))
                & (port.index <= pd.Timestamp("2025-11-30")))
    sharpe_label = sharpe_excess(port[lab_mask], rf_label.values[lab_mask])

    # 复现软校验：同一收益路径应重现 11-30 文档数字（CAGR/旧夏普/MDD）。
    repro = {
        "cagr_diff_vs_1130": sm["port_cagr"] - DOC_1130["cagr"],
        "sharpe_mean_std_diff_vs_1130":
            sm["sharpe_mean_std_DEPRECATED"] - DOC_1130["sharpe_mean_std"],
        "mdd_diff_vs_1130": sm["mdd"] - DOC_1130["mdd"],
    }
    ok = (abs(repro["cagr_diff_vs_1130"]) < 0.002
          and abs(repro["sharpe_mean_std_diff_vs_1130"]) < 0.02
          and abs(repro["mdd_diff_vs_1130"]) < 0.002)
    print(f"      复现11-30锚点: {'PASS' if ok else 'WARN 需人工核查'} {repro}")

    mapping = _caliber_mapping(sm["sharpe_rf_excess_STANDARD"], sharpe_label,
                               sm["port_cagr"], sm["mdd"])
    config = {
        "version": VERSION, "mode": "full", "commit": _commit_hash(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "pandas": pd.__version__, "numpy": np.__version__,
        "semantics": ("纯多空P&L(自然月,形成月标签,含10bp费,carry归下月,未含现金rf)"
                      " + 实现月rf超额(过渡口径)；总资本现金账本属P0-3"),
        "data": {"ff": _ff_version(),
                 "crsp": "data_loader.load_crsp（运行时加载，版本随仓库Data目录）",
                 "ipca_targets": "results/ipca_full_ols_holdings_20100101.csv(历史发布版K*=9)"},
        "params": {"legs": LEGS, "variant": ("equal", 1000, 0.60),
                   "small_band": "1001-3000", "alloc": "iv",
                   "warmup": WARMUP, "reest": REEST, "vol_win": VOL_WIN,
                   "cost": COST, "leg_start": LEG_START},
        "window": {"caliber": "实现月(label+1)", "start": WIN_START, "end": WIN_END,
                   "n_months": int(len(win)),
                   "formation_labels": "2015-01..2025-11"},
        "legs_shape": list(legs_all.shape),
        "legs_range": [str(legs_all.index[0].date()), str(legs_all.index[-1].date())],
        "reproduction_vs_1130": repro,
        "reproduction_pass": bool(ok),
        "sharpe_label_month_REFERENCE": sharpe_label,
    }
    print("[5/5] 落盘 ...", flush=True)
    _write_outputs(outdir, monthly, stats, recon, checks, mapping, config, force)
    print(pd.DataFrame(stats)[["metric", "value"]].to_string(index=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="P0-1 新口径生产基准复现+对账")
    ap.add_argument("--dry-run", action="store_true",
                    help="只跑合成玩具账本，不加载CRSP")
    ap.add_argument("--force", action="store_true",
                    help="显式允许覆盖本脚本先前落盘的同名产物")
    ap.add_argument("--outdir", type=Path, default=None)
    args = ap.parse_args()
    if args.dry_run:
        outdir = args.outdir or HERE / "dryrun"
        return run_dry(outdir, args.force)
    outdir = args.outdir or HERE
    return run_full(outdir, args.force)


if __name__ == "__main__":
    raise SystemExit(main())