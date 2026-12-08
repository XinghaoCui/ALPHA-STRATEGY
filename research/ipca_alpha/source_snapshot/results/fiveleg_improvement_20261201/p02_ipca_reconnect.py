# -*- coding: utf-8 -*-
"""P0-2 新固定IPCA接回五腿（预注册 PRE_REGISTRATION.md §3 P0-2）。

只读调用生产实现（ipca_window_compare / ipca_portfolio / exp_combo_methods /
holdings_ledger / walkforward_protocol / p01_baseline），不修改任何生产文件。

做什么
------
1. rf超额选K：复用 ipca_window_compare.fit_candidate_named / validation_ols_ipca /
   targets_for_model，但 K 选择目标改为 **rf超额夏普**（val_net − rf实现月，
   sqrt(12)*mean/std(ddof=1)）。新写 choose_k_rf_excess，不改原 choose_k。
   K 候选 [2,4,6,8,10]，2010 时点同规则（realized_at ≤ decision、refit_end < decision、
   选后 refit、冻结）。
2. 落盘逐股目标：选中 K 的 fixed 模型逐股 target_weight → ipca_fixed_targets.csv；
   完整结算收益/换手 → ipca_fixed_returns.csv（原 11-30 实验 main:424 del 了 targets）。
3. 接回五腿 + 6变体同窗比较（holdings_ledger 统一账本，形成收盘→次日收盘成交）：
   (a) 历史IPCA五腿（生产现状，发布版 K*=9，旧 mean/std 选K）
   (b) 新固定IPCA五腿（rf超额选K；mu=OLS FM b，cov=IPCA，与发布版同构造）
   (c) 严格行情四腿（剔IPCA，rolling iv 在4腿上重估）
   (d) OLS预期+IPCA协方差 @ 发布版 K*=9（同2010嵌套窗refit；隔离K值效应）
   (e) 固定/收缩预期+IPCA协方差（mu = 0.5*b_ols + 0.5*Γλ，固定先验不调参）
   (f) 纯最小方差(f_minvar, 截断长-only代理) / 简单分散(f_invvol, 逆idio波动长-only)
   辅助归因腿：aux_ipca_mu（IPCA预期Γλ+IPCA协方差）、aux_diag_cov（OLS预期+纯对角D）。
   腿级190完整结算月窗 + 组合级共同窗（rolling iv warmup60 → 2015+）并报
   rf超额夏普/CAGR/MDD/换手 + 配对12月区块CI。
4. --dry-run / --self-test：合成玩具（手算IPCA目标→账本→rf超额），不加载CRSP全量。
5. 落盘配置（commit/数据版本/K选择目标=rf超额/窗口）+ 旧新K映射。

收益语义（P1-1 修复，2026-12-02 审计；AGENT.md 统一绩效口径）
--------
- 腿/组合 net = 纯多空 P&L（自然月、形成月标签、含10bp交易费、跨月carry归下月），
  未含现金利息/融资/借券。**禁止对纯多空 P&L 直接机械减 rf**。
- 正式口径：每个 K / 五腿变体先接 P03 资本账本（pb_capital_config，
  p03_config_pb.json）形成 total_net（现金rf、proceeds、融资、借券各入账一次），
  再算 rf 超额夏普 = sqrt(12)*mean(total_net−rf实现月)/std(ddof=1)。
  K 选择目标与变体比较/配对CI 全部用该资本化口径。
- 单腿（零成本腿级诊断）只报 **纯P&L Sharpe**（√12·mean(net)/std(net,ddof=1)，
  不减 rf），列名 sharpe_pure_pnl_DIAGNOSTIC，不得与总资本标准夏普混名。
- rf 按**实现月**（label+1）严格匹配（p01.align_realized / p03.build_ledger）。
- 末完整期过滤：仅保留 delayed label 完整结算（realized_at 非空）的形成月，
  不把部分期年化成整月。

IPCA RESTATED 风险（明确标注）
------------------------------
IPCA 面板特征含 Compustat RESTATED 基本面（非严格 as-reported PIT），与生产发布版
同源同风险；本脚本不引入新的前视，但结论受 RESTATED 限制（预注册§7/§11）。
CRSP 价格为复权口径（生产同）。rf 为 Ken French 日度2位小数精度（已核实非损坏）。

用法
----
    py -3.14 -B results/fiveleg_improvement_20261201/p02_ipca_reconnect.py --dry-run
    py -3.14 -B results/fiveleg_improvement_20261201/p02_ipca_reconnect.py --self-test
    py -3.14 -B results/fiveleg_improvement_20261201/p02_ipca_reconnect.py
        全量（重：CRSP面板+IPCA拟合+五腿账本；审查通过后才允许运行，串行防OOM）。
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

# 轻量导入：不触发 CRSP/Compustat 数据加载。
from holdings_ledger import book_series, combined_net, target_book  # noqa: E402
from walkforward_protocol import (  # noqa: E402
    annual_decisions, refit_window, return_realization_dates,
)
import p01_baseline as p01  # noqa: E402
from p01_baseline import (  # noqa: E402
    align_realized, cagr, load_rf_daily, max_drawdown, rf_monthly,
    sharpe_excess, sharpe_mean_std_deprecated, stats_block,
)
import p03_capital_ledger as p03  # noqa: E402

VERSION = "p02-ipca-reconnect-v1"
K_CANDIDATES = (2, 4, 6, 8, 10)
COST = 0.0010                      # flat 10bp，与生产 C10 / factor_eval.COST 一致
LEGS5 = ["core", "small", "wq40Q", "neissQ", "ipca"]
LEGS4 = ["core", "small", "wq40Q", "neissQ"]
LEG_START = "2010-01-01"
WARMUP, REEST, VOL_WIN = 60, 6, 36   # 生产 rolling_alloc("iv") 默认（已采纳基线）
PUBLISHED_K_DEFAULT = 9            # 历史发布版 K*（ipca_full_meta_20100101.csv 核实=9）
SHRINK_WEIGHT = 0.5                # (e) 固定收缩先验：0.5*b_ols + 0.5*Γλ，不调参
P01_WIN = ("2015-02", "2025-12")   # P0-1 主窗（实现月）；本脚本再交完整结算过滤
RESULTS = ROOT / "results"
PUBLISHED_HOLDINGS = RESULTS / "ipca_full_ols_holdings_20100101.csv"
PUBLISHED_META = RESULTS / "ipca_full_meta_20100101.csv"
FF_PATH = ROOT / "Data" / "ff_factors_daily.parquet"
BLOCK, DRAWS, SEED = 12, 4000, 20261201


def _iwc():
    """Lazy import ipca_window_compare（import 安全，不加载数据）。"""
    import ipca_window_compare as iwc
    return iwc


def _ipca_portfolio():
    import ipca_portfolio as ip
    return ip


# ----------------------------------------------------------------------
# rf 超额选K（新写，不改原 choose_k）
# ----------------------------------------------------------------------
def load_capital_config(fname: str = "p03_config_pb.json") -> p03.CapitalConfig:
    """P03 资本配置（默认 PB，与 b4/rp2 读取方式一致）；文件缺失用默认并标注。"""
    cfg = p03.CapitalConfig()
    p = HERE / fname
    if p.exists():
        for k, v in json.loads(p.read_text(encoding="utf-8")).items():
            if not hasattr(cfg, k):
                raise ValueError(f"unknown capital config key {k}")
            setattr(cfg, k, v)
    cfg.validate()
    return cfg


def validate_univ(univ: int) -> None:
    """P2-4 闸门：build_leg_variants 内部固定 top3000，--univ 非3000会混合
    universe（本地面板与生产五腿不同池）。全链路传参未实现前限制 ==3000。"""
    if int(univ) != 3000:
        raise ValueError(
            f"--univ={univ} 不支持：build_leg_variants 固定 top3000，"
            "非默认 universe 会混合跨面板口径（审计 P2-4）。仅允许 3000。")


def assert_cross_panel_consistent(ref: pd.Series, local: pd.Series,
                                  tol: float, label: str) -> float:
    """P2-1 加固跨面板一致性：完整索引相等 + NaN位置相等 + 非空共同有限样本
    + 有限最大差。旧写法只比索引交集，空交集/缺月/NaN差会空真通过。"""
    ref = pd.Series(ref)
    local = pd.Series(local)
    if not ref.index.equals(local.index):
        raise RuntimeError(f"{label}: 跨面板索引不一致（完整索引校验，P2-1加固）")
    if not (ref.isna() == local.isna()).all():
        raise RuntimeError(f"{label}: 跨面板NaN位置不一致（P2-1加固）")
    both = ref.notna()
    if not bool(both.any()):
        raise RuntimeError(f"{label}: 无共同有限观测（P2-1加固）")
    diff = float((ref[both] - local[both]).abs().max())
    if not np.isfinite(diff) or diff > tol:
        raise RuntimeError(f"{label}: 跨面板不一致 max diff={diff} (tol={tol})")
    return diff


def excess_frame(net: pd.Series, rf_m: pd.Series) -> pd.DataFrame:
    """形成月标签 net → 实现月(label+1) rf 严格对齐（缺 rf 直接报错）。"""
    return align_realized(pd.Series(net).dropna(), rf_m)


def rf_excess_sharpe(net: pd.Series, rf_m: pd.Series) -> float:
    """标准 rf 超额夏普：sqrt(12)*mean(net−rf实现月)/std(ddof=1)。

    **口径警告（P1-1）**：net 必须是已接 P03 资本账本的 total_net（含现金利息/
    融资/借券，rf 入账一次）。禁止把未资本化的纯多空 P&L 直接传入——那会机械
    多减一次 rf（AGENT.md:20-23）。纯多空诊断请用 sharpe_pure_pnl（不减 rf）。
    """
    m = excess_frame(net, rf_m)
    return sharpe_excess(m["port_net"], m["rf"])


def sharpe_pure_pnl(net: pd.Series) -> float:
    """纯P&L Sharpe（诊断口径）：√12·mean(net)/std(net,ddof=1)，**不减 rf**。

    用于未接资本账本的零成本/单腿 P&L 诊断；不得冒充总资本标准夏普。
    """
    return sharpe_mean_std_deprecated(net)


def validation_replica(validation, months, d, names, gamma, covf,
                       d_master, mpos, b_ols):
    """只读复刻 iwc.validation_ols_ipca 的成交/账本路径，额外返回逐月目标。

    与生产同一守卫（≥100股、特征全有限、≥50有限outcome、next_close可成交过滤）
    与同一 production 原语（ipca_portfolio.tangency_ls / period_ledger）。
    返回 (ret, turnover, targets)；choose_k 内与生产 validation_ols_ipca 输出
    逐位硬核对（<1e-12），保证资本化敞口与权威验证收益完全同源。
    不读任何未来信息：target 只用形成月特征，outcome 为 delayed label。
    """
    ip = _ipca_portfolio()
    days = d.close.index
    gross, turnover, used, targets = [], [], [], {}
    previous = None
    for t in pd.DatetimeIndex(months):
        group = validation[validation["t"] == t]
        if len(group) < 100:
            continue
        permnos = group["permno"].to_numpy()
        instruments = group[names].to_numpy(float)
        outcome = group["ret"].to_numpy(float)
        if not np.isfinite(instruments).all() or np.isfinite(outcome).sum() < 50:
            continue
        positions = np.array([mpos[p] for p in permnos])
        beta = instruments @ gamma
        target = ip.tangency_ls(instruments @ b_ols, beta, covf,
                                d_master[positions])
        target = pd.Series(target, index=permnos)
        location = days.get_loc(t) + 1
        if location >= len(days):
            continue
        executable = d.close.iloc[location].reindex(target.index)
        target = target.where(executable.notna() & executable.gt(0), 0.0)
        period_gross, traded, previous = ip.period_ledger(target, outcome, previous)
        used.append(t)
        gross.append(period_gross)
        turnover.append(traded)
        targets[t] = target
    idx = pd.DatetimeIndex(used)
    return (pd.Series(gross, index=idx, dtype=float),
            pd.Series(turnover, index=idx, dtype=float), targets)


def capital_excess_sharpe(net: pd.Series, targets: dict, rf_m: pd.Series,
                          cfg: p03.CapitalConfig) -> float:
    """P1-1 核心：纯多空 net + 逐月目标敞口 → P03 资本账本 → rf 超额夏普。

    每个形成月从目标提取 L/S（F=0，验证腿无期货），ls_net=net（含10bp费），
    接同一资本配置形成 total_net（现金rf/proceeds/融资/借券各入账一次），
    再 sqrt(12)*mean(total_net−rf实现月)/std(ddof=1)。
    """
    rows = []
    for t in sorted(targets):
        s = pd.Series(targets[t], dtype=float)
        rows.append({"date": pd.Timestamp(t),
                     "ls_net": float(net.loc[t]),
                     "long_notional": float(s[s > 0].sum()),
                     "short_notional": float(-s[s < 0].sum()),
                     "futures_notional": 0.0})
    if not rows:
        raise ValueError("capital_excess_sharpe: empty validation targets")
    exp = pd.DataFrame(rows).set_index("date")
    led, _ = p03.build_ledger(exp, rf_m, cfg)
    return sharpe_excess(led["total_net"], led["rf"])


def assert_realized(months, realized_at: pd.Series, decision: pd.Timestamp,
                    label: str) -> None:
    """P0 闸门：所有用于拟合/选K的月份必须 realized_at ≤ decision（完整结算）。"""
    months = pd.DatetimeIndex(months)
    ra = realized_at.reindex(months)
    bad = months[ra.isna() | ra.gt(pd.Timestamp(decision))]
    if len(bad):
        raise ValueError(
            f"{label}: {len(bad)} 个月在 {pd.Timestamp(decision).date()} 尚未完整结算"
            f"（realized_at 缺失或晚于决策）：{[str(t.date()) for t in bad[:5]]}")


def select_k_from_table(table: pd.DataFrame,
                        score_col: str = "val_rf_excess_sharpe") -> int:
    """eligibility（分数有限 & 非弱识别）→ argmax → 数值平手取最小K（确定性）。"""
    eligible = table[table[score_col].notna() & ~table["weak_id"].astype(bool)]
    if eligible.empty:
        raise ValueError("No eligible K in validation (rf-excess objective)")
    best = eligible[score_col].max()
    tied = eligible[np.isclose(eligible[score_col], best, rtol=1e-12, atol=1e-14)]
    return int(tied["K"].min())


def choose_k_rf_excess(inner_train, validation, validation_months, d, names,
                       master, mpos, max_iter, rf_m, realized_at, decision,
                       candidates=K_CANDIDATES, cap_cfg=None):
    """内层验证集上按 **资本化rf超额夏普** 选K（P0-2 目标，P1-1 修复）。

    与 ipca_window_compare.choose_k 差异 = 评分目标：
    旧 score = sharpe(net)（mean/std，无rf）；
    新 score = 纯多空 net 先接 P03 资本账本（cap_cfg，默认 PB 配置）形成
    total_net，再 sqrt(12)*mean(total_net−rf实现月)/std(ddof=1)。
    **禁止纯多空 P&L 直接减 rf**（AGENT.md:20-23）。
    样本切分/realized_at 过滤/弱识别排除/平手规则完全同原规则。
    fit/eval 函数经 _iwc() 动态取属性 → 测试可 monkeypatch 注入合成桩；
    validation_replica 为本模块函数，测试同样可注入（提供与桩一致的目标）。
    每个 K 的 replica 收益/换手与生产 validation_ols_ipca 逐位硬核对。
    """
    iwc = _iwc()
    ip = _ipca_portfolio()
    cap_cfg = load_capital_config() if cap_cfg is None else cap_cfg
    decision = pd.Timestamp(decision)
    assert_realized(inner_train["t"].unique(), realized_at, decision, "inner_train")
    assert_realized(validation_months, realized_at, decision, "validation")
    b_ols = ip.fm_ols_b(inner_train, names)
    rows = []
    for K in candidates:
        started = time.time()
        try:
            model, gamma, lam, covf, d_master, ridged = iwc.fit_candidate_named(
                inner_train, names, K, master, mpos, max_iter)
            val_ret, val_to, pred_r2, weak = iwc.validation_ols_ipca(
                validation, validation_months, d, names, gamma, lam, covf,
                d_master, mpos, b_ols)
            net = val_ret - 2 * COST * val_to
            # 资本化敞口来源：只读复刻验证账本（同守卫/同生产原语），硬核对。
            rep_ret, rep_to, vtargets = validation_replica(
                validation, validation_months, d, names, gamma, covf,
                d_master, mpos, b_ols)
            if not rep_ret.index.equals(val_ret.index):
                raise RuntimeError("validation replica 索引与生产不一致（P0）")
            if len(val_ret) and not np.allclose(rep_ret.values, val_ret.values,
                                                atol=1e-12, rtol=0):
                raise RuntimeError("validation replica 收益与生产不一致（P0）")
            if len(val_to) and not np.allclose(rep_to.values, val_to.values,
                                               atol=1e-12, rtol=0):
                raise RuntimeError("validation replica 换手与生产不一致（P0）")
            score = capital_excess_sharpe(net, vtargets, rf_m, cap_cfg)
            old_score = sharpe_pure_pnl(net)
            error = ""
        except Exception as exc:
            score, old_score, pred_r2, weak, ridged = (np.nan, np.nan, np.nan,
                                                       True, False)
            val_ret, val_to = pd.Series(dtype=float), pd.Series(dtype=float)
            error = f"{type(exc).__name__}: {exc}"
        rows.append({
            "K": K,
            "val_rf_excess_sharpe": score,
            "val_net_sharpe_old_DEPRECATED": old_score,
            "val_pred_r2": pred_r2,
            "val_turnover": float(val_to.mean()) if len(val_to) else np.nan,
            "val_months": int(len(val_ret)),
            "weak_id": bool(weak),
            "ridged": bool(ridged),
            "seconds": time.time() - started,
            "error": error,
        })
    table = pd.DataFrame(rows)
    chosen = select_k_from_table(table)
    return chosen, table


# ----------------------------------------------------------------------
# 固定嵌套（2010 选K一次，冻结）+ 逐股目标落盘
# ----------------------------------------------------------------------
def fixed_nested_rf(z, d, names, master, mpos, formations, realized_at,
                    start_year, max_iter, rf_m, cap_cfg=None):
    """同 fixed_nested_once 规则，但选K目标 = 资本化rf超额夏普；保留 targets/params。"""
    iwc = _iwc()
    ip = _ipca_portfolio()
    decisions = annual_decisions(formations, f"{start_year}-01-01")
    if len(decisions) == 0:
        raise ValueError("No fixed-nested decision is available")
    decision = decisions[0]
    window = refit_window(formations, realized_at, decision, None, 36,
                          min_train_months=36)
    if window is None:
        raise ValueError(f"Insufficient history for fixed_nested at {decision}")
    assert_realized(window.refit, realized_at, decision, "refit")
    if window.refit.max() >= decision:
        raise ValueError("refit_end must be strictly before decision")

    inner = iwc.slice_months(z, window.inner_train).dropna(subset=["ret"])
    validation = iwc.slice_months(z, window.validation)
    chosen, grid = choose_k_rf_excess(
        inner, validation, window.validation, d, names, master, mpos,
        max_iter, rf_m, realized_at, decision, cap_cfg=cap_cfg)
    grid.insert(0, "method", "fixed_nested_rf")
    grid.insert(1, "decision", decision)

    refit = iwc.slice_months(z, window.refit).dropna(subset=["ret"])
    _, gamma, lam, covf, d_master, ridged = iwc.fit_candidate_named(
        refit, names, chosen, master, mpos, max_iter)
    b_ols = ip.fm_ols_b(refit, names)
    deployment = formations[formations >= decision]
    targets = iwc.targets_for_model(z, deployment, names, gamma, covf,
                                    d_master, mpos, b_ols)
    audit = pd.DataFrame([{
        "method": "fixed_nested_rf",
        "decision": decision,
        "train_start": window.inner_train.min(),
        "train_end": window.inner_train.max(),
        "validation_start": window.validation.min(),
        "validation_end": window.validation.max(),
        "refit_start": window.refit.min(),
        "refit_end": window.refit.max(),
        "latest_realized_at": realized_at.loc[window.refit].max(),
        "K": chosen,
        "selection_objective": "total_capital_rf_excess_sharpe_realized_month(P03)",
        "ridged": ridged,
        "deployment_start": deployment.min(),
        "deployment_end": deployment.max(),
        "n_targets": sum(t in targets for t in deployment),
    }])
    params = {"gamma": gamma, "lam": lam, "covf": covf, "d_master": d_master,
              "b_ols": b_ols, "chosen": chosen, "decision": decision,
              "window": window, "deployment": deployment, "targets": targets}
    return targets, audit, grid, params


def fixed_targets_frame(targets: dict) -> pd.DataFrame:
    """逐股目标表（生产接线所需；date/permno/target_weight）。"""
    rows = []
    for t in sorted(targets):
        s = targets[t]
        for permno, w in s.items():
            rows.append({"date": t, "permno": int(permno), "target_weight": float(w)})
    df = pd.DataFrame(rows, columns=["date", "permno", "target_weight"])
    if df.duplicated(["date", "permno"]).any():
        raise ValueError("Duplicate (date, permno) in fixed targets")
    return df


def write_fixed_targets(targets: dict, path: Path) -> pd.DataFrame:
    df = fixed_targets_frame(targets)
    df.to_csv(path, index=False)
    return df


# ----------------------------------------------------------------------
# 变体目标构造（全部只用形成月特征 + 冻结模型参数，不读任何 ret）
# ----------------------------------------------------------------------
def _formation_groups(z, months, names, mpos):
    """与 targets_for_model 相同的月守卫：≥100股、特征全有限。不读 ret。"""
    for t in pd.DatetimeIndex(months):
        group = z[z["t"] == t]
        if len(group) < 100:
            continue
        permnos = group["permno"].to_numpy()
        instruments = group[names].to_numpy(float)
        if not np.isfinite(instruments).all():
            continue
        positions = np.array([mpos[p] for p in permnos])
        yield t, permnos, positions, instruments


def targets_diag(z, months, names, gamma, d_master, mpos, b_ols):
    """辅助归因：OLS预期 + 纯对角D协方差（无因子结构）。w ∝ mu/D，gross=1。"""
    out = {}
    for t, permnos, positions, instruments in _formation_groups(z, months, names, mpos):
        mu = instruments @ b_ols
        D = np.maximum(d_master[positions], 1e-8)
        w = mu / D
        g = np.abs(w).sum()
        w = w / g if g > 0 else w
        if np.isfinite(w).all():
            out[t] = pd.Series(w, index=permnos)
    return out


def targets_minvar(z, months, names, gamma, covf, d_master, mpos):
    """(f1) 纯最小方差代理：w ∝ Σ⁻¹1（Woodbury），截负归一长-only。

    非精确约束QP（截断+重归一为代理），如实标注；Σ=B covf B'+diag(D)。
    """
    ip = _ipca_portfolio()
    out = {}
    for t, permnos, positions, instruments in _formation_groups(z, months, names, mpos):
        beta = instruments @ gamma
        raw = ip.tangency_ls(np.ones(len(permnos)), beta, covf, d_master[positions])
        w = np.clip(raw, 0.0, None)
        s = w.sum()
        w = w / s if s > 0 else np.ones(len(permnos)) / len(permnos)
        if np.isfinite(w).all():
            out[t] = pd.Series(w, index=permnos)
    return out


def targets_invvol(z, months, names, d_master, mpos):
    """(f2) 简单分散/低波：逆idio波动长-only，w ∝ 1/sqrt(D)，sum=1。"""
    out = {}
    for t, permnos, positions, instruments in _formation_groups(z, months, names, mpos):
        D = np.maximum(d_master[positions], 1e-8)
        w = 1.0 / np.sqrt(D)
        w = w / w.sum()
        if np.isfinite(w).all():
            out[t] = pd.Series(w, index=permnos)
    return out


def build_variant_targets(z, names, master, mpos, params, published_k, max_iter):
    """在 (b) 冻结模型基础上构造其余变体目标（同一部署月、同一PIT守卫）。

    (d) 发布版K*=9 同窗refit（隔离K值效应）；(e) 收缩mu；辅助IPCA mu / 对角cov；
    (f) minvar / invvol。全部不读 ret。
    """
    iwc = _iwc()
    ip = _ipca_portfolio()
    gamma, lam, covf = params["gamma"], params["lam"], params["covf"]
    d_master, b_ols = params["d_master"], params["b_ols"]
    deployment, window = params["deployment"], params["window"]
    refit = iwc.slice_months(z, window.refit).dropna(subset=["ret"])

    out = {"b_fixed_rf": params["targets"]}
    _, gk, lk, cfk, dmk, ridged_k = iwc.fit_candidate_named(
        refit, names, published_k, master, mpos, max_iter)
    bk = ip.fm_ols_b(refit, names)
    out["d_ols_kpub"] = iwc.targets_for_model(z, deployment, names, gk, cfk,
                                              dmk, mpos, bk)
    b_shrunk = SHRINK_WEIGHT * b_ols + (1.0 - SHRINK_WEIGHT) * (gamma @ lam)
    out["e_shrunk_mu"] = iwc.targets_for_model(z, deployment, names, gamma, covf,
                                               d_master, mpos, b_shrunk)
    out["aux_ipca_mu"] = iwc.targets_for_model(z, deployment, names, gamma, covf,
                                               d_master, mpos, gamma @ lam)
    out["aux_diag_cov"] = targets_diag(z, deployment, names, gamma, d_master,
                                       mpos, b_ols)
    out["f_minvar"] = targets_minvar(z, deployment, names, gamma, covf, d_master, mpos)
    out["f_invvol"] = targets_invvol(z, deployment, names, d_master, mpos)
    extra_audit = pd.DataFrame([{
        "method": "published_k_refit",
        "decision": params["decision"],
        "refit_start": window.refit.min(),
        "refit_end": window.refit.max(),
        "K": published_k,
        "selection_objective": "fixed_published_K(no_selection)",
        "ridged": ridged_k,
        "deployment_start": deployment.min(),
        "deployment_end": deployment.max(),
        "n_targets": sum(t in out["d_ols_kpub"] for t in deployment),
    }])
    return out, extra_audit, {"b_shrunk": b_shrunk, "published_k": published_k}


# ----------------------------------------------------------------------
# 账本：腿级 book / natural net / 五腿组合
# ----------------------------------------------------------------------
def ipca_leg_book(d, targets):
    """统一账本：形成收盘信号 → 次一交易日收盘成交（next_close）。"""
    dates = pd.DatetimeIndex(sorted(targets))
    empty = pd.Series(dtype=float)
    return target_book(d, lambda t, i: targets.get(t, empty), dates, COST,
                       execution_prices=d.close, execution_clock="next_close")


def leg_natural(book, cost=COST) -> pd.DataFrame:
    """单腿自然月 net/cost/turnover（carry归下月），与生产 _natural_book_series 同。"""
    if not book:
        return pd.DataFrame(columns=["net", "cost", "turnover"])
    idx = pd.DatetimeIndex(sorted(book))
    return combined_net({"sleeve": book}, pd.DataFrame({"sleeve": 1.0}, index=idx),
                        cost=cost, details=True)


def settled_only(net: pd.Series, realized_at: pd.Series) -> pd.Series:
    """末完整期过滤：仅保留 delayed label 完整结算的形成月。"""
    settled = realized_at[realized_at.notna()].index
    return pd.Series(net).dropna().loc[lambda s: s.index.isin(settled)]


def composite_series(holdings, leg_names, rf_m, realized_at):
    """五腿（或四腿）组合：生产 rolling iv 配比 + combined_net + 实现月rf。

    返回纯多空 P&L 帧（诊断/腿序列用）；正式资本化指标见
    capital_composite_frame（P1-1：禁止对本帧 port_net 直接减 rf 作正式夏普）。
    """
    from exp_combo_methods import rolling_alloc
    legs_nat = pd.DataFrame({name: leg_natural(holdings[name])["net"]
                             for name in leg_names})
    l5 = legs_nat.loc[LEG_START:].dropna()
    W = rolling_alloc(l5, "iv", warmup=WARMUP, reest=REEST, vol_win=VOL_WIN)
    det = combined_net(holdings, W, cost=COST, details=True)
    port = settled_only(det["net"], realized_at)
    monthly = align_realized(port, rf_m)
    monthly["turnover"] = det["turnover"].reindex(port.index).values
    return monthly, det, W, legs_nat


def capital_composite_frame(holdings, W, det, rf_m, realized_at, cap_cfg):
    """P1-1 正式口径：五腿组合敞口 → P03 资本账本帧（total_net/rf/excess_total）。

    与纯多空帧同一完整结算过滤（realized_at 非空的形成月），同一 W/费用。
    现金利息、proceeds、融资、借券、基差各入账一次后再减实现月 rf。
    """
    exp = p03.exposure_from_books(holdings, W, cost=COST)
    led, recon = p03.build_ledger(exp, rf_m, cap_cfg)
    led = led.reset_index()                      # formation_date 列
    settled = realized_at[realized_at.notna()].index
    led = led[led["formation_date"].isin(settled)].reset_index(drop=True)
    led["turnover"] = det["turnover"].reindex(led["formation_date"]).values
    return led, recon


def paired_block_ci_excess(candidate: pd.Series, baseline: pd.Series,
                           block=BLOCK, draws=DRAWS, seed=SEED) -> dict:
    """配对循环12月区块bootstrap：ΔSharpe(ddof=1) 与 Δ算术年化收益。

    输入口径由调用方决定且两序列必须同口径：
    - 资本化 excess_total（total_net−rf实现月）→ Δ标准rf超额夏普（正式）；
    - 纯多空 net（不减rf）→ Δ纯P&L Sharpe（诊断，列名须标 DIAGNOSTIC）。
    与 ipca_window_compare.paired_block_ci 同区块方案，夏普为 √12·mean/std。
    """
    pair = pd.concat([candidate.rename("candidate"), baseline.rename("baseline")],
                     axis=1).dropna()
    n = len(pair)
    if n < 36:
        return {"delta_sharpe_lo": np.nan, "delta_sharpe_hi": np.nan,
                "delta_ann_lo": np.nan, "delta_ann_hi": np.nan}
    rng = np.random.default_rng(seed)
    starts = np.arange(n)
    values = pair.to_numpy(float)
    delta_sharpe, delta_ann = [], []
    for _ in range(draws):
        selected = []
        while len(selected) < n:
            start = int(rng.choice(starts))
            selected.extend((start + np.arange(block)) % n)
        sample = values[np.asarray(selected[:n])]
        c, b = sample[:, 0], sample[:, 1]
        cs, bs = np.std(c, ddof=1), np.std(b, ddof=1)
        if cs > 0 and bs > 0:
            delta_sharpe.append(np.sqrt(12) * (np.mean(c) / cs - np.mean(b) / bs))
        delta_ann.append((np.mean(c) - np.mean(b)) * 12)
    return {
        "delta_sharpe_lo": float(np.quantile(delta_sharpe, 0.025)),
        "delta_sharpe_hi": float(np.quantile(delta_sharpe, 0.975)),
        "delta_ann_lo": float(np.quantile(delta_ann, 0.025)),
        "delta_ann_hi": float(np.quantile(delta_ann, 0.975)),
    }


def window_mask(monthly: pd.DataFrame, start=None, end=None) -> pd.Series:
    rp = monthly["realized_month"].dt.to_period("M")
    mask = pd.Series(True, index=monthly.index)
    if start is not None:
        mask &= rp >= pd.Period(start, "M")
    if end is not None:
        mask &= rp <= pd.Period(end, "M")
    return mask


def summary_row(name, monthly, window, turnover=None,
                caliber: str = "total_capital") -> dict:
    """汇总行。caliber 决定口径（P1-1，禁混名）：

    - total_capital：monthly 为 P03 资本账本帧（total_net/rf/excess_total），
      正式指标 stats_block(total_net, rf)，含 sharpe_rf_excess_STANDARD。
    - pure_pnl：monthly 为纯多空 P&L 帧（port_net），只报诊断指标
      （sharpe_pure_pnl_DIAGNOSTIC，不减 rf；不报任何 rf 相对指标）。
    """
    sub = monthly.loc[window_mask(monthly, *window)] if window != (None, None) \
        else monthly
    if len(sub) < 3:
        raise ValueError(f"{name}: window too short ({len(sub)})")
    if caliber == "total_capital":
        stats = {r["metric"]: r["value"]
                 for r in stats_block(sub["total_net"], sub["rf"], "x")}
        row = {
            "variant": name,
            "caliber": "total_capital",
            "window_start": str(sub["realized_month"].min().date()),
            "window_end": str(sub["realized_month"].max().date()),
            "n_months": int(len(sub)),
            "port_cagr": stats["port_cagr"],
            "rf_cagr": stats["rf_cagr"],
            "cagr_diff": stats["cagr_diff"],
            "geo_excess_cagr": stats["geo_excess_cagr"],
            "sharpe_rf_excess_STANDARD": stats["sharpe_rf_excess_STANDARD"],
            "sharpe_mean_std_DEPRECATED": stats["sharpe_mean_std_DEPRECATED"],
            "vol_annual": stats["vol_annual"],
            "mdd": stats["mdd"],
            "cvar95": stats["cvar95"],
            "worst_month": stats["worst_month"],
        }
    elif caliber == "pure_pnl":
        net = sub["port_net"]
        row = {
            "variant": name,
            "caliber": "pure_pnl_DIAGNOSTIC",
            "window_start": str(sub["realized_month"].min().date()),
            "window_end": str(sub["realized_month"].max().date()),
            "n_months": int(len(sub)),
            "port_cagr": cagr(net),
            "sharpe_pure_pnl_DIAGNOSTIC": sharpe_pure_pnl(net),
            "vol_annual": float(net.std(ddof=1) * np.sqrt(12.0)),
            "mdd": max_drawdown(net),
            "cvar95": p01.cvar(net, 0.05),
            "worst_month": float(net.min()),
        }
    else:
        raise ValueError(f"unknown caliber {caliber}")
    if turnover is not None:
        row["turnover_mean"] = float(np.nanmean(np.asarray(turnover, dtype=float)))
    return row


def ff_monthly(d) -> pd.DataFrame:
    cols = ["mktrf", "smb", "hml"]
    per = d.ff.index.to_period("M")
    return (1.0 + d.ff[cols]).groupby(per).prod() - 1.0


def style_betas(leg_net: pd.Series, ffm: pd.DataFrame) -> dict:
    """腿自然月net（形成月标签）对实现月FF3的OLS暴露（含截距）。"""
    net = leg_net.dropna()
    real = net.index.to_period("M") + 1
    X = ffm.reindex(real)
    ok = np.isfinite(net.values) & np.isfinite(X.values).all(axis=1)
    if ok.sum() < 24:
        return {"beta_mkt": np.nan, "beta_smb": np.nan, "beta_hml": np.nan,
                "style_r2": np.nan, "n_style": int(ok.sum())}
    y = net.values[ok]
    A = np.column_stack([np.ones(ok.sum()), X.values[ok]])
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    resid = y - A @ coef
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(resid @ resid) / sst if sst > 0 else np.nan
    return {"beta_mkt": float(coef[1]), "beta_smb": float(coef[2]),
            "beta_hml": float(coef[3]), "style_r2": r2, "n_style": int(ok.sum())}


def exposure_stats(targets: dict) -> dict:
    nets = [float(s.sum()) for s in targets.values()]
    gross = [float(s.abs().sum()) for s in targets.values()]
    return {"net_exposure_mean": float(np.mean(nets)) if nets else np.nan,
            "gross_exposure_mean": float(np.mean(gross)) if gross else np.nan}


# ----------------------------------------------------------------------
# 合成玩具（dry-run / self-test 共用；手算可验证，不加载 CRSP）
# ----------------------------------------------------------------------
def toy_calendar():
    days = pd.bdate_range("2015-01-01", "2015-05-31")
    me = pd.DatetimeIndex(days.to_series().groupby(days.to_period("M")).max().values)
    return days, me


def toy_d(n_names=120):
    """合成日度面板：确定性小收益，close=10·cumprod(1+ret)。"""
    days, me = toy_calendar()
    rng = np.random.default_rng(7)
    permnos = np.arange(10001, 10001 + n_names)
    ret = pd.DataFrame(rng.normal(0.0005, 0.01, (len(days), n_names)),
                       index=days, columns=permnos)
    close = 10.0 * (1.0 + ret).cumprod()
    return SimpleNamespace(close=close, ret=ret, rebal=me), me


def toy_z(me, n_names=120):
    """合成面板：2特征，120股×3形成月；ret 列仅供PIT扰动测试（目标构造不读）。"""
    rng = np.random.default_rng(11)
    rows = []
    for j, t in enumerate(me[:3]):
        a = np.linspace(-1, 1, n_names) + 0.01 * j
        b = np.linspace(1, -1, n_names) - 0.01 * j
        rows.append(pd.DataFrame({
            "t": t, "permno": np.arange(10001, 10001 + n_names),
            "a": a, "b": b, "ret": rng.normal(0.005, 0.02, n_names),
        }))
    return pd.concat(rows, ignore_index=True)


def toy_rf_m():
    days = pd.bdate_range("2015-01-01", "2015-05-31")
    level = {1: 0.0001, 2: 0.0002, 3: 0.0003, 4: 0.00015, 5: 0.0002}
    daily = pd.Series([level[d.month] for d in days], index=days, name="rf")
    return rf_monthly(daily)


def toy_model_targets(z, me, n_names=120):
    """手算可验证的IPCA目标：gamma=I2, covf=0.01·I2, D=0.04, b_ols=[.01,-.01]。

    3个形成月（2015-01/02/03）；日历到2015-05 → 第3月延迟退出完整可观测。
    """
    iwc = _iwc()
    names = ["a", "b"]
    gamma = np.eye(2)
    covf = 0.01 * np.eye(2)
    d_master = np.full(n_names, 0.04)
    mpos = {p: i for i, p in enumerate(np.arange(10001, 10001 + n_names))}
    b_ols = np.array([0.01, -0.01])
    targets = iwc.targets_for_model(z, me[:3], names, gamma, covf, d_master,
                                    mpos, b_ols)
    return targets, names, gamma, covf, d_master, mpos, b_ols


def toy_hand_gross(d, targets, me):
    """手算 next-close 入场持有收益：rows i0+2 .. i1+1 复利（独立于账本代码）。"""
    days = d.close.index
    out = {}
    for k, t in enumerate(me[:-1]):
        if t not in targets:
            continue
        i0, i1 = days.get_loc(t), days.get_loc(me[k + 1])
        block = d.ret.iloc[i0 + 2:i1 + 2]
        hold = (1.0 + block).prod() - 1.0
        w = targets[t]
        out[t] = float(w @ hold.reindex(w.index).fillna(0.0))
    return pd.Series(out)


# ----------------------------------------------------------------------
# self-test（P0 闸门：选K只用已实现历史 / 目标构造不读未来收益 / 次日成交 / rf实现月）
# ----------------------------------------------------------------------
def self_test():
    iwc = _iwc()
    ip = _ipca_portfolio()
    rng = np.random.default_rng(3)

    # 1. rf超额夏普公式手算（ddof=1，实现月rf）。
    idx = pd.date_range("2015-01-31", periods=4, freq="ME")
    net = pd.Series([0.01, 0.02, -0.01, 0.03], index=idx)
    rf_m = pd.Series([0.001, 0.002, 0.001, 0.003, 0.002],
                     index=pd.period_range("2015-01", periods=5, freq="M"))
    e = net.values - np.array([0.002, 0.001, 0.003, 0.002])
    hand = np.sqrt(12) * e.mean() / np.std(e, ddof=1)
    assert abs(rf_excess_sharpe(net, rf_m) - hand) < 1e-12
    assert abs(rf_excess_sharpe(net, rf_m) - sharpe_mean_std_deprecated(net)) > 1e-6

    # 2. 选K只用已实现历史：未来/未结算月必须报错。
    realized = pd.Series([idx[1], idx[2], idx[3], pd.NaT], index=idx)
    decision = idx[2]
    assert_realized(idx[:2], realized, decision, "ok")
    try:
        assert_realized(idx[:3], realized, decision, "future")
        raise AssertionError("guard did not catch unrealized month")
    except ValueError:
        pass
    try:
        assert_realized([idx[3]], realized, decision, "nat")
        raise AssertionError("guard did not catch NaT realized_at")
    except ValueError:
        pass

    # 3. select_k：argmax / 平手取小K / 弱识别排除。
    tab = pd.DataFrame({"K": [2, 4, 6], "val_rf_excess_sharpe": [0.5, 0.9, 0.9],
                        "weak_id": [False, False, False]})
    assert select_k_from_table(tab) == 4
    tab.loc[2, "weak_id"] = True
    assert select_k_from_table(tab) == 4
    tab.loc[1, "weak_id"] = True
    assert select_k_from_table(tab) == 2

    # 4. 目标构造不读收益：扰动全部 ret（含未来月）→ 目标逐位不变。
    d, me = toy_d()
    z = toy_z(me)
    targets, names, gamma, covf, d_master, mpos, b_ols = toy_model_targets(z, me)
    z2 = z.copy()
    z2["ret"] = z2["ret"] * 50.0 + 9.0
    t2 = iwc.targets_for_model(z2, me[:3], names, gamma, covf, d_master, mpos, b_ols)
    assert set(t2) == set(targets)
    for t in targets:
        np.testing.assert_allclose(t2[t].values, targets[t].values, atol=0, rtol=0)
    for builder in (targets_diag(z2, me[:3], names, gamma, d_master, mpos, b_ols),
                    targets_minvar(z2, me[:3], names, gamma, covf, d_master, mpos),
                    targets_invvol(z2, me[:3], names, d_master, mpos)):
        assert len(builder) == 3 and all(np.isfinite(s.values).all()
                                         for s in builder.values())

    # 5. tangency Woodbury vs 直接求逆（手算独立实现）。
    B = rng.normal(0, 1, (6, 2))
    cf = np.array([[0.02, 0.003], [0.003, 0.01]])
    D = rng.uniform(0.01, 0.05, 6)
    mu = rng.normal(0, 0.01, 6)
    Sigma = B @ cf @ B.T + np.diag(D)
    w_direct = np.linalg.solve(Sigma, mu)
    w_direct = w_direct / np.abs(w_direct).sum()
    np.testing.assert_allclose(ip.tangency_ls(mu, B, cf, D), w_direct,
                               atol=1e-10, rtol=0)

    # 6. 账本次日成交：手算 gross vs book_series；同日成交变异必抓。
    # 注：book 在最后一个目标月后还有一个旧仓漂移持有月（toy日历到5月），
    # 手算只核对有目标的3个形成月。
    book = ipca_leg_book(d, targets)
    bs = book_series(book, COST)
    hand_gross = toy_hand_gross(d, targets, me)
    np.testing.assert_allclose(bs["gross"].reindex(hand_gross.index).values,
                               hand_gross.values, atol=1e-12, rtol=0)
    first = targets[me[0]]
    np.testing.assert_allclose(bs["net"].iloc[0],
                               hand_gross.iloc[0] - COST * first.abs().sum(),
                               atol=1e-12, rtol=0)
    same_close = target_book(d, lambda t, i: targets.get(t, pd.Series(dtype=float)),
                             pd.DatetimeIndex(sorted(targets)), COST)
    sc = book_series(same_close, COST)
    assert not np.allclose(sc["gross"].reindex(hand_gross.index).values,
                           hand_gross.values, atol=1e-8), \
        "same-close mutation was not detected"

    # 7. rf实现月匹配 + 末完整期过滤。
    nat = leg_natural(book)
    net3 = nat["net"].loc[sorted(targets)]
    monthly = align_realized(net3, toy_rf_m())
    assert list(monthly["realized_month"].dt.strftime("%Y-%m")) == \
        ["2015-02", "2015-03", "2015-04"]
    toy_books = {"a": pd.DataFrame({"net": [0.01, 0.02]}, index=me[:2])}
    toy_realized = pd.Series([me[1], pd.NaT], index=me[:2])
    kept = iwc.fully_realized_common(toy_books, toy_realized)
    assert kept.equals(me[:1])

    print("PASS self-test: rf-excess K objective / realized-only guards / "
          "return-free targets / Woodbury hand-check / next-close ledger / "
          "realized-month rf / terminal filter")


# ----------------------------------------------------------------------
# dry-run：合成玩具端到端（手算IPCA目标→账本→rf超额），不加载 CRSP
# ----------------------------------------------------------------------
def run_dry(outdir: Path, force: bool) -> int:
    print("[dry] 合成玩具：120股×3形成月，手算IPCA目标→账本→rf超额", flush=True)
    d, me = toy_d()
    z = toy_z(me)
    targets, names, gamma, covf, d_master, mpos, b_ols = toy_model_targets(z, me)
    assert len(targets) == 3

    # 手算目标（直接求逆）vs targets_for_model（Woodbury）。
    ip = _ipca_portfolio()
    for t, s in targets.items():
        g = z[z["t"] == t]
        Z = g[names].to_numpy(float)
        mu = Z @ b_ols
        B = Z @ gamma
        D = d_master[[mpos[p] for p in g["permno"]]]
        Sigma = B @ covf @ B.T + np.diag(D)
        w = np.linalg.solve(Sigma, mu)
        w = w / np.abs(w).sum()
        np.testing.assert_allclose(s.values, w, atol=1e-10, rtol=0)
    print("[dry] IPCA目标 Woodbury vs 直接求逆手算  PASS")

    book = ipca_leg_book(d, targets)
    bs = book_series(book, COST)
    hand = toy_hand_gross(d, targets, me)
    np.testing.assert_allclose(bs["gross"].reindex(hand.index).values, hand.values,
                               atol=1e-12, rtol=0)
    print(f"[dry] 次日成交账本 gross vs 手算 {hand.values}  PASS")

    nat = leg_natural(book)
    rf_m = toy_rf_m()
    monthly = align_realized(nat["net"].loc[sorted(targets)], rf_m)
    expect_rf = [float(rf_m.loc[pd.Period(p, "M")])
                 for p in ("2015-02", "2015-03", "2015-04")]
    np.testing.assert_allclose(monthly["rf"].values, expect_rf, atol=0, rtol=0)
    print(f"[dry] 实现月rf匹配 {list(monthly['realized_month'].dt.strftime('%Y-%m'))}  PASS")

    # P1-1 口径演示：纯多空帧只报纯P&L诊断（不减rf）；正式夏普先接P03资本账本。
    pure_sharpe = sharpe_pure_pnl(monthly["port_net"])
    cap_cfg = p03.toy_config()          # 干净手算费率（玩具演示用）
    W3 = pd.DataFrame({"ipca": 1.0}, index=pd.DatetimeIndex(sorted(targets)))
    exp3 = p03.exposure_from_books({"ipca": book}, W3, cost=COST)
    led3, recon3 = p03.build_ledger(exp3, rf_m, cap_cfg)
    comps3 = (led3["cash_interest"] + led3["proceeds_interest"]
              + led3["short_margin_interest"] + led3["futures_margin_interest"]
              - led3["financing_cost"] - led3["violation_spread_cost"]
              - led3["borrow_fee"] - led3["unborrowable_cost"]
              - led3["futures_basis_roll_cost"])
    np.testing.assert_allclose(led3["total_net"].values,
                               (led3["ls_net"] + comps3).values, atol=1e-12, rtol=0)
    np.testing.assert_allclose(led3["ls_net"].values, monthly["port_net"].values,
                               atol=1e-12, rtol=0)
    cap_sharpe = sharpe_excess(led3["total_net"], led3["rf"])
    e_cap = (led3["total_net"] - led3["rf"]).values
    hand_cap = float(np.sqrt(12) * e_cap.mean() / np.std(e_cap, ddof=1))
    assert abs(cap_sharpe - hand_cap) < 1e-12
    # 经济语义反例：dollar-neutral 资本化后 rf 恰好入账一次，机械再减 rf 必不同。
    # 错误示范 = 对纯多空 P&L 直接减实现月 rf（monthly 已对齐，勿再重对齐）。
    wrong_sharpe = sharpe_excess(monthly["port_net"], monthly["rf"])
    assert abs(cap_sharpe - wrong_sharpe) > 1e-9, \
        "capitalized vs mechanical-rf calibers must differ (P1-1 counterexample)"
    print(f"[dry] 纯P&L诊断Sharpe={pure_sharpe:.6f}(不减rf)；P03资本化标准Sharpe="
          f"{cap_sharpe:.6f}==手算；机械减rf错误口径={wrong_sharpe:.6f}(必不同)  PASS")
    stats = pd.DataFrame([
        {"metric": "sharpe_pure_pnl_DIAGNOSTIC", "value": pure_sharpe,
         "caliber": "纯多空P&L，不减rf（诊断）"},
        {"metric": "sharpe_rf_excess_STANDARD", "value": cap_sharpe,
         "caliber": "P03资本化total_net−实现月rf（正式）"},
    ])

    # 选K逻辑（合成评分表，不拟合IPCA）。
    tab = pd.DataFrame({"K": [2, 4, 6, 8, 10],
                        "val_rf_excess_sharpe": [0.4, 0.8, 1.1, 1.1, 0.2],
                        "weak_id": [False, False, False, True, False]})
    assert select_k_from_table(tab) == 6
    print("[dry] select_k（argmax+弱识别排除+平手取小K）  PASS")

    outdir.mkdir(parents=True, exist_ok=True)
    targets_df = fixed_targets_frame(targets)
    files = {
        "toy_fixed_targets.csv": targets_df,
        "toy_fixed_returns.csv": monthly,
        "toy_summary.csv": pd.DataFrame(stats),
    }
    cfg = {
        "version": VERSION, "mode": "dry-run-toy", "commit": _commit_hash(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "semantics": "正式=P03资本化total_net−实现月rf；纯多空帧仅纯P&L诊断(不减rf)",
        "note": "合成玩具，非生产数据；全量须审查通过后运行",
        "k_selection_objective": "total_capital_rf_excess_sharpe_realized_month(P03)",
    }
    _guard_outputs([outdir / f for f in files] + [outdir / "toy_config.json"], force)
    for fname, df in files.items():
        df.to_csv(outdir / fname, index=False)
    (outdir / "toy_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[dry] ALL PASS → {outdir}", flush=True)
    return 0


# ----------------------------------------------------------------------
# 落盘工具
# ----------------------------------------------------------------------
def _commit_hash() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                           capture_output=True, text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _guard_outputs(paths, force):
    if force:
        return
    exist = [str(p) for p in paths if p.exists()]
    if exist:
        raise FileExistsError(f"产物已存在；未核验不得覆盖（预注册§9）：{exist}。用 --force。")


def _published_k() -> tuple[int, str]:
    if PUBLISHED_META.exists():
        meta = pd.read_csv(PUBLISHED_META, index_col=0)
        k = int(meta.loc["Kstar_valsharpe", "choice"])
        return k, str(PUBLISHED_META)
    return PUBLISHED_K_DEFAULT, "default(no meta file)"


# ----------------------------------------------------------------------
# 全量（重；审查通过后才允许运行）
# ----------------------------------------------------------------------
def run_full(outdir: Path, force: bool, univ: int, start_year: int,
             max_iter: int, bootstrap: int) -> int:
    from characteristics import all_chars_ext, build_panel, standardize
    from factor_eval import forward_returns_delayed
    from factors import FactorData, prepare
    from exp_combo_methods import build_leg_variants
    iwc = _iwc()

    started = time.time()
    validate_univ(univ)                          # P2-4 闸门
    cap_cfg = load_capital_config()              # P1-1：P03 PB 资本配置
    rf_m = rf_monthly(load_rf_daily())
    published_k, k_source = _published_k()
    print(f"[0/6] 发布版K*={published_k}（{k_source}）；资本化rf超额选K候选{K_CANDIDATES}"
          f"（P03 PB配置 margin={cap_cfg.margin_long}/{cap_cfg.margin_short}）",
          flush=True)

    print("[1/6] 一次加载数据并构造L=18次日成交PIT面板", flush=True)
    d = prepare(top_univ=univ)
    active = d.close.columns[d.univ.any(axis=0).to_numpy()]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active], d.dollarvol[active],
                   d.ff, d.rebal, d.univ[active])
    chars = all_chars_ext(d)
    _, complete, names, coverage = build_panel(d, forward_returns_delayed(d), chars,
                                               impute_fund=True)
    z = standardize(complete, names)
    del chars, complete
    gc.collect()
    formations = pd.DatetimeIndex(sorted(z["t"].unique()))
    realized_at = return_realization_dates(d.rebal, d.close.index, lag=1).reindex(formations)
    master = np.sort(z["permno"].unique())
    mpos = {p: i for i, p in enumerate(master)}
    ffm = ff_monthly(d)
    print(f"    {len(formations)}形成月，{len(z):,}股月，L={len(names)}，"
          f"ret覆盖{coverage['ret']:.3f}", flush=True)

    print("[2/6] fixed_nested 资本化rf超额选K + 逐股目标落盘", flush=True)
    targets_b, audit_b, grid, params = fixed_nested_rf(
        z, d, names, master, mpos, formations, realized_at, start_year, max_iter,
        rf_m, cap_cfg=cap_cfg)
    chosen = params["chosen"]
    print(f"    选中K={chosen}（P03资本化rf超额夏普）；部署月{len(targets_b)}", flush=True)
    print(grid.round(4).to_string(index=False), flush=True)

    print("[3/6] 变体目标 + 腿级账本（190完整结算月窗）", flush=True)
    variant_targets, audit_k, extra = build_variant_targets(
        z, names, master, mpos, params, published_k, max_iter)
    published_targets = iwc.fixed_targets(PUBLISHED_HOLDINGS)
    leg_books = {"a_hist": ipca_leg_book(d, published_targets)}
    for name, tg in variant_targets.items():
        leg_books[name] = ipca_leg_book(d, tg)
    leg_nat = {name: leg_natural(book) for name, book in leg_books.items()}
    leg_monthly = {}
    for name, nat in leg_nat.items():
        net = settled_only(nat["net"], realized_at)
        m = align_realized(net, rf_m)
        m["turnover"] = nat["turnover"].reindex(net.index).values
        leg_monthly[name] = m
    leg_common = None
    for m in leg_monthly.values():
        s = set(m["formation_date"])
        leg_common = s if leg_common is None else leg_common & s
    leg_common = pd.DatetimeIndex(sorted(leg_common))
    if len(leg_common) < 36:
        raise ValueError(f"Leg common window too short: {len(leg_common)}")
    print(f"    腿级共同窗 {leg_common.min().date()} → {leg_common.max().date()}，"
          f"{len(leg_common)}月", flush=True)

    # 释放面板后再进五腿构建（防OOM；books已建好，不再需要 d/z）。
    del z, d
    gc.collect()

    print("[4/6] build_leg_variants（生产五腿，含发布版IPCA book）", flush=True)
    legs_all, cand, holdings = build_leg_variants(
        [("equal", 1000)], books=True)[("equal", 1000)]
    # 跨数据通道一致性硬校验（P2-1加固）：发布版book（内部d2）vs 本地d1重建。
    # 完整索引相等 + NaN位置相等 + 非空共同有限样本 + 有限最大差（参考b4加固）。
    ref_nat = leg_natural(holdings["ipca"])["net"]
    local_nat = leg_nat["a_hist"]["net"]
    diff = assert_cross_panel_consistent(ref_nat, local_nat, 1e-10,
                                         "published IPCA book")
    print(f"    发布版IPCA book 跨面板一致性 max diff={diff:.2e}  PASS", flush=True)

    print("[5/6] 五腿组合（rolling iv）→ P03资本账本 + 共同窗统计 + 配对CI + 风格归因",
          flush=True)
    comp_variants = {
        "a_hist_ipca5": (holdings, LEGS5),
        "b_fixed_rf_ipca5": ({**holdings, "ipca": leg_books["b_fixed_rf"]}, LEGS5),
        "c_strict4": (holdings, LEGS4),
        "d_ols_kpub5": ({**holdings, "ipca": leg_books["d_ols_kpub"]}, LEGS5),
        "e_shrunk_mu5": ({**holdings, "ipca": leg_books["e_shrunk_mu"]}, LEGS5),
        "f_minvar5": ({**holdings, "ipca": leg_books["f_minvar"]}, LEGS5),
        "f_invvol5": ({**holdings, "ipca": leg_books["f_invvol"]}, LEGS5),
        "aux_ipca_mu5": ({**holdings, "ipca": leg_books["aux_ipca_mu"]}, LEGS5),
        "aux_diag_cov5": ({**holdings, "ipca": leg_books["aux_diag_cov"]}, LEGS5),
    }
    comp_monthly, comp_turn, comp_recon = {}, {}, {}
    for name, (hd, ln) in comp_variants.items():
        _, det, W, legs_nat = composite_series(hd, ln, rf_m, realized_at)
        # P1-1：正式比较口径 = P03 资本化 total_net（非纯多空减rf）。
        led, recon = capital_composite_frame(hd, W, det, rf_m, realized_at, cap_cfg)
        comp_monthly[name] = led
        comp_turn[name] = det["turnover"]
        comp_recon[name] = recon
        print(f"    {name}: {len(led)}月 {led['realized_month'].min().date()} → "
              f"{led['realized_month'].max().date()}（total_capital）", flush=True)
    comp_common = None
    for m in comp_monthly.values():
        s = set(m["formation_date"])
        comp_common = s if comp_common is None else comp_common & s
    comp_common = pd.DatetimeIndex(sorted(comp_common))
    if len(comp_common) < 36:
        raise ValueError(f"Composite common window too short: {len(comp_common)}")

    # 腿级汇总（190窗）：单腿为零成本腿级诊断 → 纯P&L Sharpe（不减rf，P1-1）。
    leg_rows = []
    base_leg = leg_monthly["a_hist"].set_index("formation_date")["port_net"]
    for i, (name, m) in enumerate(leg_monthly.items()):
        mc = m[m["formation_date"].isin(leg_common)]
        row = summary_row(name, mc, (None, None), turnover=mc["turnover"],
                          caliber="pure_pnl")
        row["level"] = "ipca_leg"
        cand_ex = mc.set_index("formation_date")["port_net"]
        if name == "a_hist":
            row.update({"delta_sharpe_lo": 0.0, "delta_sharpe_hi": 0.0,
                        "delta_ann_lo": 0.0, "delta_ann_hi": 0.0})
        else:
            row.update(paired_block_ci_excess(cand_ex, base_leg, draws=bootstrap,
                                              seed=SEED + i))
        leg_rows.append(row)
    leg_summary = pd.DataFrame(leg_rows)

    # 组合级汇总（正式口径=资本化）：共同窗 + P0-1实现月窗（交完整结算过滤）。
    comp_rows = []
    base_a = comp_monthly["a_hist_ipca5"].set_index("formation_date")["excess_total"]
    base_c = comp_monthly["c_strict4"].set_index("formation_date")["excess_total"]
    for i, (name, m) in enumerate(comp_monthly.items()):
        mc = m[m["formation_date"].isin(comp_common)]
        for wname, win in (("comp_common", (None, None)),
                           ("p01_realized_win", P01_WIN)):
            sub = mc.loc[window_mask(mc, *win)]
            if len(sub) < 36:
                continue
            row = summary_row(name, sub, (None, None),
                              turnover=comp_turn[name].reindex(sub["formation_date"]).values,
                              caliber="total_capital")
            row["level"] = "fiveleg_composite"
            row["window"] = wname
            cand_ex = sub.set_index("formation_date")["excess_total"]
            row.update({f"vs_a_{k}": v for k, v in
                        paired_block_ci_excess(cand_ex, base_a, draws=bootstrap,
                                               seed=SEED + 100 + i).items()})
            row.update({f"vs_c_{k}": v for k, v in
                        paired_block_ci_excess(cand_ex, base_c, draws=bootstrap,
                                               seed=SEED + 200 + i).items()})
            comp_rows.append(row)
    comp_summary = pd.DataFrame(comp_rows)

    # 归因：风格暴露（P2-5：settled_only 腿序列）+ 敞口 + 腿级诊断。
    attr_rows = []
    for name in leg_monthly:
        tg = published_targets if name == "a_hist" else variant_targets[name]
        st = style_betas(settled_only(leg_nat[name]["net"], realized_at), ffm)
        ex = exposure_stats(tg)
        lr = leg_summary[leg_summary["variant"] == name].iloc[0]
        attr_rows.append({
            "variant": name, **st, **ex,
            "leg_pure_pnl_sharpe_DIAGNOSTIC": lr["sharpe_pure_pnl_DIAGNOSTIC"],
            "leg_cagr": lr["port_cagr"], "leg_mdd": lr["mdd"],
            "leg_turnover": lr["turnover_mean"],
        })
    attribution = pd.DataFrame(attr_rows)

    print("[6/6] 落盘", flush=True)
    outdir.mkdir(parents=True, exist_ok=True)
    targets_df = fixed_targets_frame(targets_b)
    nat_b = leg_nat["b_fixed_rf"]
    net_b = settled_only(nat_b["net"], realized_at)
    ret_b = align_realized(net_b, rf_m)
    ret_b["turnover"] = nat_b["turnover"].reindex(net_b.index).values
    ret_b["book_series_net"] = book_series(leg_books["b_fixed_rf"], COST)["net"] \
        .reindex(net_b.index).values
    ret_b["cost"] = nat_b["cost"].reindex(net_b.index).values
    returns_df = ret_b

    leg_returns = pd.DataFrame({name: m.set_index("formation_date")["port_net"]
                                for name, m in leg_monthly.items()})
    comp_returns = pd.DataFrame({name: m.set_index("formation_date")["total_net"]
                                 for name, m in comp_monthly.items()})
    k_mapping = pd.DataFrame([
        {"item": "published_K", "value": published_k,
         "objective": "val_net_sharpe_old_mean_std", "source": k_source},
        {"item": "new_fixed_K", "value": chosen,
         "objective": "total_capital_rf_excess_sharpe_realized_month(P03_PB)",
         "source": "p02_kgrid.csv"},
        {"item": "shrink_weight_e", "value": SHRINK_WEIGHT,
         "objective": "fixed_prior_no_tuning", "source": "PRE_REGISTRATION P0-2"},
    ])
    config = {
        "version": VERSION, "mode": "full", "commit": _commit_hash(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0], "pandas": pd.__version__,
        "numpy": np.__version__,
        "semantics": ("正式口径=P03资本账本total_net(纯多空P&L+现金rf+proceeds"
                      "−融资−借券−基差,各入账一次)−实现月rf；K选择/变体比较/配对CI"
                      "均用资本化rf超额夏普。单腿行=纯P&L诊断(不减rf,"
                      "sharpe_pure_pnl_DIAGNOSTIC)。禁止纯多空P&L直接减rf(AGENT.md)"),
        "caliber_policy": {
            "formal": "fiveleg_composite行/P02 K选择 = P03 total_capital(PB配置)",
            "diagnostic": "ipca_leg行 = 纯P&L Sharpe(不减rf)；leg_returns.csv=纯多空net",
            "variant_returns": "p02_variant_returns.csv = 资本化total_net",
        },
        "capital_config": asdict(cap_cfg),
        "capital_estimate_flags": p03._estimate_flags(),
        "p03_reconciliation": comp_recon,
        "data": {
            "ff": {"path": str(FF_PATH), "sha256_16": _sha16(FF_PATH)},
            "published_holdings": {"path": str(PUBLISHED_HOLDINGS),
                                   "sha256_16": _sha16(PUBLISHED_HOLDINGS)},
            "crsp": "data_loader.load_crsp（运行时加载，版本随仓库Data目录）",
            "ipca_panel": {"L": len(names), "names": names,
                           "stock_months": int(len(targets_df)),
                           "RESTATED": "Compustat RESTATED基本面，非严格as-reported PIT"},
        },
        "k_selection": {"objective": "total_capital_rf_excess_sharpe_realized_month(P03_PB)",
                        "candidates": list(K_CANDIDATES), "chosen": chosen,
                        "published_k": published_k,
                        "rule": "2010时点一次选择后冻结；realized_at≤decision；refit_end<decision；"
                                "验证净收益先接P03资本账本再减实现月rf"},
        "params": {"cost": COST, "warmup": WARMUP, "reest": REEST,
                   "vol_win": VOL_WIN, "leg_start": LEG_START,
                   "shrink_weight_e": SHRINK_WEIGHT,
                   "variant_definitions": {
                       "a_hist": "发布版逐股目标(K*=9,旧mean/std选K)",
                       "b_fixed_rf": "fixed_nested rf超额选K；mu=OLS FM b, cov=IPCA",
                       "c_strict4": "剔除IPCA腿，rolling iv在4腿重估",
                       "d_ols_kpub": "mu=OLS FM b, cov=IPCA @ K*=9 同窗refit",
                       "e_shrunk_mu": "mu=z@(0.5*b_ols+0.5*Γλ), cov=IPCA @ K_rf",
                       "f_minvar": "长-only最小方差代理(Σ⁻¹1截负归一) @ K_rf",
                       "f_invvol": "长-only逆idio波动(1/sqrt(D)) @ K_rf",
                       "aux_ipca_mu": "mu=Γλ(IPCA预期), cov=IPCA @ K_rf",
                       "aux_diag_cov": "mu=OLS FM b, cov=diag(D)（无因子结构）"}},
        "windows": {
            "leg_common": {"start": str(leg_common.min().date()),
                           "end": str(leg_common.max().date()),
                           "n_months": int(len(leg_common)),
                           "caliber": "完整结算形成月；rf实现月(label+1)"},
            "comp_common": {"start": str(comp_common.min().date()),
                            "end": str(comp_common.max().date()),
                            "n_months": int(len(comp_common)),
                            "caliber": "rolling iv warmup60→2015+；完整结算"},
            "p01_realized_win": {"start": P01_WIN[0], "end": P01_WIN[1],
                                 "note": "交完整结算过滤；末形成月2025-11延迟退出右删失→剔除"},
        },
        "bootstrap": f"paired circular blocks, {BLOCK} months, {bootstrap} draws",
        "elapsed_seconds": time.time() - started,
    }
    outputs = {
        "ipca_fixed_targets.csv": targets_df,
        "ipca_fixed_returns.csv": returns_df,
        "p02_kgrid.csv": grid,
        "p02_refit_audit.csv": pd.concat([audit_b, audit_k], ignore_index=True),
        "p02_leg_returns.csv": leg_returns,
        "p02_leg_summary.csv": leg_summary,
        "p02_variant_returns.csv": comp_returns,
        "p02_variant_summary.csv": comp_summary,
        "p02_attribution.csv": attribution,
        "p02_k_mapping.csv": k_mapping,
    }
    _guard_outputs([outdir / f for f in outputs] + [outdir / "p02_config.json"], force)
    for fname, df in outputs.items():
        df.to_csv(outdir / fname, index=False)
    (outdir / "p02_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(leg_summary.round(4).to_string(index=False), flush=True)
    print(comp_summary.round(4).to_string(index=False), flush=True)
    print(f"[out] {outdir}；总用时{time.time()-started:.0f}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="P0-2 新固定IPCA接回五腿（rf超额选K）")
    ap.add_argument("--dry-run", action="store_true", help="合成玩具，不加载CRSP")
    ap.add_argument("--self-test", action="store_true", help="P0闸门断言")
    ap.add_argument("--force", action="store_true", help="显式允许覆盖本脚本先前产物")
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--univ", type=int, default=3000,
                    help="仅允许3000（build_leg_variants固定top3000，P2-4闸门）")
    ap.add_argument("--start-year", type=int, default=2010)
    ap.add_argument("--max-iter", type=int, default=60)
    ap.add_argument("--bootstrap", type=int, default=DRAWS)
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.dry_run:
        return run_dry(args.outdir or HERE / "dryrun_p02", args.force)
    return run_full(args.outdir or HERE, args.force, args.univ, args.start_year,
                    args.max_iter, args.bootstrap)


if __name__ == "__main__":
    raise SystemExit(main())