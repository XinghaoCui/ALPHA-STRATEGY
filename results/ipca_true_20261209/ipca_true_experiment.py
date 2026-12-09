# -*- coding: utf-8 -*-
"""阶段2：真 IPCA 协方差 / 四腿信号 μ 的五腿重建 + 四腿风险分散层变体实验。

预注册：results/ipca_true_20261209/PREREG.md。阶段1工件由 ipca_true_model.py 生成。

结构
----
- 一次 CRSP 加载，复制生产 build_leg_variants(("equal",1000)) 的信号/账本路径构造四腿 EW books
  与旧 IPCA book（A0 锚）。基线同一性硬闸门：A0 逐月 total_net 与冻结 p03_pb 差 ≤1e-12，
  Sharpe=1.3662483821428273（±1e-10）。
- A 族：第五腿 = tangency(μ, Σ_new)，gross=1。μ ∈ {FM 重拟合, 四腿复合}；Σ ∈ {K5, K6,
  冻结 cov_f, 仅对角}。
- B 族：四腿选股不变，每腿每侧用 Σ_side 重配权（minvar / signalmv / rp / diag），
  侧名义=1（腿毛=2，与生产 decile 腿同）；core 的 target-vol/beta 对冲用本变体自己的腿收益。
- 外层：生产 rolling iv（warmup60/reest6/vol36）用本变体腿净收益；另报 frozen_outer 诊断。
- 统计：p01 全指标、配对 12 月区块 bootstrap 2000（vs A0 / vs F4）+ BH-FDR + 稳定性、
  FF6 NW3/4/5、FF6+AP10_B（归档因子）、IPCA K5/K6 定价 alpha（同事归档因子 + 本地因子敏感性，
  HAC4/6/12 手动与 statsmodels 交叉校验）、LOO（A2/B1）、DSR（12 试验）、换手/集中度。

用法
----
    PYTHONIOENCODING=utf-8 py -B results/ipca_true_20261209/ipca_true_experiment.py --dry-run
    PYTHONIOENCODING=utf-8 py -B results/ipca_true_20261209/ipca_true_experiment.py --full
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIVELEG = ROOT / "results" / "fiveleg_improvement_20261201"
SHARPE = ROOT / "results" / "sharpe_offensive_20261202"
COREWIN = ROOT / "results" / "core_window_20261203"
for p in (ROOT, FIVELEG, SHARPE, COREWIN, HERE):
    sys.path.insert(0, str(p))

from data_loader import load_crsp                                    # noqa: E402
from factors import FactorData, prepare, raw_momentum                # noqa: E402
from characteristics_alpha import _monthly_from_daily                # noqa: E402
from characteristics_alpha3 import all_chars_alpha3, EXPECT_SIGN as ES3  # noqa: E402
from characteristics_alpha4 import all_chars_alpha4                  # noqa: E402
from momentum_targetvol import realized_vol                          # noqa: E402
from portfolio_multifactor import zscore_frame, hedge_series         # noqa: E402
from portfolio_multifactor_strategy import build_intra_mom           # noqa: E402
from overnight_smallcap_leg import rank_band                         # noqa: E402
from fiveleg_variant_utils import decile_target, daily_returns_from_targets, concentration  # noqa: E402
from holdings_ledger import scaled_core, combined_net                # noqa: E402
from exp_combo_methods import (rolling_alloc, erc_weights, _targets,  # noqa: E402
                               _target_sleeve, _natural_book_series,
                               _delayed_market, _core_signal_weights)
from ipca_portfolio import tangency_ls                               # noqa: E402
import p01_baseline as p01                                           # noqa: E402
import p04_attribution as p04                                        # noqa: E402
from ff6_fiveleg_exposure import ff6_monthly, regress_ff6            # noqa: E402
from core_window_experiment import (block_bootstrap, bh_fdr, stability_stats,  # noqa: E402
                                    main_window, BASELINE_SHARPE,
                                    _verify_frozen_baseline, _assert_same_rf)
from dsr_recent import dsr                                           # noqa: E402
from ipca_true_model import NAMES, CHARS18, D_FLOOR                  # noqa: E402

VERSION = "ipca-true-experiment-v1"
SEED = 20261209
NBOOT, BLOCK = 2000, 12
EXPECTED_N = 131
LEG_START = "2010-01-01"
HER_FACTORS = (ROOT / "research" / "ipca_alpha" / "final_delivery" / "run_001" /
               "IPCA_FINAL_RESEARCH" / "05_Final_Results" / "portfolio" / "ipca_factor_returns.csv")
AP_FACTORS = (ROOT / "research" / "aptree_alpha" / "final_research_delivery" / "run_001" /
              "results" / "LEVEL3_REBUILT_AP_FACTORS.csv")
OLD_HOLDINGS = ROOT / "results" / "ipca_full_ols_holdings_20100101.csv"
FROZEN_PB = FIVELEG / "p03_pb" / "p03_ledger_monthly.csv"

# 变体登记（PREREG §3）。kind: five_old / five_new / four_ew / four_risk
VARIANTS = OrderedDict([
    ("A0_prod5",        dict(kind="five_old")),
    ("F4_ew",           dict(kind="four_ew")),
    ("A1_fm_newK5",     dict(kind="five_new", mu="fm", K=5, cov="rolling")),
    ("A2_4leg_newK5",   dict(kind="five_new", mu="4leg", K=5, cov="rolling")),
    ("A3_4leg_newK6",   dict(kind="five_new", mu="4leg", K=6, cov="rolling")),
    ("B1_minvar_K5",    dict(kind="four_risk", rule="minvar", K=5)),
    ("B2_signalmv_K5",  dict(kind="four_risk", rule="signalmv", K=5)),
    ("B3_rp_K5",        dict(kind="four_risk", rule="rp", K=5)),
    ("B4_diag_minvar",  dict(kind="four_risk", rule="diag", K=5)),
    ("B5_minvar_K6",    dict(kind="four_risk", rule="minvar", K=6)),
    ("C1_frozen_covf",  dict(kind="five_new", mu="4leg", K=5, cov="frozen")),
    ("C2_diag_cov",     dict(kind="five_new", mu="4leg", K=5, cov="diag")),
])
FROZEN_OUTER_VARIANTS = ("F4_ew", "A2_4leg_newK5", "B1_minvar_K5", "B2_signalmv_K5")
LEGS5 = ["core", "small", "wq40Q", "neissQ", "ipca"]
LEGS4 = ["core", "small", "wq40Q", "neissQ"]

OUTPUTS = [
    "ipca_true_summary.csv",
    "ipca_true_monthly.csv",
    "ipca_true_inference.csv",
    "ipca_true_ff6.csv",
    "ipca_true_ipca_alpha.csv",
    "ipca_true_outer_weights.csv",
    "ipca_true_leg_returns.csv",
    "ipca_true_loo.csv",
    "ipca_true_dsr.csv",
    "ipca_true_report.md",
    "ipca_true_manifest.json",
]


def regime_of(t: pd.Timestamp) -> str:
    return "warmup" if t.to_period("M") <= pd.Period("2014-12", "M") else "formal"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------
# 阶段1工件加载
# ----------------------------------------------------------------------
def load_model_artifacts() -> dict:
    need = ["z_panel.parquet", "covf_per_formation.csv", "D_median_per_formation.csv",
            "D_raw_long.parquet", "fm_b_regime.csv", "model_manifest.json",
            "fidelity_report.csv"]
    for n in need:
        if not (HERE / n).exists():
            raise FileNotFoundError(f"阶段1工件缺失 {n}；先跑 ipca_true_model.py --full")
    manifest = json.loads((HERE / "model_manifest.json").read_text(encoding="utf-8"))
    fid = manifest["fidelity"]
    if any(v["status"] == "FAIL" for v in fid.values()):
        raise RuntimeError("阶段1忠实度闸门 FAIL，禁止进入阶段2")
    z = pd.read_parquet(HERE / "z_panel.parquet")
    z_by_formation = {}
    for t, g in z.groupby("formation_date"):
        z_by_formation[pd.Timestamp(t)] = (g["permno"].to_numpy(),
                                           g[NAMES].to_numpy(dtype=float))
    gammas = {}
    for regime in ("warmup", "formal"):
        for K in (5, 6):
            f = np.load(HERE / f"gamma_{regime}_K{K}.npz")
            gammas[(regime, K)] = f["G"]
    cf = pd.read_csv(HERE / "covf_per_formation.csv", parse_dates=["formation_date"])
    covf = {}
    for row in cf.itertuples():
        K = int(row.K)
        mat = np.array([[getattr(row, f"covf_{i}{j}") for j in range(K)] for i in range(K)])
        covf[(row.regime, K, pd.Timestamp(row.formation_date))] = mat
    dm = pd.read_csv(HERE / "D_median_per_formation.csv", parse_dates=["formation_date"])
    dmed = {(r.regime, int(r.K), pd.Timestamp(r.formation_date)): float(r.D_median)
            for r in dm.itertuples()}
    dl = pd.read_parquet(HERE / "D_raw_long.parquet")
    draw = {}
    for (regime, K, t), g in dl.groupby(["regime", "K", "formation_date"]):
        draw[(regime, int(K), pd.Timestamp(t))] = pd.Series(
            g["D_raw"].to_numpy(float), index=g["permno"].to_numpy())
    fm = pd.read_csv(HERE / "fm_b_regime.csv")
    b_fm = {row["regime"]: row[CHARS18].to_numpy(float) for _, row in fm.iterrows()}
    return dict(z=z_by_formation, G=gammas, covf=covf, dmed=dmed, draw=draw,
                b_fm=b_fm, manifest=manifest)


def risk_inputs(art: dict, t: pd.Timestamp, K: int, permnos: np.ndarray,
                cov_mode: str = "rolling") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (B, covf, D) 对齐 permnos；无 Z 行的股票 B=0、D=截面中位数；D 托底。"""
    regime = regime_of(t)
    zperm, Zt = art["z"][t]
    pos = {p: i for i, p in enumerate(zperm)}
    G = art["G"][(regime, K)]
    B = np.zeros((len(permnos), G.shape[1]))
    med = art["dmed"][(regime, K, t)]
    D = np.full(len(permnos), med)
    raw = art["draw"][(regime, K, t)]
    for j, p in enumerate(permnos):
        i = pos.get(p)
        if i is not None:
            B[j] = Zt[i] @ G
            v = raw.get(p, np.nan)
            if np.isfinite(v):
                D[j] = v
    D = np.maximum(D, D_FLOOR)
    if cov_mode == "frozen":
        first = min(tt for (rr, kk, tt) in art["covf"] if rr == regime and kk == K)
        covf = art["covf"][(regime, K, first)]
    else:
        covf = art["covf"][(regime, K, t)]
    return B, covf, D


# ----------------------------------------------------------------------
# 新第五腿目标（A 族）
# ----------------------------------------------------------------------
def new_ipca_targets(art: dict, formations: pd.DatetimeIndex, mu_spec: str,
                     K: int, cov_mode: str, mu4: pd.DataFrame | None) -> dict:
    targets = {}
    for t in formations:
        if t not in art["z"]:
            continue
        permnos, Zt = art["z"][t]
        B, covf, D = risk_inputs(art, t, K, permnos, cov_mode)
        if mu_spec == "fm":
            mu = Zt[:, 1:] @ art["b_fm"][regime_of(t)]
        elif mu_spec == "4leg":
            mu = mu4.loc[t].reindex(permnos).fillna(0.0).to_numpy(float)
        else:
            raise ValueError(mu_spec)
        if cov_mode == "diag":
            raw = mu / D
            g = np.abs(raw).sum()
            w = raw / g if g > 0 else raw
        else:
            w = tangency_ls(mu, B, covf, D)
        if not np.isfinite(w).all():
            raise RuntimeError(f"non-finite weights at {t}")
        targets[t] = pd.Series(w, index=permnos)
    return targets


# ----------------------------------------------------------------------
# B 族：侧内风险配权
# ----------------------------------------------------------------------
def side_weights(art: dict, t: pd.Timestamp, K: int, names: pd.Index,
                 rule: str, mu_side: pd.Series | None) -> np.ndarray:
    n = len(names)
    if n == 0:
        return np.zeros(0)
    permnos = names.to_numpy()
    B, covf, D = risk_inputs(art, t, K, permnos)
    if rule == "diag":
        w = 1.0 / D
        return w / w.sum()
    Sigma = B @ covf @ B.T + np.diag(D)
    if rule == "minvar":
        raw = np.linalg.solve(Sigma, np.ones(n))
    elif rule == "signalmv":
        mu = mu_side.reindex(names).fillna(0.0).to_numpy(float)
        raw = np.linalg.solve(Sigma, mu)
    elif rule == "rp":
        return erc_weights(Sigma)
    else:
        raise ValueError(rule)
    w = np.clip(raw, 0.0, None)
    s = w.sum()
    if s <= 0:
        return np.ones(n) / n     # EW 回退（预注册）
    return w / s


def risk_leg_targets(art: dict, raw_targets: dict, rule: str, K: int,
                     zsig: pd.DataFrame) -> dict:
    out = {}
    for t, target in raw_targets.items():
        # P0-1 修复：部署窗（≥2010-01）前或无风险工件的月份保持生产原样（EW），
        # 仅供 core 叠加层热身与外层 warmup 历史；legs.loc[LEG_START:] 会丢弃这些月。
        if t not in art["z"] or t < pd.Timestamp(LEG_START):
            out[t] = target
            continue
        long = target[target > 0]
        short = target[target < 0]
        parts = []
        for side, book in ((1.0, long), (-1.0, short)):
            if len(book) == 0:
                continue
            # 侧内期望利润方向：多头 +z，空头 −z（做空低信号股获利）
            mu_side = (side * zsig.loc[t]) if rule == "signalmv" else None
            w = side_weights(art, t, K, book.index, rule, mu_side)
            parts.append(pd.Series(side * w, index=book.index))
        out[t] = pd.concat(parts) if parts else pd.Series(dtype=float)
    return out


def carry_quarterly(zframe: pd.DataFrame, me: pd.DatetimeIndex,
                    quarterly_set: set) -> pd.DataFrame:
    """季度信号 z 前向携带：非季度形成月用最近季度形成日的 z（PIT，与腿持有行为一致）。"""
    out = pd.DataFrame(np.nan, index=me, columns=zframe.columns)
    last_q = None
    for t in me:
        if t in quarterly_set:
            last_q = t
        if last_q is not None:
            out.loc[t] = zframe.loc[last_q]
    return out


def frozen_outer_weights(base_weights: pd.DataFrame, leg_names: list) -> pd.DataFrame:
    """P0-2 修复（PREREG §2 冻结规则）：frozen_outer 对齐到变体腿集合。

    5 腿变体直接用 A0 权重；4 腿变体删 ipca 预算、其余腿逐行重归一到和 1
    （NaN 热身行保持 NaN）。
    """
    w = base_weights[list(leg_names)].copy()
    if len(leg_names) < base_weights.shape[1]:
        w = w.div(w.sum(axis=1), axis=0)
    return w


def build_core_overlay(d, targets, me, market_full, market_carry):
    """生产 core 叠加层（target-vol + beta 对冲），用本变体自己的腿收益。"""
    raw = _target_sleeve(d, targets, me, d.close, "next_close")
    gross = _natural_book_series(raw, cost=0.0)["net"]
    _, beta = hedge_series(gross, d, 36)
    daily = daily_returns_from_targets(targets, d.ret, me, execution_lag=1)
    sigma = realized_vol(daily, gross.index, 126)
    leverage = (0.12 / sigma).clip(upper=1.5).where(sigma.notna(), 1.0)
    return scaled_core(raw, leverage, beta,
                       market_full.reindex(gross.index), market_carry.reindex(gross.index))


# ----------------------------------------------------------------------
# HAC 回归（她的 phase7_2 口径：手动 Bartlett + statsmodels 交叉校验）
# ----------------------------------------------------------------------
def hac_regression(y: pd.Series, X: pd.DataFrame, lags=(4, 6, 12),
                   label: str = "") -> list[dict]:
    df = pd.concat([y.rename("y"), X], axis=1).dropna()
    if len(df) < 24:
        raise ValueError(f"{label}: insufficient sample {len(df)}")
    per = df.index.to_period("M")
    expected = pd.period_range(per.min(), per.max(), freq="M")
    if len(expected) != len(df):
        raise ValueError(f"{label}: missing months in regression sample")
    xv = sm.add_constant(df.drop(columns="y").to_numpy(float), has_constant="add")
    yv = df["y"].to_numpy(float)
    fit = sm.OLS(yv, xv).fit()
    coef = np.linalg.lstsq(xv, yv, rcond=None)[0]
    np.testing.assert_allclose(fit.params, coef, rtol=1e-11, atol=1e-12)
    u = yv - xv @ coef
    scores = xv * u[:, None]
    base = scores.T @ scores
    inv = np.linalg.inv(xv.T @ xv)
    names = ["alpha"] + list(X.columns)
    rows = []
    for lag in lags:
        cov = base.copy()
        for h in range(1, lag + 1):
            m = scores[h:].T @ scores[:-h]
            cov += (1 - h / (lag + 1)) * (m + m.T)
        se = np.sqrt(np.diag(inv @ cov @ inv))
        ref = fit.get_robustcov_results(cov_type="HAC", maxlags=lag,
                                        use_correction=False, use_t=False)
        np.testing.assert_allclose(se, ref.bse, rtol=1e-11, atol=1e-12)
        t = coef / se
        p = 2 * norm.sf(np.abs(t))
        row = dict(benchmark=label, lag=lag, n=len(df), r2=float(fit.rsquared))
        for j, nm in enumerate(names):
            row[f"{nm}_monthly"] = float(coef[j])
            row[f"{nm}_se"] = float(se[j])
            row[f"{nm}_t"] = float(t[j])
            row[f"{nm}_p"] = float(p[j])
            if nm == "alpha":
                row["alpha_annual"] = float(12 * coef[j])
                row["alpha_annual_ci_lo"] = float(12 * (coef[j] - norm.ppf(.975) * se[j]))
                row["alpha_annual_ci_hi"] = float(12 * (coef[j] + norm.ppf(.975) * se[j]))
        rows.append(row)
    return rows


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def run_full(outdir: Path, force: bool) -> int:
    outdir = Path(outdir)
    existing = [n for n in OUTPUTS if (outdir / n).exists()]
    if existing and not force:
        raise FileExistsError(f"outputs exist; pass --force: {existing}")
    art = load_model_artifacts()
    print(f"[0] 阶段1忠实度: {art['manifest']['fidelity']}", flush=True)

    print("[1] 一次 CRSP 加载；生产信号路径 ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    active = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active], d.dollarvol[active],
                   d.ff, d.rebal, d.univ[active])
    px = load_crsp(columns=["permno", "date", "adjopen"], float32=True)
    op = px.pivot(index="date", columns="permno", values="adjopen").sort_index()
    del px
    gc.collect()
    op = op.reindex(index=d.close.index, columns=d.close.columns)

    zm = zscore_frame(raw_momentum(d), d.univ)
    zi = zscore_frame(build_intra_mom(d, op, d.close), d.univ)
    g3 = all_chars_alpha3(d)
    zh52 = zscore_frame(ES3["high52w"] * g3["high52w"].where(d.univ), d.univ)
    neiss = (ES3["net_equity_iss"] * g3["net_equity_iss"]).where(d.univ)
    del g3
    gc.collect()
    with np.errstate(divide="ignore", invalid="ignore"):
        overnight = op / d.close.shift(1) - 1.0
    overnight_monthly = _monthly_from_daily(d, overnight)
    values = overnight_monthly.values
    on_mom = pd.DataFrame(np.nan, index=d.rebal, columns=d.close.columns)
    for j in range(len(d.rebal)):
        if j < 13:
            continue
        block = values[j - 12:j]
        count = (~np.isnan(block)).sum(0)
        cumulative = np.nanprod(1.0 + block, axis=0) - 1.0
        cumulative[count < 8] = np.nan
        on_mom.iloc[j] = np.where(d.univ.iloc[j].values, cumulative, np.nan)
    del overnight, overnight_monthly, values
    g4 = all_chars_alpha4(d)
    w40 = g4["wq_alpha40"].where(d.univ)
    del g4
    gc.collect()

    me = d.rebal
    quarterly = me[me.month % 3 == 0]
    quarterly_set = set(quarterly)
    market_full, market_carry = _delayed_market(d, me)

    component_returns = {}
    for name, signal in {"m": zm, "i": zi, "h": zh52}.items():
        ct = _targets(d, signal, me, "equal")
        cb = _target_sleeve(d, ct, me, d.close, "next_close", cost=0.0)
        component_returns[name] = _natural_book_series(cb, cost=0.0)["net"]
    signal_weights = _core_signal_weights(pd.DataFrame(component_returns), me, 36, 0.60, "iv")
    composite = (zm.mul(signal_weights["m"], axis=0)
                 + zi.fillna(0.0).mul(signal_weights["i"], axis=0)
                 + zh52.fillna(0.0).mul(signal_weights["h"], axis=0))
    core_targets = _targets(d, composite, me, "equal")
    core_book = build_core_overlay(d, core_targets, me, market_full, market_carry)

    band = rank_band(d, me, 1000, 3000, top=3000)
    small_signal = (-on_mom).where(band)
    small_targets = _targets(d, small_signal, me, "equal")
    small_book = _target_sleeve(d, small_targets, me, op, "next_open")

    wq_targets_m = _targets(d, w40, me, "equal")
    wq_targets_q = {t: wq_targets_m[t] for t in quarterly if t in wq_targets_m}
    neiss_targets_q = _targets(d, neiss, quarterly, "equal")
    wq_book = _target_sleeve(d, wq_targets_q, quarterly, d.close, "next_close")
    neiss_book = _target_sleeve(d, neiss_targets_q, quarterly, d.close, "next_close")

    positions = pd.read_csv(OLD_HOLDINGS, parse_dates=["date"])
    ipca_old_targets = {}
    for t, group in positions.groupby("date"):
        ipca_old_targets[pd.Timestamp(t)] = group.set_index(
            "permno", verify_integrity=True)["target_weight"].astype(float)
    ipca_old_dates = pd.DatetimeIndex(sorted(ipca_old_targets))
    ipca_old_book = _target_sleeve(d, ipca_old_targets, ipca_old_dates, d.close, "next_close")

    books4_ew = {"core": core_book, "small": small_book,
                 "wq40Q": wq_book, "neissQ": neiss_book}
    print("    四腿 EW books + 旧 IPCA book 完成", flush=True)

    print("[2] μ_4leg 复合（季度信号前向携带）...", flush=True)
    zsmall = zscore_frame(small_signal, band)
    zwq = zscore_frame(w40, d.univ)
    zneiss = zscore_frame(neiss, d.univ)
    zcore = zscore_frame(composite, d.univ)
    zwq_carry = carry_quarterly(zwq, me, quarterly_set)
    zneiss_carry = carry_quarterly(zneiss, me, quarterly_set)
    mu4 = 0.25 * (composite.fillna(0.0) + zsmall.fillna(0.0)
                  + zwq_carry.fillna(0.0) + zneiss_carry.fillna(0.0))
    zsig_leg = {"core": zcore, "small": zsmall, "wq40Q": zwq, "neissQ": zneiss}

    deploy_formations = pd.DatetimeIndex([t for t in sorted(art["z"])
                                          if t >= pd.Timestamp(LEG_START)])
    missing_cal = deploy_formations.difference(me)
    if len(missing_cal):
        raise RuntimeError(f"模型形成日不在生产交易日历: {list(missing_cal[:5])}")
    # P2-3 修复：跨源宇宙包含断言（DAta.updated 面板 permno ⊆ Data/ 生产列）
    model_permnos = set()
    for t in deploy_formations:
        model_permnos.update(art["z"][t][0].tolist())
    unknown = model_permnos - set(d.close.columns)
    if unknown:
        raise RuntimeError(f"模型面板含生产宇宙外 permno {len(unknown)} 个，例 {list(unknown)[:5]}")
    print(f"[3] A 族新第五腿目标（{len(deploy_formations)} 形成月）...", flush=True)
    ipca_books = {}
    for name, spec in VARIANTS.items():
        if spec["kind"] != "five_new":
            continue
        tg = new_ipca_targets(art, deploy_formations, spec["mu"], spec["K"],
                              spec["cov"], mu4)
        dates = pd.DatetimeIndex(sorted(tg))
        ipca_books[name] = _target_sleeve(d, tg, dates, d.close, "next_close")
        print(f"    {name}: {len(tg)} 月目标", flush=True)

    print("[4] B 族四腿风险分散层 ...", flush=True)
    risk_books = {}
    raw_leg_targets = {"core": core_targets, "small": small_targets,
                       "wq40Q": wq_targets_q, "neissQ": neiss_targets_q}
    for name, spec in VARIANTS.items():
        if spec["kind"] != "four_risk":
            continue
        rule, K = spec["rule"], spec["K"]
        new_targets = {}
        for leg, raw in raw_leg_targets.items():
            new_targets[leg] = risk_leg_targets(art, raw, rule, K, zsig_leg[leg])
        b_core = build_core_overlay(d, new_targets["core"], me, market_full, market_carry)
        b_small = _target_sleeve(d, new_targets["small"], me, op, "next_open")
        b_wq = _target_sleeve(d, new_targets["wq40Q"], quarterly, d.close, "next_close")
        b_neiss = _target_sleeve(d, new_targets["neissQ"], quarterly, d.close, "next_close")
        risk_books[name] = {"core": b_core, "small": b_small,
                            "wq40Q": b_wq, "neissQ": b_neiss}
        print(f"    {name} 完成", flush=True)

    print("[5] 组装变体 + 外层配置 + PB 资本账本 ...", flush=True)
    rf_m = p01.rf_monthly(p01.load_rf_daily())
    cap_cfg = p04.load_capital_config()
    variant_books = {}
    for name, spec in VARIANTS.items():
        if spec["kind"] == "five_old":
            variant_books[name] = {**books4_ew, "ipca": ipca_old_book}
        elif spec["kind"] == "four_ew":
            variant_books[name] = dict(books4_ew)
        elif spec["kind"] == "five_new":
            variant_books[name] = {**books4_ew, "ipca": ipca_books[name]}
        else:
            variant_books[name] = risk_books[name]

    summary_rows, monthly_frames, outer_frames, leg_frames = [], [], [], []
    base_weights = None
    baseline_index = None
    ledgers = {}
    for name, spec in VARIANTS.items():
        books = variant_books[name]
        leg_names = LEGS5 if spec["kind"] in ("five_old", "five_new") else LEGS4
        legs = pd.DataFrame({lg: _natural_book_series(books[lg])["net"] for lg in leg_names})
        legs = legs.loc[LEG_START:].dropna()
        W = rolling_alloc(legs, "iv", warmup=p04.WARMUP, reest=p04.REEST, vol_win=p04.VOL_WIN)
        if name == "A0_prod5":
            base_weights = W.copy()
            baseline_index = legs.index.copy()
        elif not legs.index.equals(baseline_index):
            raise RuntimeError(f"leg index differs from baseline for {name}")
        leg_out = legs.reset_index().rename(columns={"index": "formation_date"})
        leg_out.insert(0, "variant", name)
        leg_frames.append(leg_out)
        modes = [("adaptive_outer", W)]
        if name in FROZEN_OUTER_VARIANTS:
            modes.append(("frozen_outer",
                          frozen_outer_weights(base_weights, leg_names).reindex(legs.index)))
        for mode, weights in modes:
            if not set(weights.columns) <= set(books):
                raise RuntimeError(f"weights columns not subset of books for {name}/{mode}")
            metrics, _, ledger = p04.evaluate_portfolio(books, weights, rf_m, cap_cfg=cap_cfg)
            ledgers[(name, mode)] = ledger
            # P1-1 修复：取 p01 全指标块（含算术超额/偏度/最长水下），不只 p04 窄键
            sub = main_window(ledger)
            full_stats = {r["metric"]: r["value"]
                          for r in p01.stats_block(sub["total_net"], sub["rf"], "formal")}
            det = combined_net(books, weights, cost=p04.COST, details=True)
            formal_dates = pd.DatetimeIndex(sub["formation_date"])
            diagnostics = {
                "portfolio_turnover_mean": float(det["turnover"].reindex(formal_dates).mean()),
                "portfolio_cost_mean": float(det["cost"].reindex(formal_dates).mean()),
                "margin_violations": int(ledger["margin_violation"].sum()),
            }
            summary_rows.append({"variant": name, "outer_mode": mode,
                                 **metrics, **full_stats, **diagnostics})
            monthly = ledger.copy()
            monthly.insert(0, "outer_mode", mode)
            monthly.insert(0, "variant", name)
            monthly_frames.append(monthly)
            wout = weights.reset_index().rename(columns={"index": "formation_date"})
            wout.insert(0, "outer_mode", mode)
            wout.insert(0, "variant", name)
            outer_frames.append(wout)
        print(f"    {name}: Sharpe={metrics['sharpe_rf_excess_STANDARD']:.6f}", flush=True)

    print("[6] 基线同一性硬闸门 ...", flush=True)
    a0 = ledgers[("A0_prod5", "adaptive_outer")]
    a0_row = next(r for r in summary_rows
                  if r["variant"] == "A0_prod5" and r["outer_mode"] == "adaptive_outer")
    got = float(a0_row["sharpe_rf_excess_STANDARD"])
    if abs(got - BASELINE_SHARPE) > 1e-10:
        raise RuntimeError(f"baseline identity failed: {got} vs {BASELINE_SHARPE}")
    _verify_frozen_baseline(a0)
    if any(r["margin_violations"] for r in summary_rows):
        raise RuntimeError("capital ledger has margin violations")
    print(f"    A0 Sharpe={got:.12f} 与冻结 PB 逐月差≤1e-12  PASS", flush=True)

    print("[7] 配对推断 + 稳定性 ...", flush=True)
    monthly = pd.concat(monthly_frames, ignore_index=True)
    inference_rows = []
    for base_name in ("A0_prod5", "F4_ew"):
        base = main_window(monthly[(monthly["variant"] == base_name)
                                   & (monthly["outer_mode"] == "adaptive_outer")])
        b_ex = (base["total_net"] - base["rf"]).to_numpy()
        b_net = base["total_net"].to_numpy()
        months = pd.DatetimeIndex(base["realized_month"])
        for name in VARIANTS:
            if name == base_name:
                continue
            cand = main_window(monthly[(monthly["variant"] == name)
                                       & (monthly["outer_mode"] == "adaptive_outer")])
            if not np.array_equal(cand["realized_month"].to_numpy(), base["realized_month"].to_numpy()):
                raise RuntimeError(f"month mismatch {name} vs {base_name}")
            _assert_same_rf(cand, base, f"{name}/{base_name}")
            v_ex = (cand["total_net"] - cand["rf"]).to_numpy()
            v_net = cand["total_net"].to_numpy()
            inference_rows.append({"variant": name, "baseline": base_name,
                                   **block_bootstrap(v_ex, b_ex, v_net, b_net,
                                                     nboot=NBOOT, block=BLOCK, seed=SEED),
                                   **stability_stats(v_ex, b_ex, months)})
    inference = pd.DataFrame(inference_rows)
    for base_name in ("A0_prod5", "F4_ew"):
        loc = inference["baseline"] == base_name
        inference.loc[loc, "p_bh"] = bh_fdr(inference.loc[loc, "d_sharpe_p_boot"])
    inference["strong_positive_evidence"] = (inference["d_sharpe"].gt(0)
                                             & inference["d_sharpe_ci_lo"].gt(0)
                                             & inference["early_late_both_positive"])
    inference["research_status"] = np.select(
        [inference["strong_positive_evidence"],
         inference["d_sharpe"].gt(0) & inference["early_late_both_positive"],
         inference["d_sharpe"].gt(0)],
        ["strong_positive", "promising_consistent", "promising_point_only"],
        default="not_improved_in_this_run")

    print("[8] FF6 / FF6+AP10_B / IPCA 定价 alpha ...", flush=True)
    ff6m = ff6_monthly()
    ap10 = None
    if AP_FACTORS.exists():
        ap = pd.read_csv(AP_FACTORS)
        ap["realized_month"] = pd.to_datetime(ap["realized_month"])
        ap10 = ap.set_index("realized_month")[["AP10_B"]]
        ap10.index = ap10.index.to_period("M").to_timestamp(how="end")
    else:
        print("    AP10_B 归档缺失 → 跳过联合基准（披露）", flush=True)
    her = pd.read_csv(HER_FACTORS)
    her_w = {}
    for K in (5, 6):
        h = her[her["K"] == K].pivot(index="month", columns="factor", values="return_decimal")
        h.index = pd.PeriodIndex(h.index, freq="M").to_timestamp(how="end")
        h.columns = [f"IPCA_F{int(c)}" for c in h.columns]
        her_w[K] = h
    ours_fac = {}
    for K in (5, 6):
        f = pd.read_csv(HERE / f"realized_factors_formal_K{K}.csv")
        f["label_month"] = pd.PeriodIndex(f["label_month"], freq="M")
        f = f.set_index("label_month")[[f"F{j+1}" for j in range(K)]]
        f.index = f.index.to_timestamp(how="end")
        f.columns = [f"OUR_F{j+1}" for j in range(K)]
        ours_fac[K] = f
    ff6_rows, alpha_rows = [], []
    for name in VARIANTS:
        ledger = ledgers[(name, "adaptive_outer")]
        sub = main_window(ledger)
        y = (sub["total_net"] - sub["rf"]).copy()
        y.index = pd.DatetimeIndex(sub["realized_month"])
        for row in regress_ff6(y, ff6m, lags=(3, 4, 5), expected_n=EXPECTED_N):
            ff6_rows.append({"variant": name, "benchmark": "FF6", **row})
        if ap10 is not None:
            joint = ff6m.join(ap10, how="inner")
            for row in hac_regression(y, joint.loc[y.index], lags=(4,), label="FF6+AP10_B"):
                alpha_rows.append({"variant": name, **row})
        for K in (5, 6):
            for src, fac in (("her_archive", her_w[K]), ("local_refit", ours_fac[K])):
                common = y.index.intersection(fac.index)
                yy = y.loc[common]
                for row in hac_regression(yy, fac.loc[common], lags=(4, 6, 12),
                                          label=f"IPCA_K{K}_{src}"):
                    alpha_rows.append({"variant": name, **row})
    ff6_df = pd.DataFrame(ff6_rows)
    alpha_df = pd.DataFrame(alpha_rows)

    print("[9] LOO / DSR / 集中度 ...", flush=True)
    loo_frames = []
    for name in ("A2_4leg_newK5", "B1_minvar_K5"):
        books = variant_books[name]
        leg_names = LEGS5 if name.startswith("A") else LEGS4
        legs = pd.DataFrame({lg: _natural_book_series(books[lg])["net"] for lg in leg_names})
        legs = legs.loc[LEG_START:].dropna()
        W = rolling_alloc(legs, "iv", warmup=p04.WARMUP, reest=p04.REEST, vol_win=p04.VOL_WIN)
        loo = p04.leave_one_out(books, W, leg_names, rf_m, cap_cfg=cap_cfg)
        loo.insert(0, "variant", name)
        loo_frames.append(loo)
    loo_df = pd.concat(loo_frames, ignore_index=True)

    dsr_rows = []
    trial_sharpes = []
    for name in VARIANTS:
        sub = main_window(ledgers[(name, "adaptive_outer")])
        e = (sub["total_net"] - sub["rf"]).to_numpy()
        trial_sharpes.append(float(np.mean(e) / np.std(e, ddof=1)))
    trial_sharpes = np.array(trial_sharpes)
    for j, name in enumerate(VARIANTS):
        sub = main_window(ledgers[(name, "adaptive_outer")])
        e = pd.Series((sub["total_net"] - sub["rf"]).to_numpy())
        dsr_rows.append({"variant": name, **dsr(trial_sharpes[j], trial_sharpes, e)})
    dsr_df = pd.DataFrame(dsr_rows)

    # 集中度：第五腿 / B 族各腿在正式窗形成日的 effN/max|w|
    conc_rows = []
    for name, spec in VARIANTS.items():
        books = variant_books[name]
        ledger = ledgers[(name, "adaptive_outer")]
        formal_dates = pd.DatetimeIndex(main_window(ledger)["formation_date"])
        for lg in books:
            vals = []
            for t in formal_dates:
                m = books[lg].get(t)
                if m is None or len(m.target) == 0:
                    continue
                tgt = m.target.drop(index="index_future", errors="ignore")
                if len(tgt) == 0:
                    continue
                c = concentration(tgt)
                vals.append([c["多头有效名数"], c["空头有效名数"],
                             c["多头最大权重"], c["空头最大权重"]])
            if vals:
                arr = np.nanmean(np.array(vals, dtype=float), axis=0)
                conc_rows.append(dict(variant=name, leg=lg, long_effN=arr[0],
                                      short_effN=arr[1], long_maxw=arr[2], short_maxw=arr[3]))
    conc_df = pd.DataFrame(conc_rows)

    print("[10] 落盘（staging + 原子发布）...", flush=True)
    summary = pd.DataFrame(summary_rows)
    outer = pd.concat(outer_frames, ignore_index=True)
    legret = pd.concat(leg_frames, ignore_index=True)
    outdir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".ipca_true_stage_", dir=outdir.parent))
    try:
        summary.to_csv(staging / OUTPUTS[0], index=False)
        monthly.to_csv(staging / OUTPUTS[1], index=False)
        inference.to_csv(staging / OUTPUTS[2], index=False)
        ff6_df.to_csv(staging / OUTPUTS[3], index=False)
        alpha_df.to_csv(staging / OUTPUTS[4], index=False)
        outer.to_csv(staging / OUTPUTS[5], index=False)
        legret.to_csv(staging / OUTPUTS[6], index=False)
        loo_df.to_csv(staging / OUTPUTS[7], index=False)
        dsr_df.to_csv(staging / OUTPUTS[8], index=False)
        conc_df.to_csv(staging / "ipca_true_concentration.csv", index=False)
        write_report(summary, inference, ff6_df, alpha_df, dsr_df, art, staging / OUTPUTS[9])
        inputs = {}
        for p in [OLD_HOLDINGS, FROZEN_PB, HER_FACTORS, AP_FACTORS,
                  ROOT / "exp_combo_methods.py", ROOT / "holdings_ledger.py",
                  ROOT / "ipca_portfolio.py", ROOT / "characteristics.py",
                  FIVELEG / "p01_baseline.py", FIVELEG / "p03_capital_ledger.py",
                  FIVELEG / "p04_attribution.py", FIVELEG / "p03_config_pb.json",
                  HERE / "ipca_true_model.py", HERE / "z_panel.parquet",
                  HERE / "model_manifest.json",
                  ROOT / "Data" / "ff_factors_daily.parquet"]:
            inputs[str(p)] = {"sha256": sha256(p), "bytes": p.stat().st_size}
        manifest = {
            "version": VERSION,
            "git_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                                  text=True).strip(),
            "formal_window": [p04.WIN_START, p04.WIN_END, EXPECTED_N],
            "baseline_expected": BASELINE_SHARPE, "baseline_observed": got,
            "variants": {k: v for k, v in VARIANTS.items()},
            "frozen_outer_variants": list(FROZEN_OUTER_VARIANTS),
            "bootstrap": {"n": NBOOT, "block": BLOCK, "seed": SEED},
            "model_fidelity": art["manifest"]["fidelity"],
            "inputs": inputs,
            "caveats": [
                "2015-2025 为开发历史（伪 OOS）；同窗同口径相对结论有效",
                "RESTATED 财报；估计借券 mix/费率；合成期货对冲",
                "本地数据 vintage 与同事不同；忠实度闸门见 model_manifest",
                "B 族 minvar/signalmv 为截负长仓代理（预注册）；rp 为 Spinu 精确解",
                "IPCA 定价 alpha 用事后实现因子（风险基准口径，非可交易信号）",
            ],
        }
        (staging / OUTPUTS[10]).write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
        publish(staging, outdir, force)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    print("[done] 独立复算仍需执行（verify_ipca_true.py）", flush=True)
    primary = summary[summary["outer_mode"] == "adaptive_outer"].sort_values(
        "sharpe_rf_excess_STANDARD", ascending=False)
    print(primary[["variant", "sharpe_rf_excess_STANDARD", "port_cagr", "mdd"]]
          .to_string(index=False), flush=True)
    return 0


def publish(staging: Path, outdir: Path, force: bool) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    names = OUTPUTS + ["ipca_true_concentration.csv"]
    existing = [n for n in names if (outdir / n).exists()]
    if existing and not force:
        raise FileExistsError(f"outputs exist; pass --force: {existing}")
    backup = Path(tempfile.mkdtemp(prefix=".ipca_true_backup_", dir=outdir.parent))
    try:
        for n in existing:
            os.replace(outdir / n, backup / n)
        for n in names:
            os.replace(staging / n, outdir / n)
    except BaseException:
        for n in names:
            if (outdir / n).exists() and not (staging / n).exists():
                os.replace(outdir / n, staging / n)
        for saved in list(backup.iterdir()):
            if saved.is_file():
                os.replace(saved, outdir / saved.name)
        raise
    else:
        shutil.rmtree(backup, ignore_errors=True)


def write_report(summary, inference, ff6, alpha, dsr_df, art, path) -> None:
    primary = summary[summary["outer_mode"] == "adaptive_outer"].sort_values(
        "sharpe_rf_excess_STANDARD", ascending=False)
    lines = [
        "# 真 IPCA 第五腿重建 / 四腿风险分散层实验",
        "",
        "正式口径：PB 资本账本 total_net − 实现月 Ken French RF；2015-02..2025-12，131 月。",
        f"基线同一性：A0 Sharpe {BASELINE_SHARPE:.10f}，与冻结 p03_pb 逐月差 ≤1e-12。",
        f"阶段1忠实度闸门：{art['manifest']['fidelity']}。",
        "",
        "## 正式结果（adaptive_outer，按夏普排行）",
        "",
        "| 变体 | Sharpe | CAGR | 年化波动 | MDD | CVaR95 | 最差月 | 组合换手 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in primary.itertuples():
        lines.append(f"| {r.variant} | {r.sharpe_rf_excess_STANDARD:.4f} | {r.port_cagr:.2%} | "
                     f"{r.vol_annual:.2%} | {r.mdd:.2%} | {r.cvar95:.2%} | "
                     f"{r.worst_month:.2%} | {r.portfolio_turnover_mean:.3f} |")
    lines += ["", "## 配对推断（vs A0 与 vs F4，12月区块 bootstrap 2000，BH 家族内校正）", ""]
    for r in inference.itertuples():
        lines.append(f"- {r.variant} vs {r.baseline}: ΔSharpe {r.d_sharpe:+.4f} "
                     f"[{r.d_sharpe_ci_lo:+.4f}, {r.d_sharpe_ci_hi:+.4f}] p={r.d_sharpe_p_boot:.4f} "
                     f"BH={r.p_bh:.4f} 早/晚 {r.early_d_sharpe:+.3f}/{r.late_d_sharpe:+.3f} "
                     f"→ {r.research_status}")
    lines += ["", "## FF6 / FF6+AP10_B / IPCA 定价 alpha", "",
              "见 ipca_true_ff6.csv 与 ipca_true_ipca_alpha.csv（HAC 手动与 statsmodels 交叉校验通过）。",
              "", "## 边界", "",
              "- 2015–2025 为反复使用的开发历史（伪 OOS）；绝对可投资性受限。",
              "- RESTATED 财报、估计借券 mix、合成期货对冲；本地数据 vintage 与同事不同（忠实度闸门量化）。",
              "- 同事实现因子为事后风险基准；本实验可交易 Σ 用滞后实现因子协方差，二者不得混名。",
              "- B 族 minvar/signalmv 为截负长仓代理；区间跨零的候选不采纳，保留研究记录。"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_dry() -> int:
    if len(set(map(tuple, (tuple(sorted(v.items())) for v in VARIANTS.values())))) != len(VARIANTS):
        raise RuntimeError("variant registry has duplicates")
    idx = pd.date_range("2015-02-28", periods=EXPECTED_N, freq="ME")
    rng = np.random.default_rng(SEED)
    base = rng.normal(0.004, 0.01, EXPECTED_N)
    same = block_bootstrap(base, base, base, base, nboot=100)
    if same["d_sharpe"] != 0 or same["d_sharpe_p_boot"] != 1:
        raise RuntimeError("paired bootstrap identity failed")
    # side_weights 玩具：diag 规则 = 逆方差归一
    t = pd.Timestamp("2015-01-30")
    art = {
        "z": {t: (np.array([1, 2, 3]), np.column_stack([np.ones(3), np.eye(3)[:, :2]]))},
        "G": {("formal", 5): np.zeros((3, 5))},
        "dmed": {("formal", 5, t): 0.01},
        "draw": {("formal", 5, t): pd.Series([0.01, 0.04, 0.09], index=[1, 2, 3])},
        "covf": {("formal", 5, t): np.eye(5) * 0.001},
    }
    w = side_weights(art, t, 5, pd.Index([1, 2, 3]), "diag", None)
    expect = (1 / np.array([0.01, 0.04, 0.09]))
    expect = expect / expect.sum()
    np.testing.assert_allclose(w, expect, atol=1e-12)
    # minvar 玩具：Σ=diag → 逆方差；Σ 非对角 → 与直接 solve 一致
    w2 = side_weights(art, t, 5, pd.Index([1, 2, 3]), "minvar", None)
    np.testing.assert_allclose(w2, expect, atol=1e-12)
    print("[dry] registry / bootstrap identity / side_weights toy PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--outdir", type=Path, default=HERE)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        return run_dry()
    return run_full(args.outdir, args.force)


if __name__ == "__main__":
    raise SystemExit(main())