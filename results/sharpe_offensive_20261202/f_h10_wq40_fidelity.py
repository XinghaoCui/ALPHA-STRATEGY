# -*- coding: utf-8 -*-
"""F-H10：WQ40 来源忠实度对照（预注册 sharpe_offensive §10）。

原式 Kakushadze(2016) Alpha#40 = (-1*rank(stddev(high,10))) * correlation(high,volume,10)
生产 characteristics_alpha4.py:284 = -ts_corr(cs_rank(raw_high), cs_rank(raw_vol), 10, min_obs=8)
偏差进入点＝候选调研笔记 factor_candidates_batch4.html:78 的转写，非实现层决策。

2x2 因子设计（波动乘子 × 相关类型）＋ PIT 数据对照 ＋ 乘子置换安慰剂：
  V0_prod       无乘子 / 秩相关  / raw   （＝生产，恒等闸门）
  V2_mult_rank  有乘子 / 秩相关  / raw
  V4_data_ctrl  无乘子 / 秩相关  / PIT
  V3_pearson    无乘子 / Pearson / PIT
  V1_faithful   有乘子 / Pearson / PIT   （＝原式）
  V5_placebo    乘子逐日截面随机置换 / Pearson / PIT

PIT 复权（实测 adjhigh = high/cfacpr，max|ratio*cfacpr-1|=2.22e-16）：
  pit_high_t = high_t * cfacpr_i / cfacpr_t      （i=窗口末，只用<=i已知调整）
  pit_vol_t  = vol_t  * cfacshr_t / cfacshr_i
cfacshr 为股数因子（拆股变、分红不变）；cfacpr 含分红。

全部季末月调仓、next-close、$1/side 等权十分位 LS、top3000、10bp。
组合层一对一替换 wq40Q，其余四腿 book 逐位不变；rolling iv(60/6/36)；
P03 uniform/measured mix × PB/regT。主指标＝PB uniform 资本化标准夏普。
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results" / "fiveleg_improvement_20261201"))

import alpha_ops as ops
import b4_quality_core as b4
import c1_capital_efficient as c1
import p03_capital_ledger as p03
import p04_attribution as p04
from data_loader import load_crsp
from holdings_ledger import combined_net
from p01_baseline import load_rf_daily, rf_monthly

LEGS = b4.LEGS
COST = b4.COST
LEG_START = b4.LEG_START
WINDOW = 10
MIN_OBS = 8
DDOF = 1
SEED = 20261203
PRICE_COLS = ["high", "vol", "cfacpr", "cfacshr"]
VARIANTS = ["V0_prod", "V1_faithful", "V2_mult_rank", "V3_pearson", "V4_data_ctrl", "V5_placebo"]
PORT_VARIANTS = ["base", "V1_faithful", "V2_mult_rank", "V3_pearson", "V4_data_ctrl",
                 "V5_placebo", "no_wq40"]
BASE_SHARPE = 1.3662483821428273
EXPECTED_N = 131
IDENTITY_TOL = 1e-12


# ----------------------------------------------------------------------
# 面板与 PIT 复权
# ----------------------------------------------------------------------
def load_price_panels(d) -> dict:
    """一次载 high/vol/cfacpr/cfacshr，float32 与生产 characteristics_alpha4 同口径。

    high/vol 必须 float32：生产以 float32=True 载入，cs_rank 的 tie 判定依赖该 rounding，
    否则 V0 恒等闸门可能因近似并列而失败。窗口内算术一律升 float64。
    """
    px = load_crsp(columns=["permno", "date"] + PRICE_COLS,
                   start=d.close.index.min(), end=d.close.index.max(), float32=True)
    panels = {}
    for c in PRICE_COLS:
        p = px.pivot(index="date", columns="permno", values=c).sort_index()
        panels[c] = p.reindex(index=d.close.index, columns=d.close.columns).values
    del px
    gc.collect()
    for c in PRICE_COLS:
        a = panels[c]
        if a.shape != (len(d.close.index), len(d.close.columns)):
            raise RuntimeError(f"panel {c} shape {a.shape} != d.close {d.close.shape}")
    return panels


def pit_window(panels: dict, i: int) -> tuple[np.ndarray, np.ndarray]:
    """窗口末 i 的 PIT 复权 high/vol（10×N，float64）。

    pit_high_t = high_t * cfacpr_i / cfacpr_t ；pit_vol_t = vol_t * cfacshr_t / cfacshr_i。
    只保留 t→i 之间已知的调整，剔除 i 之后的拆股/分红 → 无前视。
    cfacpr/cfacshr 非有限或 <=0 → 该观测 NaN（绝不 fillna）。
    """
    if i < WINDOW - 1:
        raise ValueError(f"window end i={i} < {WINDOW - 1}")
    s = slice(i - WINDOW + 1, i + 1)
    hi = np.asarray(panels["high"][s], dtype=float)
    vo = np.asarray(panels["vol"][s], dtype=float)
    cp = np.asarray(panels["cfacpr"][s], dtype=float)
    cs = np.asarray(panels["cfacshr"][s], dtype=float)
    cp_i = np.asarray(panels["cfacpr"][i], dtype=float)
    cs_i = np.asarray(panels["cfacshr"][i], dtype=float)
    okp = np.isfinite(cp) & (cp > 0) & np.isfinite(cp_i)[None, :] & (cp_i[None, :] > 0)
    oks = np.isfinite(cs) & (cs > 0) & np.isfinite(cs_i)[None, :] & (cs_i[None, :] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ph = np.where(okp, hi * (cp_i[None, :] / cp), np.nan)
        pv = np.where(oks, vo * (cs / cs_i[None, :]), np.nan)
    ph[~np.isfinite(ph)] = np.nan
    pv[~np.isfinite(pv)] = np.nan
    return ph, pv


def rank_rows(win: np.ndarray) -> np.ndarray:
    """逐日全截面百分位秩（WQ rank 语义：全 active 截面，非仅当前 universe）。"""
    out = np.empty(win.shape, dtype=float)
    for dd in range(win.shape[0]):
        out[dd] = ops.cs_rank(win[dd])
    return out


def split_contamination(panels: dict, i: int, cidx: np.ndarray) -> tuple[int, int]:
    """raw 口径下 10 日窗内 cfacpr/cfacshr 变动的股票数（拆股/分红污染诊断）。"""
    s = slice(i - WINDOW + 1, i + 1)
    cp = np.asarray(panels["cfacpr"][s], dtype=float)[:, cidx]
    cs = np.asarray(panels["cfacshr"][s], dtype=float)[:, cidx]
    with np.errstate(invalid="ignore"):
        n_p = int(np.nansum(np.any(np.abs(np.diff(cp, axis=0)) > 1e-12, axis=0)))
        n_s = int(np.nansum(np.any(np.abs(np.diff(cs, axis=0)) > 1e-12, axis=0)))
    return n_p, n_s


# ----------------------------------------------------------------------
# 信号
# ----------------------------------------------------------------------
def wq40_signals(d, panels: dict, seed: int = SEED) -> tuple[dict, dict]:
    """6 变体信号（rebal×cols，universe 外 NaN）＋逐变体覆盖/污染诊断。"""
    cols = d.close.columns
    N = len(cols)
    out = {v: pd.DataFrame(np.nan, index=d.rebal, columns=cols) for v in VARIANTS}
    rng = np.random.default_rng(seed)
    diag = {v: {"n_finite": 0, "n_universe_obs": 0} for v in VARIANTS}
    diag["windows"] = 0
    diag["split_cfacpr_stockwindows"] = 0
    diag["split_cfacshr_stockwindows"] = 0
    diag["universe_stockwindows"] = 0
    diag["multiplier_mean"] = {v: [] for v in ("V1_faithful", "V2_mult_rank", "V5_placebo")}

    for j, t in enumerate(d.rebal):
        i = d.close.index.get_loc(t)
        cidx = np.where(d.univ.iloc[j].values)[0]
        if len(cidx) < 10 or i < WINDOW - 1:
            continue
        s = slice(i - WINDOW + 1, i + 1)
        hi_raw = np.asarray(panels["high"][s], dtype=float)
        vo_raw = np.asarray(panels["vol"][s], dtype=float)

        # --- 生产口径：raw high / raw vol 逐日全截面秩 → 时序 Pearson（＝秩相关）---
        corr_rank_raw = -ops.ts_corr(rank_rows(hi_raw), rank_rows(vo_raw), min_obs=MIN_OBS)
        # --- PIT 口径 ---
        ph, pv = pit_window(panels, i)
        corr_rank_pit = -ops.ts_corr(rank_rows(ph), rank_rows(pv), min_obs=MIN_OBS)
        corr_pearson = -ops.ts_corr(ph, pv, min_obs=MIN_OBS)
        # --- 波动乘子：cs_rank(ts_std(price,10,ddof=1,min_obs=8)) ---
        mult_raw = ops.cs_rank(ops.ts_std(hi_raw, ddof=DDOF, min_obs=MIN_OBS))
        mult_pit = ops.cs_rank(ops.ts_std(ph, ddof=DDOF, min_obs=MIN_OBS))
        # --- 安慰剂：乘子秩在有效全截面内随机置换，相关项不动 ---
        mp = mult_pit.copy()
        ok = np.isfinite(mp)
        if ok.sum() > 1:
            mp[ok] = rng.permutation(mp[ok])

        vecs = {"V0_prod": corr_rank_raw,
                "V2_mult_rank": mult_raw * corr_rank_raw,
                "V4_data_ctrl": corr_rank_pit,
                "V3_pearson": corr_pearson,
                "V1_faithful": mult_pit * corr_pearson,
                "V5_placebo": mp * corr_pearson}
        for nm, vec in vecs.items():
            if vec.shape != (N,):
                raise RuntimeError(f"{nm} signal shape {vec.shape} != ({N},)")
            out[nm].iloc[j, cidx] = vec[cidx]
            diag[nm]["n_finite"] += int(np.isfinite(vec[cidx]).sum())
            diag[nm]["n_universe_obs"] += int(len(cidx))
        for nm, m in (("V1_faithful", mult_pit), ("V2_mult_rank", mult_raw), ("V5_placebo", mp)):
            diag["multiplier_mean"][nm].append(float(np.nanmean(m[cidx])))
        n_p, n_s = split_contamination(panels, i, cidx)
        diag["windows"] += 1
        diag["split_cfacpr_stockwindows"] += n_p
        diag["split_cfacshr_stockwindows"] += n_s
        diag["universe_stockwindows"] += int(len(cidx))

    for nm in VARIANTS:
        obs = diag[nm]["n_universe_obs"]
        diag[nm]["coverage"] = (diag[nm]["n_finite"] / obs) if obs else np.nan
    for nm in diag["multiplier_mean"]:
        v = diag["multiplier_mean"][nm]
        diag["multiplier_mean"][nm] = float(np.mean(v)) if v else np.nan
    diag["split_cfacpr_frac"] = (diag["split_cfacpr_stockwindows"] / diag["universe_stockwindows"]
                                 if diag["universe_stockwindows"] else np.nan)
    diag["split_cfacshr_frac"] = (diag["split_cfacshr_stockwindows"] / diag["universe_stockwindows"]
                                  if diag["universe_stockwindows"] else np.nan)
    return out, diag


def build_books(d, signals: dict) -> tuple[dict, dict]:
    """季末调仓 next-close 十分位 LS book；与生产 wq40Q 构造路径逐行同构。

    同时返回 intended 季末目标，供构造闸门逐名核对（次日不可成交名字会被
    holdings_ledger.target_book 置零，故真实数据下两侧不必恰好各 $1）。
    """
    import exp_combo_methods as ecm
    me = d.rebal
    quarterly = me[me.month % 3 == 0]
    books, targets = {}, {}
    for nm in VARIANTS:
        sig = signals[nm].where(d.univ)
        targets_m = ecm._targets(d, sig, me, "equal")
        targets_q = {t: targets_m[t] for t in quarterly if t in targets_m}
        targets[nm] = targets_q
        books[nm] = ecm._target_sleeve(d, targets_q, quarterly, d.close, "next_close")
    return books, targets


def assert_book_construction(d, book: dict, targets_q: dict, decision_dates,
                             tol: float = 1e-12) -> dict:
    """强闸门：book 必须逐名等于 intended 目标 × 次日可成交掩码。

    生产 holdings_ledger.target_book:101-108 先滤 finite/nonzero，再对次日
    execution price 缺失或 <=0 的名字置 0，然后 desired = target * nav（决策日
    nav=1.0，start 在扣费前取）。因此：
      - 非零权重必须恰为 ±1/n_side；
      - 两侧和偏离 $1 的幅度必须**恰好等于**被置零名字的 intended 权重和；
      - 净额必须恰等于「短侧置零权重和 − 长侧置零权重和」（lg=1−zl, sh=−1+zs）。
    任何无法用「次日不可成交」解释的偏差 → raise。这比要求恰好美元中性更强，
    且在真实退市/停牌数据下不会误报。
    """
    check = set(pd.DatetimeIndex(decision_dates))
    worst_diff = 0.0
    worst_unexplained = 0.0
    n_zeroed_total = 0
    n_checked = 0
    side_min = (np.inf, np.inf)
    for t, m in book.items():
        if m.execution_clock != "next_close":
            raise RuntimeError(f"wrong execution clock at {t}: {m.execution_clock}")
        if t not in check:
            continue
        intended = targets_q.get(t)
        if intended is None or len(intended) == 0:
            continue
        intended = pd.Series(intended, dtype=float)
        intended = intended[np.isfinite(intended) & intended.ne(0.0)]
        i = d.close.index.get_loc(t)
        px = d.close.iloc[i + 1].reindex(intended.index)
        tradable = np.isfinite(px) & (px > 0)
        expected = intended.where(tradable, 0.0)
        got = m.target
        if set(got.index) != set(expected.index):
            raise RuntimeError(f"construction FAILED name set at {t}: "
                               f"{len(got)} vs {len(expected)}")
        diff = float((got.reindex(expected.index) - expected).abs().max())
        worst_diff = max(worst_diff, diff)
        n_checked += 1
        zeroed = intended[~tradable]
        n_zeroed_total += int(len(zeroed))
        zl = float(zeroed[zeroed > 0].sum())
        zs = float(-zeroed[zeroed < 0].sum())
        lg = float(got[got > 0].sum())
        sh = float(got[got < 0].sum())
        if lg <= 0 or sh >= 0:
            raise RuntimeError(f"one-sided book at {t}: long={lg} short={sh}")
        side_min = (min(side_min[0], lg), min(side_min[1], -sh))
        # 偏差必须被置零权重完全解释：lg=1-zl, sh=-1+zs, net=zs-zl
        unexplained = max(abs((1.0 - lg) - zl), abs((1.0 + sh) - zs),
                          abs((lg + sh) - (zs - zl)))
        worst_unexplained = max(worst_unexplained, unexplained)
        # 非零权重必须恰为 ±1/n_side
        n_l = int((intended > 0).sum())
        n_s = int((intended < 0).sum())
        wl = got[got > 0]
        ws = got[got < 0]
        if len(wl) and float((wl - 1.0 / n_l).abs().max()) > tol:
            raise RuntimeError(f"long weights != 1/{n_l} at {t}")
        if len(ws) and float((ws + 1.0 / n_s).abs().max()) > tol:
            raise RuntimeError(f"short weights != -1/{n_s} at {t}")
    if n_checked == 0:
        raise RuntimeError("construction gate checked 0 decision dates")
    if not np.isfinite(worst_diff) or worst_diff > tol:
        raise RuntimeError(f"construction FAILED: max|book-expected|={worst_diff}")
    if not np.isfinite(worst_unexplained) or worst_unexplained > tol:
        raise RuntimeError(f"neutrality deviation NOT explained by untradable names: "
                           f"{worst_unexplained}")
    return {"n_checked": n_checked, "max_target_diff": worst_diff,
            "max_unexplained_deviation": worst_unexplained,
            "n_zeroed_untradable": n_zeroed_total,
            "min_long_side": float(side_min[0]), "min_short_side": float(side_min[1])}


def assert_dollar_neutral(book: dict, rebal_dates) -> float:
    """仅用于**价格完整**的合成场景：要求恰好 $1/side、净额 0。

    真实数据请用 assert_book_construction（次日不可成交名字会被生产置零）。
    """
    check = set(pd.DatetimeIndex(rebal_dates))
    worst = 0.0
    for j, (t, m) in enumerate(book.items()):
        if m.execution_clock != "next_close":
            raise RuntimeError(f"wrong execution clock at {t}: {m.execution_clock}")
        if t not in check:
            continue
        lg = float(m.target[m.target > 0].sum())
        sh = float(m.target[m.target < 0].sum())
        worst = max(worst, abs(float(m.target.sum())), abs(lg + sh))
        if j == 0:
            worst = max(worst, abs(lg - 1.0), abs(sh + 1.0))
        if lg <= 0 or sh >= 0:
            raise RuntimeError(f"one-sided book at {t}: long={lg} short={sh}")
    if worst > 1e-8:
        raise RuntimeError(f"leg not dollar-neutral / equal sides: {worst}")
    return worst


def assert_v0_identity(book_v0: dict, prod_book: dict, tol: float = IDENTITY_TOL) -> float:
    """P0 闸门：V0 book 与生产 wq40Q book 逐调仓日 target 逐位相等（含股票集合）。"""
    if set(book_v0) != set(prod_book):
        raise RuntimeError(f"V0 identity FAILED: date sets differ "
                           f"(mine={len(book_v0)}, prod={len(prod_book)})")
    worst = 0.0
    for t in sorted(prod_book):
        a, b = book_v0[t], prod_book[t]
        if a.execution_clock != b.execution_clock:
            raise RuntimeError(f"V0 identity FAILED clock at {t}: {a.execution_clock} vs {b.execution_clock}")
        if set(a.target.index) != set(b.target.index):
            raise RuntimeError(f"V0 identity FAILED name set at {t}: "
                               f"{len(a.target)} vs {len(b.target)}")
        if len(a.target) == 0:
            continue
        diff = float((a.target.reindex(b.target.index) - b.target).abs().max())
        worst = max(worst, diff)
    if not np.isfinite(worst) or worst > tol:
        raise RuntimeError(f"V0 identity FAILED: max|target diff|={worst} > {tol}")
    return worst


# ----------------------------------------------------------------------
# 资本配置 /  manifest / 发布
# ----------------------------------------------------------------------
def load_cap_cfgs() -> dict:
    cfgs = {}
    for tag, fname in (("regT", "p03_config_regt.json"), ("PB", "p03_config_pb.json")):
        cfg = p03.CapitalConfig()
        p = ROOT / "results" / "fiveleg_improvement_20261201" / fname
        for k, v in json.loads(p.read_text(encoding="utf-8")).items():
            if not hasattr(cfg, k):
                raise ValueError(f"unknown capital config key {k}")
            setattr(cfg, k, v)
        cfg.validate()
        cfgs[tag] = cfg
    return cfgs


def required_inputs() -> list:
    return [ROOT / "Data" / "crsp_clean_daily.parquet",
            ROOT / "Data" / "ff_factors_daily.parquet",
            ROOT / "Data" / "Compustat" / "clean" / "comp_funda.parquet",
            ROOT / "Data" / "Compustat" / "clean" / "comp_fundq.parquet",
            ROOT / "Data" / "Compustat" / "link.parquet",
            ROOT / "Data" / "Compustat" / "raw" / "comp_company.parquet",
            ROOT / "Data" / "Compustat" / "raw" / "crsp_secinfo.parquet",
            ROOT / "results" / "ipca_full_ols_holdings_20100101.csv",
            ROOT / "results" / "fiveleg_improvement_20261201" / "p03_config_pb.json",
            ROOT / "results" / "fiveleg_improvement_20261201" / "p03_config_regt.json",
            ROOT / "results" / "fiveleg_improvement_20261201" / "p01_baseline.py",
            ROOT / "results" / "fiveleg_improvement_20261201" / "p03_capital_ledger.py",
            ROOT / "results" / "fiveleg_improvement_20261201" / "p04_attribution.py",
            ROOT / "results" / "fiveleg_improvement_20261201" / "b4_quality_core.py",
            ROOT / "results" / "fiveleg_improvement_20261201" / "c1_capital_efficient.py",
            ROOT / "results" / "sharpe_offensive_20261202" / "PRE_REGISTRATION.md",
            ROOT / "alpha_ops.py", ROOT / "data_loader.py", ROOT / "factors.py",
            ROOT / "factor_eval.py", ROOT / "characteristics.py",
            ROOT / "characteristics_alpha.py", ROOT / "characteristics_alpha2.py",
            ROOT / "characteristics_alpha3.py", ROOT / "characteristics_alpha4.py",
            ROOT / "factor_fundamentals.py", ROOT / "factor_fundamentals_ext.py",
            ROOT / "portfolio_multifactor.py", ROOT / "portfolio_multifactor_strategy.py",
            ROOT / "sota_additions.py", ROOT / "fiveleg_variant_utils.py",
            ROOT / "momentum_targetvol.py", ROOT / "overnight_smallcap_leg.py",
            ROOT / "exp_weight_opt.py", ROOT / "exp_rebalance_freq.py",
            ROOT / "flagship_optimize.py", ROOT / "capped_weights.py",
            ROOT / "holdings_ledger.py", ROOT / "exp_combo_methods.py",
            ROOT / "labels_zh.py"]


def _sha(p) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def publish_files(tmpdir: Path, outdir: Path, names) -> None:
    """临时目录产物集合发布；任一替换失败回滚全部旧文件，避免新旧混合。"""
    backup = outdir / ".h10_backup"
    if backup.exists():
        shutil.rmtree(backup)
    backup.mkdir()
    for n in names:
        if (outdir / n).exists():
            shutil.copy2(outdir / n, backup / n)
    try:
        for n in names:
            os.replace(tmpdir / n, outdir / n)
    except Exception:
        for n in names:
            if (backup / n).exists():
                os.replace(backup / n, outdir / n)
            elif (outdir / n).exists():
                (outdir / n).unlink()
        raise
    finally:
        if backup.exists():
            shutil.rmtree(backup)
        if tmpdir.exists():
            shutil.rmtree(tmpdir)


# ----------------------------------------------------------------------
# dry-run（合成，不载 CRSP）
# ----------------------------------------------------------------------
def run_dry() -> int:
    from unittest.mock import patch
    from factors import FactorData
    days = pd.bdate_range("2019-01-01", periods=160)
    rebal = pd.DatetimeIndex(days.to_series().groupby([days.year, days.month]).max().values)
    cols = [f"1{i:04d}" for i in range(60)]
    rng = np.random.default_rng(7)
    close = pd.DataFrame(100.0 * np.cumprod(1 + rng.normal(0, 0.01, (len(days), 60)), axis=0),
                         index=days, columns=cols)
    ret = close.pct_change().fillna(0.0)
    mc = pd.DataFrame(1e8, index=days, columns=cols)
    dv = pd.DataFrame(1e7, index=days, columns=cols)
    ff = pd.DataFrame({"mktrf": 0.0, "rf": 0.0}, index=days)
    univ = pd.DataFrame(True, index=rebal, columns=cols)
    d = FactorData(close, ret, mc, dv, ff, rebal, univ)
    high = close.values * 1.01
    vol = rng.uniform(1e5, 1e7, (len(days), 60))
    cp = np.ones((len(days), 60)); cs = np.ones((len(days), 60))
    cp[:80, 0] = 0.2; cs[:80, 0] = 0.2          # 第80日 1:5 反向拆股（已知调整）
    cp[120:, 1] = 0.5; cs[120:, 1] = 0.5        # 第120日拆股，用于前视扰动
    panels = {"high": high.astype(np.float32), "vol": vol.astype(np.float32),
              "cfacpr": cp.astype(np.float32), "cfacshr": cs.astype(np.float32)}
    with patch(__name__ + ".load_price_panels", return_value=panels):
        sig, diag = wq40_signals(d, load_price_panels(d))
    books, targets = build_books(d, sig)
    q = rebal[rebal.month % 3 == 0]
    neutral = {nm: assert_dollar_neutral(b, q) for nm, b in books.items()}
    constr = {nm: assert_book_construction(d, b, targets[nm], q) for nm, b in books.items()}
    # 恒等闸门必须能抓到扰动（变异测试）
    bad = {t: m for t, m in books["V0_prod"].items()}
    t0 = sorted(bad)[0]
    m = bad[t0]
    tgt = m.target.copy(); tgt.iloc[0] = tgt.iloc[0] + 1e-6
    from holdings_ledger import Month
    bad[t0] = Month(m.gross, tgt, m.end_value, m.internal_cost, m.internal_turnover,
                    m.overnight_carry, m.execution_clock)
    try:
        assert_v0_identity(bad, books["V0_prod"])
        raise AssertionError("identity gate did NOT catch perturbation")
    except RuntimeError:
        pass
    assert_v0_identity(books["V0_prod"], books["V0_prod"])
    print(f"[dry] F-H10 PASS: variants={list(books)}, neutral_max={max(neutral.values()):.2e}, "
          f"windows={diag['windows']}, split_frac={diag['split_cfacshr_frac']:.4f}")
    print(f"[dry] coverage={ {v: round(diag[v]['coverage'], 4) for v in VARIANTS} }")
    print(f"[dry] construction={ {k: v['max_unexplained_deviation'] for k, v in constr.items()} }")
    return 0


# ----------------------------------------------------------------------
# 全量
# ----------------------------------------------------------------------
def run_full(outdir: Path, force: bool) -> int:
    outdir.mkdir(parents=True, exist_ok=True)
    names = ["h10_variants.csv", "h10_port_monthly.csv", "h10_leg_monthly.csv",
             "h10_signal_diag.csv", "h10_config.json"]
    if not force and any((outdir / n).exists() for n in names):
        raise FileExistsError("outputs exist; use --force")
    import exp_combo_methods as ecm
    from factors import FactorData, prepare

    print("[1/7] 生产五腿 build_legs(books=True) ...", flush=True)
    legs_all, cand, holdings = ecm.build_legs(books=True)
    base_books = {nm: holdings[nm] for nm in LEGS}
    prod_wq = base_books["wq40Q"]
    del legs_all, cand, holdings
    gc.collect()

    print("[2/7] top3000 + high/vol/cfacpr/cfacshr 面板 ...", flush=True)
    d = prepare(None, None, top_univ=3000)
    active = d.close.columns[d.univ.any(axis=0).values]
    d = FactorData(d.close[active], d.ret[active], d.mcap[active], d.dollarvol[active],
                   d.ff, d.rebal, d.univ[active])
    panels = load_price_panels(d)
    signals, diag = wq40_signals(d, panels)
    del panels
    gc.collect()
    new_books, new_targets = build_books(d, signals)
    qdates = d.rebal[d.rebal.month % 3 == 0]
    constr = {nm: assert_book_construction(d, b, new_targets[nm], qdates)
              for nm, b in new_books.items()}
    ident = assert_v0_identity(new_books["V0_prod"], prod_wq)
    print(f"      V0 恒等闸门 max|target diff| = {ident:.3e}", flush=True)
    print(f"      构造闸门：不可成交置零 {sum(c['n_zeroed_untradable'] for c in constr.values())} 名，"
          f"max 未解释偏差 {max(c['max_unexplained_deviation'] for c in constr.values()):.3e}",
          flush=True)
    mcap, univ = d.mcap, d.univ
    del d, signals
    gc.collect()

    print("[3/7] 组合变体：base/V1..V5/no_wq40 ...", flush=True)
    variants = {"base": base_books,
                "no_wq40": {k: v for k, v in base_books.items() if k != "wq40Q"}}
    for nm in VARIANTS[1:]:
        variants[nm] = {**{k: v for k, v in base_books.items() if k != "wq40Q"},
                        "wq40Q": new_books[nm]}
    # 其余四腿必须逐位不变
    for nm, hold in variants.items():
        for lg in LEGS:
            if lg == "wq40Q" or lg not in hold:
                continue
            assert_v0_identity(hold[lg], base_books[lg])

    rf_m = rf_monthly(load_rf_daily())
    cap_cfgs = load_cap_cfgs()

    print("[4/7] 共同窗 rolling iv + P03 uniform/measured × PB/regT ...", flush=True)
    leg_frames = {}
    for nm, hold in variants.items():
        leg_names = [x for x in LEGS if x in hold]
        leg_frames[nm] = b4.leg_natural_frame(hold, leg_names).loc[LEG_START:]
    common = leg_frames["base"].dropna().index
    for nm in variants:
        common = common.intersection(leg_frames[nm].dropna().index)
    for nm in variants:
        leg_frames[nm] = leg_frames[nm].reindex(common)
        if leg_frames[nm].isna().any().any():
            raise RuntimeError(f"common window NaN: {nm}")

    rows, port_monthly, recon_all = [], [], {}
    for nm, hold in variants.items():
        leg_names = [x for x in LEGS if x in hold]
        W = ecm.rolling_alloc(leg_frames[nm], "iv", warmup=b4.WARMUP,
                              reest=b4.REEST, vol_win=b4.VOL_WIN)
        port = combined_net(hold, W, cost=COST).dropna()
        met_p, _ = b4.series_metrics(port, rf_m)
        rows.append({"variant": nm, "level": "fiveleg_iv_roll",
                     "caliber": "pure_pnl_DIAGNOSTIC", **met_p})
        exp0 = p03.exposure_from_books(hold, W, cost=COST)
        mix = c1.measured_short_mix(hold, W, mcap, univ, dates=exp0.index)
        expm = c1.attach_measured_mix(exp0, mix)
        for mm, exp in (("uniform", exp0), ("measured", expm)):
            for tag, cfg in cap_cfgs.items():
                led, recon = p03.build_ledger(exp, rf_m, cfg)
                met, sub = b4.capital_metrics(led)
                recon_all[f"{nm}_{mm}_{tag}"] = recon
                rows.append({"variant": nm, "level": f"fiveleg_cap_{tag}_{mm}",
                             "caliber": "total_capital", **met,
                             "n_margin_violations": int(led["margin_violation"].sum())})
                if tag == "PB" and mm == "uniform":
                    for _, r in sub.iterrows():
                        port_monthly.append({"variant": nm, "formation_date": r.name,
                                             "realized_month": r["realized_month"],
                                             "total_net": r["total_net"], "rf": r["rf"],
                                             "excess": r["excess_total"]})
        print(f"      {nm}: done", flush=True)

    print("[5/7] 新腿 standalone 自然月 + 资本化 PB ...", flush=True)
    leg_monthly, leg_rows = [], []
    pb = cap_cfgs["PB"]
    for nm, nb in new_books.items():
        nat = b4.leg_natural(nb)
        for t, r in nat.iterrows():
            leg_monthly.append({"leg": nm, "formation_date": t, "caliber": "natural_pnl",
                                "net": r["net"], "cost": r["cost"], "turnover": r["turnover"]})
        idx = pd.DatetimeIndex(sorted(nb))
        W1 = pd.DataFrame({nm: 1.0}, index=idx)
        led, recon = p04.capital_ledger_frame({nm: nb}, W1, rf_m, pb)
        led["realized_month"] = pd.to_datetime(led["realized_month"])
        met, sub = b4.capital_metrics(led)
        recon_all[f"standalone_{nm}_PB"] = recon
        rows.append({"variant": nm, "level": "standalone_cap_PB", "caliber": "total_capital",
                     **met, "n_margin_violations": int(led["margin_violation"].sum())})
        for _, r in sub.iterrows():
            leg_monthly.append({"leg": nm, "formation_date": r.name,
                                "realized_month": r["realized_month"], "caliber": "total_capital",
                                "net": r["total_net"], "rf": r["rf"], "excess": r["excess_total"]})
        metn, _ = b4.series_metrics(nat["net"], rf_m)
        rows.append({"variant": nm, "level": "standalone_iv", "caliber": "pure_pnl_DIAGNOSTIC",
                     **metn, "turnover_mean": float(nat["turnover"].mean()),
                     "cost_mean_bp": float(nat["cost"].mean() * 1e4)})
    # 生产 wq40Q standalone 参照（同一资本口径）
    idx = pd.DatetimeIndex(sorted(prod_wq))
    led, recon = p04.capital_ledger_frame({"wq40Q": prod_wq},
                                          pd.DataFrame({"wq40Q": 1.0}, index=idx), rf_m, pb)
    led["realized_month"] = pd.to_datetime(led["realized_month"])
    met, sub = b4.capital_metrics(led)
    recon_all["standalone_prod_wq40Q_PB"] = recon
    rows.append({"variant": "prod_wq40Q", "level": "standalone_cap_PB", "caliber": "total_capital",
                 **met, "n_margin_violations": int(led["margin_violation"].sum())})
    for _, r in sub.iterrows():
        leg_monthly.append({"leg": "prod_wq40Q", "formation_date": r.name,
                            "realized_month": r["realized_month"], "caliber": "total_capital",
                            "net": r["total_net"], "rf": r["rf"], "excess": r["excess_total"]})

    print("[6/7] 基线复现闸门 + Δ ...", flush=True)
    df = pd.DataFrame(rows)
    brow = df[(df.variant == "base") & (df.level == "fiveleg_cap_PB_uniform")]
    if len(brow) != 1:
        raise RuntimeError("base PB uniform row missing/duplicated")
    bsh = float(brow.iloc[0]["sharpe_rf_excess_STANDARD"])
    bn = int(brow.iloc[0]["n_months"])
    if not np.isfinite(bsh) or abs(bsh - BASE_SHARPE) > 1e-8 or bn != EXPECTED_N:
        raise RuntimeError(f"baseline reproduction FAILED: sharpe={bsh} n={bn}")
    v0row = df[(df.variant == "V0_prod") & (df.level == "standalone_cap_PB")]
    prow = df[(df.variant == "prod_wq40Q") & (df.level == "standalone_cap_PB")]
    if len(v0row) != 1 or len(prow) != 1:
        raise RuntimeError("standalone V0/prod rows missing")
    standalone_ident = abs(float(v0row.iloc[0]["sharpe_rf_excess_STANDARD"])
                           - float(prow.iloc[0]["sharpe_rf_excess_STANDARD"]))
    if standalone_ident > 1e-10:
        raise RuntimeError(f"V0 standalone capital Sharpe != production: {standalone_ident}")
    for level, rr in df.groupby("level"):
        base = rr[rr.variant == "base"]
        if len(base) != 1:
            continue
        b = base.iloc[0]
        key = ("sharpe_rf_excess_STANDARD" if level.startswith(("fiveleg_cap_", "standalone_cap_"))
               else "sharpe_pure_pnl_DIAGNOSTIC")
        for i in rr.index:
            df.loc[i, "delta_sharpe_vs_base"] = df.loc[i, key] - b[key]
            df.loc[i, "delta_cagr_vs_base"] = df.loc[i, "port_cagr"] - b["port_cagr"]
            df.loc[i, "delta_mdd_vs_base"] = df.loc[i, "mdd"] - b["mdd"]

    print("[7/7] 集合原子落盘 ...", flush=True)
    tmpdir = outdir / ".h10_tmp"
    if tmpdir.exists():
        shutil.rmtree(tmpdir)
    tmpdir.mkdir()
    df.to_csv(tmpdir / "h10_variants.csv", index=False)
    pd.DataFrame(port_monthly).to_csv(tmpdir / "h10_port_monthly.csv", index=False)
    pd.DataFrame(leg_monthly).to_csv(tmpdir / "h10_leg_monthly.csv", index=False)
    drows = []
    for v in VARIANTS:
        drows.append({"variant": v, "n_finite": diag[v]["n_finite"],
                      "n_universe_obs": diag[v]["n_universe_obs"], "coverage": diag[v]["coverage"]})
    drows.append({"variant": "_windows", "n_finite": diag["windows"],
                  "n_universe_obs": diag["universe_stockwindows"],
                  "coverage": diag["split_cfacpr_frac"]})
    drows.append({"variant": "_split_cfacshr", "n_finite": diag["split_cfacshr_stockwindows"],
                  "n_universe_obs": diag["universe_stockwindows"],
                  "coverage": diag["split_cfacshr_frac"]})
    for v, m in diag["multiplier_mean"].items():
        drows.append({"variant": f"_mult_mean_{v}", "n_finite": np.nan,
                      "n_universe_obs": np.nan, "coverage": m})
    pd.DataFrame(drows).to_csv(tmpdir / "h10_signal_diag.csv", index=False)

    inputs = required_inputs()
    missing = [str(p) for p in inputs if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing F-H10 manifest inputs: {missing}")
    import scipy
    import statsmodels.api as sm
    config = {"version": "f-h10-v1", "trial_id": "F-H10", "seed": SEED,
              "original_formula": "(-1*rank(stddev(high,10)))*correlation(high,volume,10)",
              "production_formula": "-ts_corr(cs_rank(raw_high),cs_rank(raw_vol),10,min_obs=8)",
              "deviation_origin": "results/factor_candidates_batch4.html:78 transcription",
              "window": WINDOW, "min_obs": MIN_OBS, "std_ddof": DDOF,
              "pit": {"high": "high_t*cfacpr_i/cfacpr_t", "vol": "vol_t*cfacshr_t/cfacshr_i",
                      "identity_checked": "adjhigh=high/cfacpr, max|ratio*cfacpr-1|=2.22e-16",
                      "panel_dtype": "float32 (production parity); window arithmetic float64"},
              "variants": VARIANTS, "port_variants": PORT_VARIANTS,
              "rebalance": "quarterly (3/6/9/12), next_close, $1/side equal-weight decile LS",
              "universe": "top3000 production", "cost": COST,
              "v0_book_identity_maxdiff": ident,
              "v0_standalone_sharpe_maxdiff": standalone_ident,
              "dollar_neutral_synthetic_only": "assert_dollar_neutral 仅用于价格完整合成场景",
              "book_construction": constr,
              "baseline_reproduction": {"sharpe": bsh, "n_months": bn},
              "common_window": [str(common[0]), str(common[-1]), int(len(common))],
              "signal_diag": diag, "capital_configs": {k: asdict(v) for k, v in cap_cfgs.items()},
              "reconciliation": recon_all,
              "input_manifest": {str(p): _sha(p) for p in inputs},
              "code_sha256": _sha(Path(__file__)),
              "software": {"python": sys.version.split()[0], "pandas": pd.__version__,
                           "numpy": np.__version__, "statsmodels": sm.__version__,
                           "scipy": scipy.__version__, "pyarrow": __import__("pyarrow").__version__},
              "caveats": ["2015-2025 development history / pseudo-OOS",
                          "borrow/financing/basis ESTIMATE",
                          "raw-high variants contaminated by within-window splits (see diag)",
                          "cfacpr float32 rounding ~6e-8 relative; PIT ratio error ~1e-7",
                          "stddev ddof=1 and percentile rank convention fixed, not re-tested",
                          "6 signals x 2 mix x 2 margin = 24 portfolio trials; BH-FDR required"]}
    (tmpdir / "h10_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    publish_files(tmpdir, outdir, names)
    show = df[df.level.isin(["fiveleg_cap_PB_uniform", "standalone_cap_PB"])]
    print(show[["variant", "level", "sharpe_rf_excess_STANDARD", "port_cagr", "mdd",
                "n_months", "delta_sharpe_vs_base"]].to_string(index=False), flush=True)
    print(f"[out] {outdir}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    if args.dry_run:
        return run_dry()
    return run_full(Path(args.outdir) if args.outdir else HERE, args.force)


if __name__ == "__main__":
    raise SystemExit(main())