# -*- coding: utf-8 -*-
"""五腿 FF6 暴露补跑（预注册 sharpe_offensive §9）。

复用已有组合P03账本；只重建缺失的五腿与core三分信号资本序列。
FF6=mktrf/smb/hml/rmw/cma/umd（ff_fivefactors.parquet已含umd），
OLS+Newey-West HAC 3/4/5；输出CSV与中文报告。
"""
from __future__ import annotations

import argparse
import gc
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
import sys
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results" / "fiveleg_improvement_20261201"))

import p04_attribution as p04
import p03_capital_ledger as p03
from p01_baseline import load_rf_daily, rf_monthly, sharpe_excess

FF6 = ["mktrf", "smb", "hml", "rmw", "cma", "umd"]
FF6_PATH = ROOT / "DAta.updated" / "Compustat" / "raw" / "ff_fivefactors.parquet"
PORT_LEDGER = ROOT / "results" / "fiveleg_improvement_20261201" / "p03_pb" / "p03_ledger_monthly.csv"
WIN_START, WIN_END = "2015-02-01", "2025-12-31"
LAGS = (3, 4, 5)


def required_inputs():
    return [FF6_PATH, PORT_LEDGER,
            ROOT / "results" / "fiveleg_improvement_20261201" / "p03_config_pb.json",
            ROOT / "results" / "fiveleg_improvement_20261201" / "p01_baseline.py",
            ROOT / "results" / "fiveleg_improvement_20261201" / "p03_capital_ledger.py",
            ROOT / "results" / "fiveleg_improvement_20261201" / "p04_attribution.py",
            ROOT / "exp_combo_methods.py", ROOT / "holdings_ledger.py",
            ROOT / "data_loader.py", ROOT / "factors.py", ROOT / "factor_eval.py",
            ROOT / "characteristics.py", ROOT / "characteristics_alpha.py",
            ROOT / "characteristics_alpha2.py", ROOT / "characteristics_alpha3.py",
            ROOT / "characteristics_alpha4.py", ROOT / "alpha_ops.py",
            ROOT / "factor_fundamentals.py", ROOT / "factor_fundamentals_ext.py",
            ROOT / "portfolio_multifactor.py", ROOT / "portfolio_multifactor_strategy.py",
            ROOT / "sota_additions.py", ROOT / "fiveleg_variant_utils.py",
            ROOT / "momentum_targetvol.py", ROOT / "overnight_smallcap_leg.py",
            ROOT / "exp_weight_opt.py", ROOT / "exp_rebalance_freq.py",
            ROOT / "flagship_optimize.py", ROOT / "capped_weights.py", ROOT / "labels_zh.py",
            ROOT / "results" / "ipca_full_ols_holdings_20100101.csv",
            ROOT / "Data" / "ff_factors_daily.parquet",
            ROOT / "Data" / "crsp_clean_daily.parquet",
            ROOT / "Data" / "Compustat" / "clean" / "comp_funda.parquet",
            ROOT / "Data" / "Compustat" / "clean" / "comp_fundq.parquet",
            ROOT / "Data" / "Compustat" / "link.parquet",
            ROOT / "Data" / "Compustat" / "raw" / "comp_company.parquet",
            ROOT / "Data" / "Compustat" / "raw" / "crsp_secinfo.parquet"]


def publish_files(tmpdir: Path, outdir: Path, names):
    """临时目录产物统一发布；失败回滚旧文件，避免新旧混合残留。"""
    import os
    import shutil
    backupdir = outdir / ".ff6_backup"
    if backupdir.exists():
        shutil.rmtree(backupdir)
    backupdir.mkdir()
    for name in names:
        if (outdir / name).exists():
            shutil.copy2(outdir / name, backupdir / name)
    try:
        for name in names:
            os.replace(tmpdir / name, outdir / name)
    except Exception:
        for name in names:
            if (backupdir / name).exists():
                os.replace(backupdir / name, outdir / name)
            elif (outdir / name).exists():
                (outdir / name).unlink()
        raise
    finally:
        if backupdir.exists():
            shutil.rmtree(backupdir)
        if tmpdir.exists():
            shutil.rmtree(tmpdir)


def ff6_monthly(path=FF6_PATH):
    d = pd.read_parquet(path)
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date").sort_index()
    if d.index.isna().any():
        raise ValueError("FF6 contains NaT dates")
    if not d.index.is_unique:
        raise ValueError("FF6 duplicate dates")
    missing = [c for c in FF6 if c not in d]
    if missing:
        raise ValueError(f"FF6 missing columns: {missing}")
    f = d[FF6].astype(float)
    if np.isinf(f.values).any() or np.isnan(f.values).any():
        raise ValueError("FF6 contains inf or NaN")
    m = (1.0 + f).groupby(f.index.to_period("M")).prod(min_count=1) - 1.0
    m.index = m.index.to_timestamp(how="end")
    if not m.index.is_unique or not m.index.is_monotonic_increasing:
        raise ValueError("FF6 monthly index must be unique and increasing")
    return m


def manual_nw_cov(X, resid, lags):
    """Bartlett Newey-West协方差，独立于statsmodels用于交叉校验。"""
    X = np.asarray(X, float); e = np.asarray(resid, float)
    n, k = X.shape
    S = X.T @ (X * e[:, None] ** 2)
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        Gamma = X[lag:].T @ (X[:-lag] * e[lag:, None] * e[:-lag, None])
        S += w * (Gamma + Gamma.T)
    bread = np.linalg.pinv(X.T @ X)
    return bread @ S @ bread


def regress_ff6(y: pd.Series, factors: pd.DataFrame, lags=LAGS, expected_n=None):
    """y为实现月资本化超额；返回NW3/4/5回归行（Period闭区间，连续月守卫）。"""
    df = pd.concat([y.rename("y"), factors], axis=1)
    per = df.index.to_period("M")
    mask = (per >= pd.Period(WIN_START[:7], "M")) & (per <= pd.Period(WIN_END[:7], "M"))
    df = df.loc[mask].dropna()
    if not df.index.is_unique:
        raise ValueError("FF6 regression index has duplicate months")
    if len(df) == 0:
        raise ValueError("empty FF6 regression sample")
    if len(df) < 24:
        raise ValueError(f"insufficient FF6 sample: {len(df)}")
    expected = pd.period_range(df.index.min().to_period("M"), df.index.max().to_period("M"), freq="M")
    if len(expected) != len(df):
        raise ValueError(f"FF6 regression missing months: expected {len(expected)}, got {len(df)}")
    if expected_n is not None and len(df) != expected_n:
        raise ValueError(f"FF6 regression n={len(df)} != expected {expected_n}")
    yv = df["y"].to_numpy(float)
    X = sm.add_constant(df[FF6].to_numpy(float), has_constant="add")
    fit = sm.OLS(yv, X).fit()
    rows = []
    for lag in lags:
        cov = cov_hac(fit, nlags=lag, use_correction=False)
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
        t = fit.params / se
        manual = manual_nw_cov(X, fit.resid, lag)
        diff = float(np.max(np.abs(cov - manual)))
        if diff >= 1e-8:
            raise RuntimeError(f"NW covariance mismatch lag={lag}: {diff}")
        pvals = 2.0 * norm.sf(np.abs(t))
        def stars(pv):
            return "***" if pv < 0.01 else "**" if pv < 0.05 else "*" if pv < 0.10 else ""
        rows.append({"lag": lag, "n": len(df),
                     "alpha_monthly": float(fit.params[0]),
                     "alpha_annual_arith": float(fit.params[0] * 12.0),
                     "alpha_se": float(se[0]), "alpha_t": float(t[0]),
                     "alpha_p": float(pvals[0]), "alpha_sig": stars(pvals[0]),
                     "r2": float(fit.rsquared), "adj_r2": float(fit.rsquared_adj),
                     "cond_number": float(np.linalg.cond(X)),
                     "nw_manual_maxdiff": diff,
                     **{f"beta_{c}": float(fit.params[j + 1]) for j, c in enumerate(FF6)},
                     **{f"se_{c}": float(se[j + 1]) for j, c in enumerate(FF6)},
                     **{f"t_{c}": float(t[j + 1]) for j, c in enumerate(FF6)},
                     **{f"p_{c}": float(pvals[j + 1]) for j, c in enumerate(FF6)},
                     **{f"sig_{c}": stars(pvals[j + 1]) for j, c in enumerate(FF6)}})
    return rows


def book_capital_series(name: str, book: dict, rf_m: pd.Series, cfg):
    """单book独立$1权益P03 PB资本序列（与P04腿风格回归同口径）。"""
    idx = pd.DatetimeIndex(sorted(book))
    W = pd.DataFrame({name: 1.0}, index=idx)
    led, recon = p04.capital_ledger_frame({name: book}, W, rf_m, cfg)
    led["realized_month"] = pd.to_datetime(led["realized_month"])
    out = led.set_index("realized_month")[["total_net", "rf", "excess_total"]].sort_index()
    return out, recon


def reconstruct_books():
    """重：只构建生产五腿book；不第二次加载CRSP重建core分信号（P1-4）。"""
    import exp_combo_methods as ecm
    print("[1/2] build_legs(books=True) ...", flush=True)
    legs_all, cand, holdings = ecm.build_legs(books=True)
    books = {nm: holdings[nm] for nm in p04.LEGS}
    del legs_all, cand, holdings; gc.collect()
    print("[2/2] five leg books ready", flush=True)
    return books


def render_report(reg: pd.DataFrame, port_stats: dict, path: Path):
    primary = reg[reg["lag"] == 5].set_index("series")
    def f(x, d=3):
        return "—" if pd.isna(x) else f"{x:.{d}f}"
    def sig(v):
        return "" if pd.isna(v) else str(v)
    def beta_cell(r, c):
        return f"{f(r[f'beta_{c}'])}{sig(r[f'sig_{c}'])}"
    port = primary.loc["PORT_fiveleg"]
    lines = ["# 五腿策略 FF6 因子暴露报告", "",
             "## 一、结论摘要", "",
             f"- 组合资本化超额对 FF6 的 alpha：**{f(port['alpha_annual_arith']*100,2)}%/年**，"
             f"NW SE(月频)={f(port['alpha_se'],4)}，t={f(port['alpha_t'],2)}，p={f(port['alpha_p'],3)} "
             f"{sig(port['alpha_sig'])}，R²={f(port['r2'],3)}（NW5）。",
             f"- 组合资本化口径复现：夏普 **{port_stats['sharpe']:.4f}**，n={port_stats['n']}。",
             "- 显著性标记：*** p<0.01，** p<0.05，* p<0.10；完整SE/p值见 ff6_regressions.csv。", "",
             "## 二、数据与方法", "",
             f"- 样本：2015-02～2025-12，{port_stats['n']}个实现月；y=总资本net−实现月rf。",
             "- 组合复用P03 PB账本；五腿按独立$1权益接同一P03 PB账本。",
             "- FF6：mktrf/smb/hml/rmw/cma/umd，日度复利到实现月；OLS含截距。",
             "- 标准误：Newey-West HAC（Bartlett核，use_correction=False），滞后3/4/5期；p值正态近似。",
             "- 旧FF5（191月毛LS、无umd）与P04 style_betas（FF4+自定义因子、NW6）不满足本报告口径，未重跑。", "",
             "## 三、组合 FF6（NW5）", "",
             "| 项目 | 系数 | NW SE | t | p | 显著性 |", "|---|---:|---:|---:|---:|---|",
             f"| alpha年化 | {f(port['alpha_annual_arith']*100,2)}% | {f(port['alpha_se'],4)}(月频) | "
             f"{f(port['alpha_t'],2)} | {f(port['alpha_p'],3)} | {sig(port['alpha_sig'])} |"]
    for c in FF6:
        lines.append(f"| {c} | {f(port[f'beta_{c}'])} | {f(port[f'se_{c}'],4)} | "
                     f"{f(port[f't_{c}'],2)} | {f(port[f'p_{c}'],3)} | {sig(port[f'sig_{c}'])} |")
    lines += [f"| R² | {f(port['r2'],3)} | — | — | — | — |",
              f"| adjR² | {f(port['adj_r2'],3)} | — | — | — | — |",
              f"| 条件数 | {f(port['cond_number'],2)} | — | — | — | — |", "",
              "## 四、五腿 FF6（NW5）", "",
              "| 腿 | alpha年化% | alpha SE | alpha t | alpha p | sig | R² | mktrf | smb | hml | rmw | cma | umd |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for nm in ["leg_core", "leg_small", "leg_wq40Q", "leg_neissQ", "leg_ipca"]:
        r = primary.loc[nm]
        lines.append(f"| {nm} | {f(r['alpha_annual_arith']*100,2)} | {f(r['alpha_se'],4)} | "
                     f"{f(r['alpha_t'],2)} | {f(r['alpha_p'],3)} | {sig(r['alpha_sig'])} | {f(r['r2'],3)} | "
                     + " | ".join(beta_cell(r, c) for c in FF6) + " |")
    lines += ["", "## 五、Newey-West 滞后3/4/5敏感性（alpha）", "",
              "| 序列 | NW3 alpha% | NW3 t | NW3 sig | NW4 alpha% | NW4 t | NW4 sig | NW5 alpha% | NW5 t | NW5 sig |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for nm in primary.index:
        cells = [nm]
        for lag in (3, 4, 5):
            r = reg[(reg["series"] == nm) & (reg["lag"] == lag)].iloc[0]
            cells += [f(r['alpha_annual_arith'] * 100, 2), f(r['alpha_t'], 2), sig(r['alpha_sig'])]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## 六、解释与边界", "",
              "- alpha与各β的显著性按NW标准误阅读；滞后3/4/5完整系数、SE、t、p值见 ff6_regressions.csv。",
              "- FF6源：DAta.updated/Compustat/raw/ff_fivefactors.parquet（含umd）；SMB与Data/ff_factors_daily.parquet的vintage不同，跨旧FF4/FF5比较需注意。",
              "- 资本化口径包含现金/融资/借券/保证金/基差估计；借券率仍ESTIMATE。",
              "- Compustat为RESTATED；2015-2025为开发历史/伪OOS，不是独立样本。",
              "- FF6暴露是归因，不是可交易信号；显著β可能是风险/协方差渠道，不能直接宣称选股alpha。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_full(outdir: Path, force: bool):
    outdir.mkdir(parents=True, exist_ok=True)
    names = ["ff6_leg_monthly.csv", "ff6_regressions.csv", "ff6_report.md", "ff6_config.json"]
    if not force and any((outdir / n).exists() for n in names):
        raise FileExistsError("outputs exist; use --force")
    print("[1/5] 复用组合P03账本 + FF6月频 ...", flush=True)
    port = pd.read_csv(PORT_LEDGER, parse_dates=["realized_month"])
    port = port.set_index("realized_month")[["total_net", "rf", "excess_total"]].sort_index()
    port_per = port.index.to_period("M")
    port_mask = (port_per >= pd.Period(WIN_START[:7], "M")) & (port_per <= pd.Period(WIN_END[:7], "M"))
    port_win = port.loc[port_mask]
    port_stats = {"n": int(len(port_win)),
                  "sharpe": float(sharpe_excess(port_win["total_net"], port_win["rf"]))}
    if abs(port_stats["sharpe"] - 1.3662483821428273) > 1e-8 or port_stats["n"] != 131:
        raise RuntimeError(f"portfolio ledger reproduction failed: {port_stats}")
    factors = ff6_monthly()

    print("[2/5] 重建五腿资本序列 ...", flush=True)
    books = reconstruct_books()
    rf_m = rf_monthly(load_rf_daily())
    cfg = p04.load_capital_config()
    series = {"PORT_fiveleg": port}
    recon = {}
    for nm, book in books.items():
        s, r = book_capital_series(nm, book, rf_m, cfg)
        series[f"leg_{nm}"] = s
        recon[nm] = r
        print(f"      {nm}: {len(s)} months", flush=True)
    del books; gc.collect()

    print("[3/5] FF6 NW3/4/5 ...", flush=True)
    rows = []
    for nm, s in series.items():
        sp = s.index.to_period("M")
        smask = (sp >= pd.Period(WIN_START[:7], "M")) & (sp <= pd.Period(WIN_END[:7], "M"))
        if int(smask.sum()) != 131:
            raise RuntimeError(f"{nm} main-window n={int(smask.sum())} != 131")
        for r in regress_ff6(s["excess_total"], factors, LAGS, expected_n=131):
            rows.append({"series": nm, **r})
    reg = pd.DataFrame(rows)
    long_rows = []
    for nm, s in series.items():
        for t, r in s.iterrows():
            long_rows.append({"series": nm, "realized_month": t,
                              "total_net": r["total_net"], "rf": r["rf"],
                              "excess_total": r["excess_total"]})

    print("[4/5] 原子落盘 ...", flush=True)
    import os
    import shutil
    import scipy
    def _sha(p):
        h = hashlib.sha256()
        with Path(p).open("rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    tmpdir = outdir / ".ff6_tmp"
    if tmpdir.exists():
        shutil.rmtree(tmpdir)
    tmpdir.mkdir()
    pd.DataFrame(long_rows).to_csv(tmpdir / "ff6_leg_monthly.csv", index=False)
    reg.to_csv(tmpdir / "ff6_regressions.csv", index=False)
    render_report(reg, port_stats, tmpdir / "ff6_report.md")
    input_paths = required_inputs()
    missing_inputs = [str(p) for p in input_paths if not p.exists()]
    if missing_inputs:
        raise FileNotFoundError(f"missing FF6 manifest inputs: {missing_inputs}")
    from dataclasses import asdict
    config = {"version": "ff6-fiveleg-v1", "trial_id": "FF6-1", "factors": FF6, "lags": LAGS,
              "window": [WIN_START, WIN_END], "caliber": "P03 PB total_net - realized rf",
              "portfolio_reproduction": port_stats, "reconciliation": recon,
              "capital_config": asdict(cfg),
              "input_manifest": {str(p): _sha(p) for p in input_paths},
              "code_sha256": _sha(Path(__file__)),
              "software": {"python": sys.version.split()[0], "pandas": pd.__version__,
                           "numpy": np.__version__, "statsmodels": sm.__version__,
                           "scipy": scipy.__version__, "pyarrow": __import__("pyarrow").__version__},
              "caveats": ["RESTATED", "estimated borrow/financing/basis",
                          "2015-2025 development history", "attribution not trading signal",
                          "FF6 SMB vintage differs from Data/ff_factors_daily.parquet"]}
    (tmpdir / "ff6_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    publish_files(tmpdir, outdir, names)
    print(reg[reg["lag"] == 5][["series", "alpha_annual_arith", "alpha_t", "r2",
                                "beta_mktrf", "beta_smb", "beta_hml", "beta_rmw",
                                "beta_cma", "beta_umd"]].round(4).to_string(index=False), flush=True)
    print(f"[out] {outdir / 'ff6_report.md'}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    return run_full(Path(args.outdir) if args.outdir else HERE, args.force)


if __name__ == "__main__":
    raise SystemExit(main())
