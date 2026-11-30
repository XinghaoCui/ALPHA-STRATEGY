"""Fit IPCA (Kelly-Pruitt-Su 2019, JFE) on a monthly point-in-time characteristic panel.

Model:  r_{i,t+1} = z_{i,t}' Gamma f_{t+1} + eps_{i,t+1},   beta_{i,t} = Gamma' z_{i,t}.
Characteristics z instrument time-varying factor loadings; ALS alternates a
cross-section F-step and a pooled Gamma-step. We use the official `ipca` lib
(bkelly-lab), portfolio data type (characteristic-managed portfolios).

WHAT THIS IS: a risk / loadings model, NOT an alpha engine. This first run is an
IN-SAMPLE feasibility illustration -- Gamma and F are fit on the whole panel, so
R^2 and factor Sharpes are optimistic. Before any trading use we must re-estimate
rolling / expanding out-of-sample (predictOOS) and re-check the four gates in
AGENT.md sec.9. Latent factors here are priced-risk premia, not stock-selection alpha.

Usage:
    py ipca_run.py [--univ 3000] [--factors 4] [--chars size,mom,rev,bm,gp]
                   [--start 2000-01-01] [--end 2025-12-31]
Results -> output/ipca/ (local only, gitignored).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ipca import InstrumentedPCA

from factors import prepare
from factor_eval import forward_returns
from characteristics import all_chars, build_panel, standardize

OUT = Path(__file__).resolve().parent / "output" / "ipca"


def fit_ipca(complete, names, n_factors, max_iter=100):
    """Standardize -> build (X, y, indices) -> ALS fit. Returns model + labels."""
    z = standardize(complete, names).dropna(subset=["ret"]).reset_index(drop=True)
    permno_codes, _ = pd.factorize(z["permno"], sort=True)
    t_codes, t_uniq = pd.factorize(z["t"], sort=True)
    indices = np.column_stack([permno_codes, t_codes])
    X = z[names].to_numpy(dtype=float)
    y = z["ret"].to_numpy(dtype=float)

    model = InstrumentedPCA(n_factors=n_factors, intercept=False, max_iter=max_iter)
    model.fit(X=X, y=y, indices=indices, data_type="portfolio")
    return model, X, y, indices, pd.DatetimeIndex(t_uniq), z


def factor_stats(Factors, dates, n_factors):
    fdf = pd.DataFrame(Factors.T, index=dates,
                       columns=[f"F{k+1}" for k in range(n_factors)])
    ann = fdf.mean() * 12
    vol = fdf.std() * np.sqrt(12)
    sharpe = ann / vol
    stats = pd.DataFrame({"ann_return": ann, "ann_vol": vol, "sharpe": sharpe})
    return fdf, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--univ", type=int, default=3000)
    ap.add_argument("--factors", type=int, default=4)
    ap.add_argument("--chars", default="size,mom,rev,bm,gp")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--no-impute", action="store_true",
                    help="use complete-case (drop missing fundamentals) instead of "
                         "cross-sectional median imputation; biases to large/old firms")
    args = ap.parse_args()
    names = [c.strip() for c in args.chars.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] prepare top{args.univ} universe ...", flush=True)
    d = prepare(args.start, args.end, top_univ=args.univ)
    fwd = forward_returns(d)

    print("[2/5] build PIT characteristic panel ...", flush=True)
    chars = all_chars(d)
    missing = [c for c in names if c not in chars]
    if missing:
        raise SystemExit(f"unknown chars: {missing}; available {list(chars)}")
    panel, complete, nm, cov = build_panel(d, fwd, {k: chars[k] for k in names},
                                           impute_fund=not args.no_impute)
    mode = "complete-case" if args.no_impute else "median-impute(fund)"
    print(f"    {len(complete):,} usable stock-months ({mode}), "
          f"{complete['t'].nunique()} months, {complete['permno'].nunique()} stocks")
    print("    coverage:", {k: round(v, 3) for k, v in cov.items()})

    print(f"[3/5] IPCA fit (K={args.factors}, chars={nm}) ...", flush=True)
    model, X, y, indices, dates, z = fit_ipca(complete, nm, args.factors, args.max_iter)
    Gamma, Factors = model.get_factors()           # (L,K), (K,T)

    print("[4/5] evaluate (IN-SAMPLE) ...", flush=True)
    r2_panel = model.score(X=X, y=y, indices=indices, data_type="panel")
    r2_port = model.score(X=X, y=y, indices=indices, data_type="portfolio")
    # independent cross-check of the lib's panel R^2
    yhat = model.predict(X=X, indices=indices, data_type="panel")
    r2_manual = 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)

    fdf, fstats = factor_stats(Factors, dates, args.factors)
    gdf = pd.DataFrame(Gamma, index=nm, columns=fdf.columns)
    corr = fdf.corr()

    print("\n===== IPCA factor returns (monthly, in-sample) =====")
    print(fstats.round(3).to_string())
    print("\n===== Gamma: characteristic -> factor loading =====")
    print(gdf.round(3).to_string())
    print("\n===== factor correlation =====")
    print(corr.round(2).to_string())
    print(f"\nR^2 panel (individual returns) = {r2_panel:.4f}  "
          f"(manual check {r2_manual:.4f})")
    print(f"R^2 portfolio (char-managed)   = {r2_port:.4f}")
    print(f"n_obs={len(y):,}  n_months={len(dates)}  K={args.factors}  L={len(nm)}")

    print("[5/5] save outputs ...", flush=True)
    gdf.to_csv(OUT / "gamma.csv")
    fdf.to_csv(OUT / "factor_returns.csv")
    fstats.to_csv(OUT / "factor_stats.csv")
    corr.to_csv(OUT / "factor_corr.csv")
    pd.Series(cov, name="coverage").to_csv(OUT / "coverage.csv")
    z.to_parquet(OUT / "panel_standardized.parquet")
    with open(OUT / "summary.txt", "w", encoding="utf-8") as f:
        f.write(f"IPCA in-sample feasibility run\nchars={nm}\nK={args.factors}\n"
                f"univ=top{args.univ}\nmissing_handling={mode}\nn_obs={len(y)}\nn_months={len(dates)}\n"
                f"n_stocks={complete['permno'].nunique()}\n"
                f"r2_panel={r2_panel:.6f}\nr2_panel_manual={r2_manual:.6f}\n"
                f"r2_portfolio={r2_port:.6f}\n"
                f"date_range={dates.min():%Y-%m-%d}..{dates.max():%Y-%m-%d}\n")

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    cum = (1 + fdf).cumprod()
    for c in cum.columns:
        ax[0].plot(cum.index, cum[c], label=c)
    ax[0].set_yscale("log"); ax[0].legend(); ax[0].set_title("IPCA factor cumulative (log)")
    ic = fdf.cumsum()
    for c in ic.columns:
        ax[1].plot(ic.index, ic[c], label=c)
    ax[1].legend(); ax[1].set_title("IPCA factor cumulative simple return")
    fig.tight_layout(); fig.savefig(OUT / "factor_cumulative.png", dpi=110); plt.close(fig)
    print(f"    saved to {OUT}")


if __name__ == "__main__":
    main()
