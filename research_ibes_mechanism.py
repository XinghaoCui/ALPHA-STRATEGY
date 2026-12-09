"""Pre-registered IBES revision smoothing mechanism and style attribution.

Research diagnostics only: zero-cost long-short P&L net of proportional trading
cost, without cash carry, borrowing, or the five-leg capital ledger. Review this
code independently before running it. Large CRSP/IBES inputs run serially.
"""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd

from factor_eval import forward_returns_delayed
from factors import prepare
from research_ibes_alpha import build_ibes_monthly
from research_new_data_alpha import (
    OUT, START, END, TEST_START, _monthly_rows, _nw_t, _signal_matrix,
    _summary,
)

ROOT = Path(__file__).resolve().parent
FACTORS = ("mktrf", "smb", "hml", "umd")


def _forward_factors(d: object) -> pd.DataFrame:
    """Use the same next-close to next-close window as each stock label."""
    locations = [d.ret.index.get_loc(t) for t in d.rebal]
    out = []
    for k, t in enumerate(d.rebal[:-1]):
        start, stop = locations[k] + 2, locations[k + 1] + 2
        if stop > len(d.ret.index):
            continue
        daily = d.ff.iloc[start:stop][list(FACTORS)]
        if daily.empty or daily.isna().any().any():
            raise ValueError(f"missing or empty FF return window: {t}")
        row = {name: float(np.prod(1.0 + daily[name].to_numpy()) - 1.0)
               for name in FACTORS}
        out.append({"formation_date": t, **row})
    return pd.DataFrame(out).set_index("formation_date")


def _style_regression(rows: pd.DataFrame, factors: pd.DataFrame) -> dict:
    """Four-factor OLS with six-lag Bartlett covariance, descriptive only."""
    x = rows.set_index("formation_date")["net"].to_frame().join(factors, how="inner")
    if x.isna().any().any() or len(x) < 30:
        raise AssertionError("insufficient or missing factor attribution months")
    y = x.net.to_numpy(dtype=float)
    xx = np.column_stack([np.ones(len(x)), x[list(FACTORS)].to_numpy(dtype=float)])
    coeff = np.linalg.lstsq(xx, y, rcond=None)[0]
    residual = y - xx @ coeff
    bread = xx * residual[:, None]
    meat = bread.T @ bread
    for lag in range(1, min(6, len(x) - 1) + 1):
        cross = bread[lag:].T @ bread[:-lag]
        meat += (1.0 - lag / 7.0) * (cross + cross.T)
    inv = np.linalg.pinv(xx.T @ xx)
    cov = inv @ meat @ inv
    se = float(np.sqrt(max(cov[0, 0], 0)))
    return {"months": len(x), "ff4_alpha_ann": float(12 * coeff[0]),
            "ff4_alpha_t_NW6": float(coeff[0] / se) if se > 0 else np.nan,
            **{f"beta_{key}": float(coeff[i + 1]) for i, key in enumerate(FACTORS)}}


def run() -> None:
    d = prepare(start=START, end=END, top_univ=3000)
    fwd = forward_returns_delayed(d, execution_lag=1)
    base = pd.read_csv(ROOT / "results/fiveleg_improvement_20261201/p03_pb/p03_ledger_monthly.csv",
                       parse_dates=["formation_date"]).set_index("formation_date")["ls_net"]
    ibes = build_ibes_monthly(d.rebal)
    if ibes.empty or not (ibes.source_date < ibes.signal_month).all():
        raise AssertionError("no valid preceding-date IBES signals")
    raw = _signal_matrix(ibes, "revision_breadth", d.rebal, d.univ.columns)
    del ibes
    gc.collect()
    smooth = raw.rolling(window=3, min_periods=2).mean().where(raw.notna())
    original = _monthly_rows(d, fwd, raw, "revision_breadth", 1, "continuous")
    reference = pd.read_csv(OUT / "monthly_screen.csv", parse_dates=["formation_date"])
    reference = reference.loc[reference.signal.eq("revision_breadth")].reset_index(drop=True)
    if not np.array_equal(original.formation_date.to_numpy(dtype="datetime64[ns]"),
                          reference.formation_date.to_numpy(dtype="datetime64[ns]")):
        raise AssertionError("baseline formation dates differ from frozen initial screen")
    for key in ("gross", "cost", "net", "turnover", "ic", "n_long", "n_short"):
        if not np.allclose(original[key], reference[key], rtol=0, atol=1e-9, equal_nan=True):
            raise AssertionError(f"baseline {key} failed frozen monthly reproduction")
    del raw, reference
    gc.collect()
    variant = _monthly_rows(d, fwd, smooth, "revision_breadth_3m", 1, "continuous")
    ff = _forward_factors(d)
    del d, fwd, smooth
    gc.collect()
    output = pd.concat([original, variant], ignore_index=True)
    summaries = pd.DataFrame([_summary(r, period, base) for r in (original, variant)
                              for period in ("development", "test")])
    paired, style = [], []
    for period in ("development", "test"):
        left = original.set_index("formation_date")
        right = variant.set_index("formation_date")
        dates = left.index.intersection(right.index)
        dates = dates[dates < TEST_START] if period == "development" else dates[dates >= TEST_START]
        if not dates.isin(ff.index).all():
            raise AssertionError("FF factor and return month alignment mismatch")
        delta = right.loc[dates, "net"] - left.loc[dates, "net"]
        paired.append({"period": period, "months": len(dates),
                       "delta_net_ann": float(12 * delta.mean()),
                       "delta_net_NW_t6": _nw_t(delta),
                       "delta_cost_ann": float(12 * (right.loc[dates, "cost"]
                                                     - left.loc[dates, "cost"]).mean())})
        for rows in (original, variant):
            select = rows.loc[rows.formation_date.isin(dates)]
            style.append({"period": period, "signal": rows.signal.iloc[0],
                          **_style_regression(select, ff)})
    OUT.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUT / "ibes_mechanism_monthly.csv", index=False)
    summaries.to_csv(OUT / "ibes_mechanism_summary.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "ibes_mechanism_paired.csv", index=False)
    pd.DataFrame(style).to_csv(OUT / "ibes_mechanism_style.csv", index=False)
    print(summaries.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(pd.DataFrame(paired).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(pd.DataFrame(style).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    run()
