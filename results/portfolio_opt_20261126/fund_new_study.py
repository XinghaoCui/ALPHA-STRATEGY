"""Gross profits / assets and conservative asset growth in the flagship stock ledger."""
import argparse
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from data_loader import load_comp, merge_comp_crsp
from exp_combo_methods import LEGS
from exp_ff_exposure import realized_month
from growth_unlevered import cagr, interval
from holdings_ledger import combined_net
from sleeve_study import sharpe

NAMES = ("gross_profit_assets", "low_asset_growth")


def signals(panel, dates):
    panel = panel.reset_index(drop=True)
    stocks = panel.loc[panel.eligible & panel.formation_date.isin(dates),
                       ["formation_date", "info_date", "permno"]].copy()
    assert not stocks.duplicated(["formation_date", "permno"]).any()
    assert (stocks.info_date < stocks.formation_date).all()
    stocks["date"] = stocks.info_date
    annual = load_comp("a", columns=["gvkey", "datadate", "fyear", "sale", "cogs", "at"],
                       start="2011-01-01", float32=False).sort_values(["gvkey", "datadate"])
    assert not annual.duplicated(["gvkey", "datadate"]).any()
    g = annual.groupby("gvkey", observed=True)
    previous = g["at"].shift()
    consecutive = annual.fyear.sub(g["fyear"].shift()).eq(1)
    standard_year = annual.datadate.sub(g["datadate"].shift()).dt.days.between(300, 430)
    assets = annual["at"].where(annual["at"] > 0)
    annual[NAMES[0]] = (annual.sale - annual.cogs) / assets
    annual[NAMES[1]] = 1 - assets / previous.where((previous > 0) & consecutive & standard_year)
    merged = merge_comp_crsp(annual, stocks, freq="a")
    valid = merged.avail.notna()
    assert (merged.loc[valid, "avail"] <= merged.loc[valid, "info_date"]).all()
    assert (merged.loc[valid, "info_date"] < merged.loc[valid, "formation_date"]).all()
    signal = merged.set_index(["formation_date", "permno"])[list(NAMES)].replace([np.inf,-np.inf],np.nan)
    if not signal.index.is_unique or not signal.index.get_level_values(0).unique().equals(dates):
        raise ValueError("Unexpected security/date alignment")
    coverage = signal.groupby(level=0).count()
    coverage["eligible"] = signal.groupby(level=0).size()
    for name in NAMES:
        coverage[name + "_frac"] = coverage[name] / coverage.eligible
    coverage["both_observed"] = signal.notna().all(axis=1).groupby(level=0).sum()
    if coverage[list(NAMES)].min().min() < 50:
        raise ValueError("Insufficient coverage for deciles")
    return signal, coverage


def run(cache):
    from prices_factors import make_book
    with cache.open("rb") as stream:
        books = pickle.load(stream)[2]
    w = pd.read_csv(HERE/"alloc_weights.csv", parse_dates=["formation_date"])
    baseline = w[w.method.eq("iv36_6m")].set_index("formation_date")[LEGS]
    dates = baseline.index
    panel = pd.read_parquet(HERE/"prices_panel.parquet")
    panel["formation_date"] = pd.to_datetime(panel.formation_date)
    panel["info_date"] = pd.to_datetime(panel.info_date)
    signal, coverage = signals(panel, dates)
    for name in NAMES:
        books[name] = make_book(signal[name], panel)
        for t in dates:
            m = books[name][t]
            long = m.target.clip(lower=0).sum()
            short = -m.target.clip(upper=0).sum()
            if not (0 < long <= 1 + 1e-12 and 0 < short <= 1 + 1e-12):
                raise ValueError(f"Invalid filled exposures {name} at {t}")
            coverage.loc[t, name + "_long_filled"] = long
            coverage.loc[t, name + "_short_filled"] = short
            held = signal.loc[t, name].reindex(m.target.index)
            if held.isna().any():
                raise ValueError(f"Missing held signal {name} at {t}")
            if float(held[m.target > 0].min()) < float(held[m.target < 0].max()):
                raise ValueError(f"Decile direction error {name} at {t}")
    coverage.to_csv(HERE/"fund_new_coverage.csv")
    paths = pd.read_csv(HERE/"alloc_monthly.csv")
    paths["realized_month"] = pd.PeriodIndex(paths.realized_month, freq="M")
    series, stats = [], []
    mixes = {"flagship":(0.,0.), NAMES[0]:(.10,0.), NAMES[1]:(0.,.10), "both":(.05,.05)}
    for fee in (10,20):
        ref = paths[paths.method.eq("iv36_6m") & paths.fee_bp.eq(fee)].set_index("realized_month").net
        for mix, ws in mixes.items():
            weights = baseline * (1-sum(ws))
            for name, value in zip(NAMES,ws):
                if value:
                    weights[name] = value
            p = realized_month(combined_net(books, weights, cost=fee/10000, details=True))
            assert p.index.equals(ref.index) and len(p) == 131
            if not np.isfinite(p.to_numpy()).all():
                raise ValueError("Nonfinite strategy path")
            if mix == "flagship":
                np.testing.assert_allclose(p.net, ref, atol=1e-12, rtol=1e-10)
                base = p
            series.append(p.assign(mix=mix, fee_bp=fee, delta_net=p.net-base.net))
            for label, sub in [("all",p), ("through2020",p.loc[:"2020-12"]),
                               ("from2021",p.loc["2021-01":])]:
                a, b = sub.net.to_numpy(), base.net.loc[sub.index].to_numpy()
                lo, hi = interval(a,b)
                nav = np.r_[1.,np.cumprod(1+a)]
                stats.append(dict(mix=mix, fee_bp=fee, window=label, n=len(a), first=str(sub.index[0]),
                                  last=str(sub.index[-1]), cagr=cagr(a), delta_cagr=cagr(a)-cagr(b),
                                  ci_low=lo, ci_high=hi, sharpe=sharpe(a), delta_sharpe=sharpe(a)-sharpe(b),
                                  mdd=(nav/np.maximum.accumulate(nav)-1).min(), vol=a.std(ddof=1)*np.sqrt(12),
                                  mean_monthly_turnover=sub.turnover.mean(), annual_fees=12*sub.cost.mean()))
    pd.concat(series).rename_axis("realized_month").to_csv(HERE/"fund_new_monthly.csv")
    result = pd.DataFrame(stats)
    result.to_csv(HERE/"fund_new_stats.csv",index=False)
    print(result[result.window.eq("all")].to_string(index=False),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,required=True)
    run(parser.parse_args().cache)
