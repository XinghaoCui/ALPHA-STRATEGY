"""Low-memory scoring diagnostics for saved H8/H9 capital ledgers.

Reads only monthly aggregates and the small FF6 factor file; never loads CRSP.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.stats.sandwich_covariance import cov_hac

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'new_data_alpha_20261208'
FF6_PATH = ROOT / 'DAta.updated' / 'Compustat' / 'raw' / 'ff_fivefactors.parquet'
RF_PATH = ROOT / 'Data' / 'ff_factors_daily.parquet'
FF6 = ['mktrf', 'smb', 'hml', 'rmw', 'cma', 'umd']
VARIANTS = [
    'base5', 'remove_small_cash', 'replace_small_ibes3', 'replace_small_ibes6',
    'replace_small_ibes6_size', 'replace_small_ibes6_guard',
    'replace_small_ibes6_confirm',
]


def factors_monthly() -> pd.DataFrame:
    d = pd.read_parquet(FF6_PATH, columns=['date', *FF6])
    d['date'] = pd.to_datetime(d.date)
    if d.date.isna().any() or d.date.duplicated().any():
        raise ValueError('FF6 daily dates are invalid or duplicated')
    f = d.set_index('date')[FF6].sort_index().astype('float64')
    if not np.isfinite(f.to_numpy()).all() or (f <= -1).any().any():
        raise ValueError('FF6 contains invalid daily returns')
    m = (1 + f).groupby(f.index.to_period('M')).prod(min_count=1) - 1
    # Keep a month key, not a timestamp: strategy CSV month ends can carry
    # 23:59:59.999999 while factor dates may be at midnight.
    m.index = pd.PeriodIndex(m.index, freq='M')
    if not m.index.is_unique or not m.index.is_monotonic_increasing:
        raise ValueError('FF6 monthly dates must be unique and increasing')
    return m


def rf_monthly() -> pd.Series:
    # Project-wide canonical RF source, kept separate from the FF6 vintage.
    d = pd.read_parquet(RF_PATH, columns=['date', 'rf'])
    d['date'] = pd.to_datetime(d.date)
    if d.date.isna().any() or d.date.duplicated().any():
        raise ValueError('canonical RF daily dates are invalid or duplicated')
    daily = d.set_index('date').rf.sort_index().astype('float64')
    if not np.isfinite(daily.to_numpy()).all() or (daily <= -1).any():
        raise ValueError('canonical RF contains invalid daily returns')
    m = (1 + daily).groupby(daily.index.to_period('M')).prod(min_count=1) - 1
    m.index = pd.PeriodIndex(m.index, freq='M')
    if not m.index.is_unique or not m.index.is_monotonic_increasing:
        raise ValueError('canonical RF monthly dates must be unique and increasing')
    return m.rename('rf')


def fit_ff6(y: pd.Series, x: pd.DataFrame) -> list[dict]:
    z = pd.concat([y.rename('y'), x], axis=1).dropna().sort_index()
    if len(z) != 130 or not z.index.is_unique:
        raise ValueError(f'FF6 sample must be 130 unique months, got {len(z)}')
    expected = pd.period_range(z.index.min(), z.index.max(), freq='M')
    if len(expected) != len(z):
        raise ValueError('FF6 sample has missing realization months')
    X = sm.add_constant(z[FF6].to_numpy(float), has_constant='add')
    fit = sm.OLS(z.y.to_numpy(float), X).fit()
    rows = []
    for lag in (3, 4, 5):
        cov = cov_hac(fit, nlags=lag, use_correction=False)
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
        t = fit.params / se
        n, k = X.shape
        e = fit.resid
        s = X.T @ (X * e[:, None] ** 2)
        for j in range(1, lag + 1):
            weight = 1 - j / (lag + 1)
            gamma = X[j:].T @ (X[:-j] * e[j:, None] * e[:-j, None])
            s += weight * (gamma + gamma.T)
        bread = np.linalg.pinv(X.T @ X)
        manual = bread @ s @ bread
        diff = float(np.max(np.abs(cov - manual)))
        if diff >= 1e-8:
            raise ArithmeticError(f'NW covariance cross-check failed at lag {lag}: {diff}')
        rows.append({
            'lag': lag, 'n': len(z), 'alpha_monthly': float(fit.params[0]),
            'alpha_annual_arith': float(fit.params[0] * 12),
            'alpha_annual_pct': float(fit.params[0] * 1200),
            'alpha_se_monthly': float(se[0]), 'alpha_t': float(t[0]),
            'alpha_p_normal': float(2 * norm.sf(abs(t[0]))),
            'r2': float(fit.rsquared), 'nw_manual_maxdiff': diff,
            **{f'beta_{c}': float(fit.params[j + 1]) for j, c in enumerate(FF6)},
            **{f'se_{c}': float(se[j + 1]) for j, c in enumerate(FF6)},
            **{f't_{c}': float(t[j + 1]) for j, c in enumerate(FF6)},
            **{f'p_normal_{c}': float(2 * norm.sf(abs(t[j + 1])))
               for j, c in enumerate(FF6)},
        })
    return rows


def main() -> None:
    h8 = pd.read_csv(OUT / 'h8_replacement_monthly.csv', parse_dates=['formation_date', 'realized_month'])
    h9 = pd.read_csv(OUT / 'h9_pb_monthly.csv', parse_dates=['formation_date', 'realized_month'])
    h9_only = h9.loc[h9.variant.isin(['replace_small_ibes6_size',
                                       'replace_small_ibes6_guard',
                                       'replace_small_ibes6_confirm'])]
    x = pd.concat([h8, h9_only], ignore_index=True)
    x = x.loc[x.variant.isin(VARIANTS)].copy()
    rows, nav_rows = [], []
    fac = factors_monthly()
    rf_ref = rf_monthly()
    net_by_variant = {}
    factor_by_variant = {}
    for name, g in x.groupby('variant', sort=False):
        g = g.sort_values('realized_month')
        if (len(g) != 130 or g.realized_month.duplicated().any()
                or not g.realized_month.is_monotonic_increasing):
            raise ValueError(f'{name}: expected 130 unique realized months')
        idx = pd.DatetimeIndex(g.realized_month)
        periods = idx.to_period('M')
        if (not periods.is_unique or not periods.is_monotonic_increasing
                or len(periods) != 130
                or not periods.equals(pd.period_range(periods.min(), periods.max(), freq='M'))):
            raise ValueError(f'{name}: expected 130 continuous, unique realization months')
        if not periods.isin(fac.index).all():
            raise ValueError(f'{name}: FF6 factor month missing')
        if not periods.isin(rf_ref.index).all():
            raise ValueError(f'{name}: canonical RF month missing')
        if name in ('base5', 'remove_small_cash', 'replace_small_ibes3', 'replace_small_ibes6'):
            source = h8.loc[h8.variant.eq(name)].sort_values('realized_month')
            current = h9.loc[h9.variant.eq(name)].sort_values('realized_month')
            source_periods = pd.DatetimeIndex(source.realized_month).to_period('M')
            current_periods = pd.DatetimeIndex(current.realized_month).to_period('M')
            if len(source) != 130 or len(current) != 130 or not source_periods.equals(current_periods):
                raise AssertionError(f'{name}: H8/H9 frozen realization months differ')
            for col in ('net', 'rf', 'mkt'):
                a = pd.to_numeric(source[col], errors='raise').to_numpy(float)
                b = pd.to_numeric(current[col], errors='raise').to_numpy(float)
                if not np.isfinite(a).all() or not np.isfinite(b).all() or not np.allclose(a, b, rtol=0.0, atol=1e-12):
                    err = float(np.max(np.abs(a - b))) if len(a) == len(b) else float('inf')
                    raise AssertionError(f'{name}: H8/H9 frozen {col} series differ (max abs diff={err})')
        r = pd.to_numeric(g.net, errors='raise').to_numpy(float)
        rf = pd.to_numeric(g.rf, errors='raise').to_numpy(float)
        market = pd.to_numeric(g.mkt, errors='raise').to_numpy(float)
        fac_g = fac.reindex(periods)
        if fac_g[FF6].isna().any().any():
            raise ValueError(f'{name}: missing FF6 factor values')
        if not (np.isfinite(r).all() and np.isfinite(rf).all()
                and np.isfinite(market).all() and np.isfinite(fac_g[FF6].to_numpy(float)).all()):
            raise ValueError(f'{name}: non-finite return or factor value')
        if (r <= -1).any() or (rf <= -1).any() or (market <= -1).any():
            raise ValueError(f'{name}: return <= -100% makes wealth index invalid')
        rf_diff = np.abs(rf - rf_ref.reindex(periods).to_numpy(float))
        if np.max(rf_diff) > 1e-8:
            raise AssertionError(f'{name}: strategy rf differs from canonical realized-month rf')
        dates = periods.to_timestamp(how='end').normalize()
        wealth = np.cumprod(1 + r)
        rf_wealth = np.cumprod(1 + rf)
        market_wealth = np.cumprod(1 + market)
        for i, date in enumerate(dates):
            nav_rows.append({'variant': name, 'realized_month': date,
                             'strategy_wealth': wealth[i], 'rf_wealth': rf_wealth[i],
                             'market_wealth': market_wealth[i],
                             'relative_wealth_vs_rf': wealth[i] / rf_wealth[i],
                             'relative_wealth_vs_market': wealth[i] / market_wealth[i]})
        net_by_variant[name] = pd.Series(r, index=periods)
        factor_by_variant[name] = fac_g[FF6]
        y = pd.Series(r - rf, index=periods)
        for row in fit_ff6(y, fac_g[FF6]):
            rows.append({'variant': name, 'benchmark': '',
                         'dependent_variable': 'total_net_minus_rf', **row})
    # Paired return-difference regressions isolate the new signal's incremental
    # alpha and style exposure. RF cancels in candidate-minus-baseline returns.
    for candidate in ('replace_small_ibes6_size', 'replace_small_ibes6_guard',
                      'replace_small_ibes6_confirm'):
        for benchmark in ('replace_small_ibes6', 'remove_small_cash'):
            delta = net_by_variant[candidate] - net_by_variant[benchmark]
            if not delta.index.equals(net_by_variant[benchmark].index):
                raise AssertionError(f'{candidate} vs {benchmark}: paired month keys differ')
            for row in fit_ff6(delta, factor_by_variant[candidate]):
                rows.append({'variant': candidate, 'benchmark': benchmark,
                             'dependent_variable': 'paired_total_net_difference', **row})
    pd.DataFrame(rows).to_csv(OUT / 'h9_ff6_regressions.csv', index=False)
    pd.DataFrame(nav_rows).to_csv(OUT / 'h9_cumulative_wealth.csv', index=False)


if __name__ == '__main__':
    main()
