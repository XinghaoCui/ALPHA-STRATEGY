"""Production K9 window and OLS forecast diagnostics, no post-2014 returns."""
import gc
import hashlib
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import characteristics as ch
import data_loader as dl
from factors import prepare
from factor_eval import forward_returns_delayed
from ipca_kselect import fit_ipca, d_to_master
from ipca_portfolio import fm_ols_b, tangency_ls
from walkforward_protocol import return_realization_dates

END = '2014-12-31'
METHODS = ['frozen65', 'refit101', 'expanding', 'rolling60']


def need(ok, text):
    if not ok:
        raise ValueError(text)


def panel():
    d = prepare(end=END, top_univ=3000)
    known = return_realization_dates(d.rebal, d.close.index, lag=1)
    me = dl.crsp_monthend_me(end=END, decisions=d.rebal)

    def limited_me(decisions):
        need(d.rebal.equals(decisions), 'calendar')
        return me.copy()

    with patch.object(ch, 'crsp_monthend_me', limited_me), patch.object(
        ch, 'load_comp', lambda freq, columns: dl.load_comp(freq, columns, end=END)
    ):
        chars = ch.all_chars_ext(d)
    _, complete, names, _ = ch.build_panel(d, forward_returns_delayed(d), chars)
    z = ch.standardize(complete, names)
    z = z[z.t.map(known).notna()].copy()
    ix = pd.DatetimeIndex(sorted(z.t.unique()))
    need(ix.to_period('M').equals(pd.period_range('2001-07', '2014-10', freq='M')), 'coverage')
    need(len(names) == 18 and np.isfinite(z[names]).all().all() and not
         z.duplicated(['t', 'permno']).any(), 'instruments')
    return z, names, known.reindex(ix)


def slopes(z, names):
    rows = []
    for t, g in z.groupby('t'):
        x = g[names].to_numpy(float)
        y = g.ret.to_numpy(float)
        ok = np.isfinite(y)
        x = np.column_stack([np.ones(ok.sum()), x[ok]])
        need(ok.sum() >= 50 and np.linalg.matrix_rank(x) == 19, f'rank or count {t}')
        q, r = np.linalg.qr(x)
        coef = np.linalg.solve(r, q.T @ y[ok])[1:]
        np.testing.assert_allclose(coef, fm_ols_b(g, names), atol=1e-10, rtol=0)
        rows.append(dict(date=t, n=int(ok.sum()), condition=np.linalg.cond(x),
                         **dict(zip(names, coef))))
    return pd.DataFrame(rows).set_index('date')


def stability(first, val):
    def row(key, a, b):
        x, y = a.mean().values, b.mean().values
        return dict(comparison=key, n1=len(a), n2=len(b), opposite=int((x*y < 0).sum()),
                    cosine=x@y/(np.linalg.norm(x)*np.linalg.norm(y)))
    out = [row('halves', first.iloc[:32], first.iloc[32:]), row('train_vs_validation', first, val)]
    for year in first.index.year.unique():
        out.append(row(f'omit_{year}', first, first[first.index.year != year]))
    return pd.DataFrame(out)


def summarize(frame):
    x = frame[METHODS].to_numpy(float)
    need(len(x) == 58 and np.isfinite(x).all(), 'scores')
    delta = x - x[:, :1]
    result = pd.DataFrame(dict(ic=x.mean(0), positive=(x > 0).sum(0),
                               delta=delta.mean(0)), index=METHODS)
    for b in [12, 6]:
        rng = np.random.default_rng(20261215)
        starts = rng.integers(len(x), size=(10000, (len(x)+b-1)//b, 1))
        idx = (starts + np.arange(b)).reshape(10000, -1)[:, :len(x)] % len(x)
        for tag, arr in [('delta', delta), ('ic', x)]:
            result[[f'{tag}_lo{b}', f'{tag}_hi{b}']] = np.quantile(
                arr[idx].mean(axis=1), [.025, .975], axis=0).T
    return result


def main():
    out = HERE / 'out'
    need(not out.exists(), 'preserve prior results')
    print('Rebuilding the original L18 panel through 2014', flush=True)
    z, names, known = panel()
    gc.collect()
    s = slopes(z, names)
    s['known'] = known
    b = s[names]
    first = b.loc[:'2006-12'].loc[lambda x: known.loc[x.index] <= pd.Timestamp('2007-01-31')]
    val = b.loc['2007':'2009'].loc[lambda x: known.loc[x.index] <= pd.Timestamp('2010-01-29')]
    hist = b.loc[known <= pd.Timestamp('2010-01-29')]
    need((len(first), len(val), len(hist)) == (65, 35, 101), 'window lengths')
    print(stability(first, val).to_string(index=False), flush=True)
    train = z[z.t.isin(first.index)].dropna(subset=['ret']).reset_index(drop=True)
    frozen = fm_ols_b(train, names)
    np.testing.assert_allclose(first.mean(), frozen, atol=1e-10, rtol=0)
    _, gamma, _, cf, ds = fit_ipca(train, names, 9, 100)
    master = np.sort(z.permno.unique())
    positions = {p:i for i, p in enumerate(master)}
    D = pd.Series(d_to_master(ds, master, positions), index=master)
    path = ROOT / 'results/ipca_full_ols_holdings_20100101.csv'
    need(hashlib.sha256(path.read_bytes()).hexdigest() ==
         '57b8507ae8e36621766aa8ae3a03da1a82e625ec8d391a175dc551b0a6a125d2', 'archive hash')
    arc = pd.read_csv(path, parse_dates=['date'], usecols=['date','permno','target_weight'])
    arc = arc[arc.date < '2014-11-01'].set_index(['date','permno'], verify_integrity=True)
    rows = []
    for t, g in z[z.t >= '2010'].groupby('t'):
        jan = b.loc[str(t.year)].index[0]
        eligible = b.loc[known <= jan]
        need(jan.month == 1 and jan <= t and len(eligible) == 101 + 12*(t.year-2010), 'decision')
        coef = [frozen, hist.mean().values, eligible.mean().values, eligible.tail(60).mean().values]
        x = g[names].to_numpy(float)
        y = g.ret.to_numpy(float)
        ok = np.isfinite(y)
        p = g.permno
        w = tangency_ls(x @ frozen, x @ gamma, cf, D.loc[p].values)
        ref = arc.loc[t].target_weight
        need(len(ref) == len(p) and ref.index.isin(p).all(), 'membership')
        err = np.abs(w - ref.loc[p].values).max()
        missing = ~np.isfinite(ds.reindex(p).values)
        scores = [spearmanr(x[ok] @ c, y[ok]).statistic for c in coef]
        rows.append(dict(date=t, realized=known.loc[t], decision=jan,
                         last_available=known.loc[eligible.index].max(), months=len(eligible),
                         n=len(g), labels=int(ok.sum()), d_missing=missing.mean(),
                         gross_missing=np.abs(w[missing]).sum(), target_max_abs_error=err,
                         **dict(zip(METHODS, scores))))
    monthly = pd.DataFrame(rows).set_index('date')
    need(len(arc) == monthly.n.sum(), 'archive size')
    summary = summarize(monthly)
    print(monthly.target_max_abs_error.max(), flush=True)
    need(np.isfinite(monthly.target_max_abs_error).all() and
         monthly.target_max_abs_error.max() < 1e-8, 'K9 target reproduction')
    out.mkdir()
    for name, df in [('slopes', s), ('monthly', monthly), ('summary', summary),
                     ('stability', stability(first, val))]:
        df.to_csv(out / (name + '.csv'))
    print(summary.to_string(), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--test']:
        x = np.linspace(-0.02, .04, 58)
        m = pd.DataFrame({k:x + i*.001 for i,k in enumerate(METHODS)})
        stats = summarize(m)
        for key in ['delta_lo6', 'delta_hi6', 'delta_lo12', 'delta_hi12']:
            np.testing.assert_allclose(stats[key], np.arange(4)*.001, atol=1e-12)
        print('paired resampling OK')
    elif sys.argv[1:] == ['--audit']:
        main()
    else:
        raise SystemExit('choose --test or --audit')
