"""H9: pre-registered IBES6 size and Form 4 conditional replacements.

Reused development history. Run only after independent targeted review.
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIVE = ROOT / 'results' / 'fiveleg_improvement_20261201'
MARKET = ROOT / 'results' / 'market_outperformance_20261127'
OUT = ROOT / 'results' / 'new_data_alpha_20261208'
sys.path[:0] = [str(FIVE), str(MARKET)]

import b4_quality_core as b4
import c1_capital_efficient as c1
import p01_baseline as p01
import p03_capital_ledger as p03
from benchmark import ff_monthly
from factors import prepare
from holdings_ledger import target_book
from research_ibes_alpha import build_ibes_monthly
from research_ibes_fiveleg_ablation import ibes_target, paired_capital_bootstrap
from research_ibes_insider_h7 import annual_stats, size_tail_target, guard_target
from research_ibes_small_replacement_h8 import fixed_allocations
from research_insider_alpha import build_insider_monthly
from research_new_data_alpha import _signal_matrix

COST = .001
BEGIN, END = pd.Timestamp('2015-01-01'), pd.Timestamp('2025-10-31')
BASE = ('base5', 'remove_small_cash', 'replace_small_ibes3', 'replace_small_ibes6')
NEW = ('replace_small_ibes6_size', 'replace_small_ibes6_guard', 'replace_small_ibes6_confirm')


def confirm_target(signal: pd.Series, eligible: pd.Series,
                   buy: pd.Series, sell: pd.Series) -> pd.Series:
    """Tilt only the original IBES6 long names, preserve both dollar budgets."""
    w = ibes_target(signal, eligible)
    if w.empty:
        return w
    long = w.loc[w.gt(0)].copy()
    chosen = buy.reindex(long.index).fillna(0).gt(0) & sell.reindex(long.index).fillna(0).eq(0)
    long.loc[chosen] *= 2.0
    long /= long.sum()
    return pd.concat((long, w.loc[w.lt(0)]))


def _frozen_counts(counts: pd.DataFrame, label: str, file: str, signal: str) -> None:
    got = counts.loc[counts.signal.eq(label)].sort_values('formation_date')
    ref = pd.read_csv(OUT / file, parse_dates=['formation_date'])
    ref = ref.loc[ref.signal.eq(signal)].sort_values('formation_date')
    cols = ['n_long', 'n_short']
    if (len(got) != 190 or len(ref) != 190
            or not np.array_equal(got.formation_date.to_numpy(dtype='datetime64[ns]'),
                                  ref.formation_date.to_numpy(dtype='datetime64[ns]'))
            or not np.array_equal(got[cols].to_numpy(), ref[cols].to_numpy())):
        raise AssertionError(f'{label}: frozen signal counts changed')


def make_books(d) -> tuple[dict, pd.DataFrame]:
    source = build_ibes_monthly(d.rebal)
    if source.empty or not source.source_date.lt(source.signal_month).all():
        raise AssertionError('IBES snapshot not strictly before decision')
    raw = _signal_matrix(source, 'revision_breadth', d.rebal, d.univ.columns)
    del source
    gc.collect()
    signals = {3: raw.rolling(3, min_periods=2).mean().where(raw.notna()),
               6: raw.rolling(6, min_periods=3).mean().where(raw.notna())}
    del raw
    gc.collect()
    events, audit = build_insider_monthly(d.rebal, max_lag_days=30)
    if events.empty or not events.last_avail.lt(events.signal_month).all():
        raise AssertionError('insider availability gate failed')
    buy = _signal_matrix(events, 'buy_count', d.rebal, d.univ.columns).fillna(0)
    sell = _signal_matrix(events, 'sell_count', d.rebal, d.univ.columns).fillna(0)
    del events
    gc.collect()
    targets, count_rows = {}, []
    changes = []
    specs = {'ibes3': 3, 'ibes6': 6, 'ibes6_size': 6,
             'ibes6_guard': 6, 'ibes6_confirm': 6}
    for name, window in specs.items():
        books_target = {}
        for t in d.rebal[:-2]:
            eligible = d.univ.loc[t].astype(bool) & d.mcap.loc[t].gt(0)
            s = signals[window].loc[t]
            if name == 'ibes6_size':
                w = size_tail_target(s, eligible, d.mcap.loc[t])
            elif name == 'ibes6_guard':
                w = guard_target(s, eligible, buy.loc[t], sell.loc[t])
            elif name == 'ibes6_confirm':
                w = confirm_target(s, eligible, buy.loc[t], sell.loc[t])
            else:
                w = ibes_target(s, eligible)
            if (w.index.has_duplicates or not np.isfinite(w.to_numpy()).all()
                    or (not w.empty and (not np.isclose(w.clip(lower=0).sum(), 1)
                                             or not np.isclose(-w.clip(upper=0).sum(), 1)))):
                raise AssertionError(f'{name}/{t}: invalid long-short budget')
            books_target[t] = w
            count_rows.append({'formation_date': t, 'signal': name,
                               'n_long': int(w.gt(0).sum()), 'n_short': int(w.lt(0).sum())})
            if name == 'ibes6_guard':
                old = ibes_target(s, eligible)
                old_short = old.loc[old.lt(0)].index
                blocked = (buy.loc[t].reindex(old_short).fillna(0).gt(0)
                           & sell.loc[t].reindex(old_short).fillna(0).eq(0))
                changes.append({'formation_date': t, 'signal': name,
                                'affected_names': int(blocked.sum()),
                                'candidate_book_empty': bool(w.empty),
                                'buy_in_original_short': int(blocked.sum())})
            if name == 'ibes6_confirm':
                old = ibes_target(s, eligible)
                confirmed = (buy.loc[t].reindex(old.loc[old.gt(0)].index).fillna(0).gt(0)
                             & sell.loc[t].reindex(old.loc[old.gt(0)].index).fillna(0).eq(0))
                changes.append({'formation_date': t, 'signal': name,
                                'affected_names': int(confirmed.sum()),
                                'candidate_book_empty': bool(w.empty),
                                'buy_in_original_short': 0})
        targets[name] = books_target
    counts = pd.DataFrame(count_rows)
    _frozen_counts(counts, 'ibes3', 'ibes_mechanism_monthly.csv', 'revision_breadth_3m')
    _frozen_counts(counts, 'ibes6', 'h7_target_counts.csv', 'ibes6')
    del signals, buy, sell
    gc.collect()
    books = {}
    empty = pd.Series(dtype=float)
    for name, target in targets.items():
        book = target_book(d, lambda t, i, x=target: x.get(t, empty), d.rebal, COST,
                           execution_prices=d.close, execution_clock='next_close')
        if not all(m.execution_clock == 'next_close' for m in book.values()):
            raise AssertionError(f'{name}: execution clock changed')
        books[name] = book
        del book
        gc.collect()
    return books, counts, pd.DataFrame(changes), audit


def run() -> None:
    import exp_combo_methods as ecm

    print('[1/4] reconstruct frozen five-leg books', flush=True)
    _, _, all_books = ecm.build_legs(books=True)
    legs = {leg: all_books[leg] for leg in p01.LEGS}
    del all_books
    gc.collect()
    l5 = b4.leg_natural_frame(legs, p01.LEGS).loc[p01.LEG_START:].dropna()
    w5 = ecm.rolling_alloc(l5, 'iv', warmup=p01.WARMUP,
                           reest=p01.REEST, vol_win=36).loc[BEGIN:END]
    if len(w5) != 130 or w5.isna().any().any():
        raise AssertionError('invalid common 130 month window')
    weights = fixed_allocations(w5)
    for name in NEW:
        weights[name] = weights['replace_small_ibes6'].copy()
    del l5
    gc.collect()
    print('[2/4] one CRSP panel and PIT candidate targets', flush=True)
    d = prepare(start='2010-01-01', end='2025-12-31', top_univ=3000)
    candidates, counts, changes, audit = make_books(d)
    mcap, univ = d.mcap, d.univ
    del d
    gc.collect()
    for name in candidates:
        if not w5.index.isin(candidates[name]).all():
            raise AssertionError(f'{name}: missing book month')
    rf_m = p01.rf_monthly(p01.load_rf_daily())
    market, _ = ff_monthly()
    cfg = c1.load_cap_configs()['PB']
    old = pd.read_csv(OUT / 'h8_replacement_monthly.csv',
                      parse_dates=['formation_date', 'realized_month'])
    books_map = {'base5': 'ibes3', 'remove_small_cash': 'ibes3',
                 'replace_small_ibes3': 'ibes3', 'replace_small_ibes6': 'ibes6',
                 'replace_small_ibes6_size': 'ibes6_size',
                 'replace_small_ibes6_guard': 'ibes6_guard',
                 'replace_small_ibes6_confirm': 'ibes6_confirm'}
    monthly, recon = [], []
    print('[3/4] fixed budget and same-name PB ledgers', flush=True)
    for name, w in weights.items():
        key = books_map[name]
        use = {**legs, 'ibes': candidates[key]}
        exp, det = p03.exposure_from_books(use, w, cost=COST, return_details=True)
        if not exp.index.equals(w5.index):
            raise AssertionError(f'{name}: mismatched exposure months')
        mix = c1.measured_short_mix(use, w, mcap, univ, dates=exp.index)
        exp = c1.attach_measured_mix(exp, mix)
        led, check = p03.build_ledger(exp, rf_m, cfg)
        if (check['n_margin_violations'] or not led.index.equals(w5.index)
                or not np.allclose(det.net, led.ls_net, rtol=0, atol=1e-12)):
            raise AssertionError(f'{name}: PB stock/capital mismatch')
        if name in BASE:
            frozen = old.loc[old.variant.eq(name)].sort_values('formation_date')
            if (len(frozen) != 130
                    or not np.array_equal(frozen.formation_date.to_numpy(dtype='datetime64[ns]'),
                                          led.index.to_numpy(dtype='datetime64[ns]'))
                    or not np.array_equal(frozen.realized_month.to_numpy(dtype='datetime64[ns]'),
                                          led.realized_month.to_numpy(dtype='datetime64[ns]'))
                    or not np.allclose(frozen.net.to_numpy(), led.total_net.to_numpy(), rtol=0, atol=1e-10)
                    or not np.allclose(frozen.rf.to_numpy(), led.rf.to_numpy(), rtol=0, atol=1e-12)
                    or not np.allclose(frozen.trade_cost.to_numpy(), det['cost'].to_numpy(), rtol=0, atol=1e-12)
                    or not np.allclose(frozen.borrow_fee.to_numpy(), led.borrow_fee.to_numpy(), rtol=0, atol=1e-12)):
                raise AssertionError(f'{name}: H8 frozen ledger changed')
        cnt = counts.loc[counts.signal.eq(key)].set_index('formation_date')
        for t, row in led.iterrows():
            if row.realized_month not in market.index:
                raise AssertionError(f'{name}: missing realized market month')
            monthly.append({'formation_date': t, 'realized_month': row.realized_month,
                            'variant': name, 'net': row.total_net, 'rf': row.rf,
                            'mkt': market.loc[row.realized_month], 'ls_net': row.ls_net,
                            'turnover': det.loc[t, 'turnover'], 'trade_cost': det.loc[t, 'cost'],
                            'borrow_fee': row.borrow_fee, 'long_notional': row.long_notional,
                            'short_notional': row.short_notional,
                            'n_long': int(cnt.loc[t, 'n_long']) if name not in ('base5', 'remove_small_cash') else 0,
                            'n_short': int(cnt.loc[t, 'n_short']) if name not in ('base5', 'remove_small_cash') else 0,
                            'fallback_uniform': bool(mix.loc[t, 'fallback_uniform'])})
        recon.append({'variant': name, **check,
                      'fallback_months': int(mix.fallback_uniform.sum())})
        print(f'  {name}: {len(led)} months', flush=True)
        del use, exp, mix, led, det
        gc.collect()
    mon = pd.DataFrame(monthly)
    if (mon.duplicated(['formation_date', 'variant']).any()
            or mon.groupby('variant').size().to_dict() != dict.fromkeys((*BASE, *NEW), 130)):
        raise AssertionError('duplicate or incomplete H9 months')
    for name in BASE:
        a = mon.loc[mon.variant.eq(name)].sort_values('formation_date')
        b = old.loc[old.variant.eq(name)].sort_values('formation_date')
        if not np.array_equal(a[['n_long', 'n_short']].to_numpy(),
                              b[['n_long', 'n_short']].to_numpy()):
            raise AssertionError(f'{name}: H8 candidate trade counts changed')
    stats = annual_stats(mon, 'base5', capital=True)
    indexed = {n: g.set_index('formation_date').sort_index().rename(columns={'net': 'total_net'})
               for n, g in mon.groupby('variant')}
    boot = pd.DataFrame([{'variant': n, 'comparator': control,
                          **paired_capital_bootstrap(indexed[n], indexed[control])}
                         for n in NEW for control in ('replace_small_ibes6', 'remove_small_cash', 'base5')])
    yearly = []
    for name, g in indexed.items():
        for year, y in g.groupby(g.realized_month.dt.year):
            idx = y.index
            yearly.append({'variant': name, 'realized_year': int(year), 'months': len(y),
                           'active_sum_vs_base5': float((y.total_net-indexed['base5'].loc[idx, 'total_net']).sum()),
                           'active_sum_vs_ibes6': float((y.total_net-indexed['replace_small_ibes6'].loc[idx, 'total_net']).sum())})
    print('[4/4] save aggregate outputs', flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    mon.to_csv(OUT / 'h9_pb_monthly.csv', index=False)
    stats.to_csv(OUT / 'h9_pb_summary.csv', index=False)
    boot.to_csv(OUT / 'h9_pb_bootstrap.csv', index=False)
    pd.DataFrame(recon).to_csv(OUT / 'h9_pb_reconciliation.csv', index=False)
    pd.DataFrame(yearly).to_csv(OUT / 'h9_pb_yearly.csv', index=False)
    counts.to_csv(OUT / 'h9_target_counts.csv', index=False)
    changes.to_csv(OUT / 'h9_event_effect_counts.csv', index=False)
    pd.DataFrame([{'metric': k, 'value': str(v)} for k,v in audit.items()]).to_csv(OUT / 'h9_insider_audit.csv', index=False)
    print(stats.loc[stats.period.eq('all'), ['variant', 'net_cagr', 'sharpe_rf', 'active_ann', 'mdd']].to_string(index=False), flush=True)
    print(boot.to_string(index=False), flush=True)


if __name__ == '__main__':
    run()
