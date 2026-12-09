"""H7 frozen IBES/Form4 signal constructions, one CRSP load, PB and index ledgers.

Research history is reused; no candidate is independently OOS. Run after review.
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIVE = ROOT / "results" / "fiveleg_improvement_20261201"
MARKET = ROOT / "results" / "market_outperformance_20261127"
OUT = ROOT / "results" / "new_data_alpha_20261208"
sys.path[:0] = [str(FIVE), str(MARKET)]

import b4_quality_core as b4
import c1_capital_efficient as c1
import p01_baseline as p01
import p03_capital_ledger as p03
from benchmark import ff_monthly, long_only_ledger
from factor_fundamentals_ext import load_industry_map
from factors import prepare
from holdings_ledger import target_book
from index_enhance import tilt_weights, within_group_z
from research_ibes_alpha import build_ibes_monthly
from research_ibes_fiveleg_ablation import ibes_target, max_drawdown, paired_capital_bootstrap
from research_insider_alpha import build_insider_monthly
from research_insider_fiveleg_controls import event_target
from research_new_data_alpha import _nw_t, _signal_matrix

COST = 0.001
FIVE_LEGS = tuple(p01.LEGS)
BEGIN, END = pd.Timestamp('2015-01-01'), pd.Timestamp('2025-10-31')
STRESS = ('ibes3_10', 'ibes6_10', 'ibes_size_10', 'ibes_guard_10',
          'purebuy_10', 'buyvssell_10')


def stock_month(d, series: pd.DataFrame, fn, label: str) -> tuple[dict, pd.DataFrame]:
    targets, rows = {}, []
    for t in d.rebal[:-2]:
        eligible = d.univ.loc[t].astype(bool) & d.mcap.loc[t].gt(0)
        target = fn(t, eligible)
        if target.index.has_duplicates or not np.isfinite(target.to_numpy()).all():
            raise AssertionError(f'{label}/{t}: invalid targets')
        targets[t] = target
        rows.append({'formation_date': t, 'signal': label,
                     'n_long': int(target.gt(0).sum()),
                     'n_short': int(target.lt(0).sum()),
                     'long_sum': float(target.clip(lower=0).sum()),
                     'short_sum': float(-target.clip(upper=0).sum())})
    return targets, pd.DataFrame(rows)


def size_tail_target(signal: pd.Series, eligible: pd.Series, caps: pd.Series) -> pd.Series:
    ids = eligible.index[eligible]
    if len(ids) < 500:
        return pd.Series(dtype=float)
    grp = pd.qcut(caps.reindex(ids).rank(method='first'), 5, labels=False)
    pos, neg = {}, {}
    n = 0
    for k in range(5):
        sub = signal.reindex(ids[grp.eq(k)]).dropna()
        if len(sub) < 100 or sub.nunique() < 5:
            continue
        lo, hi = sub.quantile([.2, .8])
        high, low = sub.index[sub.gt(hi)], sub.index[sub.lt(lo)]
        if len(high) < 20 or len(low) < 20:
            continue
        n += 1
        pos.update({stock: 1.0 / len(high) for stock in high})
        neg.update({stock: -1.0 / len(low) for stock in low})
    if n < 3:
        return pd.Series(dtype=float)
    return pd.concat((pd.Series(pos) / n, pd.Series(neg) / n))


def guard_target(signal: pd.Series, eligible: pd.Series,
                 buy: pd.Series, sell: pd.Series) -> pd.Series:
    w = ibes_target(signal, eligible)
    if w.empty:
        return w
    long = w[w > 0]
    short = w[w < 0]
    blocked = buy.reindex(short.index).fillna(0).gt(0) & sell.reindex(short.index).fillna(0).eq(0)
    short = short.loc[~blocked]
    if len(short) < 20:
        return pd.Series(dtype=float)
    short = short / (-short.sum())
    return pd.concat((long, short))


def matched_buy_sell(ids: pd.Index, caps: pd.Series, buy: pd.Series,
                     sell: pd.Series) -> pd.Series:
    b = buy.reindex(ids).fillna(0)
    s = sell.reindex(ids).fillna(0)
    active, control = b.gt(0) & s.eq(0), s.gt(0) & b.eq(0)
    na, nc = int(active.sum()), int(control.sum())
    if na < 15 or nc < 15:
        return pd.Series(dtype=float)
    bins = pd.qcut(caps.reindex(ids).rank(method='first'), 5, labels=False)
    aa, cc = {}, {}
    for k in range(5):
        a_ids, c_ids = ids[bins.eq(k) & active], ids[bins.eq(k) & control]
        if len(a_ids) and len(c_ids) >= 10:
            aa.update({stock: 1.0 / na for stock in a_ids})
            cc.update({stock: len(a_ids) / na / len(c_ids) for stock in c_ids})
    if not aa or sum(aa.values()) < .8 or sum(cc.values()) < .8:
        return pd.Series(dtype=float)
    a, c = pd.Series(aa, dtype=float), pd.Series(cc, dtype=float)
    return pd.concat((a / a.sum(), -c / c.sum()))


def annual_stats(monthly: pd.DataFrame, baseline: str, *, capital: bool) -> pd.DataFrame:
    out = []
    for period, frame in (('all', monthly),
                          ('early', monthly.loc[monthly.formation_date.lt('2020-01-01')]),
                          ('late', monthly.loc[monthly.formation_date.ge('2020-01-01')])):
        base = frame.loc[frame.variant.eq(baseline)].set_index('formation_date').sort_index()
        for name, g in frame.groupby('variant', sort=False):
            x = g.set_index('formation_date').sort_index().reindex(base.index)
            if len(x) != len(base) or x.net.isna().any() or not x.rf.equals(base.rf) or not x.mkt.equals(base.mkt):
                raise AssertionError(f'{period}/{name}: unaligned capital months')
            r, rf, m = (x[c].to_numpy(dtype=float) for c in ('net', 'rf', 'mkt'))
            delta = x.net - base.net
            vol = delta.std(ddof=1)
            beta = float(np.cov(r-rf,m-rf,ddof=1)[0,1]/np.var(m-rf,ddof=1))
            # This is an ex-post attribution diagnostic. It is not an executable
            # market strategy and is never used to choose a weight or trade.
            same_beta = rf + beta*(m-rf)
            same_beta_cagr = float(np.prod(1+same_beta)**(12/len(r))-1)
            out.append({'period': period, 'variant': name, 'months': len(r),
                        'net_cagr': float(np.prod(1+r)**(12/len(r))-1),
                        'rf_cagr': float(np.prod(1+rf)**(12/len(r))-1),
                        'market_cagr': float(np.prod(1+m)**(12/len(r))-1),
                        'sharpe_rf': float(np.sqrt(12)*(r-rf).mean()/(r-rf).std(ddof=1)),
                        'excess_ann': float(12*(r-rf).mean()),
                        'active_ann': float(12*delta.mean()),
                        'active_NW6_t': _nw_t(delta),
                        'active_IR': float(np.sqrt(12)*delta.mean()/vol) if vol > 0 else np.nan,
                        'market_beta_excess': beta,
                        'same_beta_market_cagr_expost': same_beta_cagr if not capital else np.nan,
                        'cagr_gap_same_beta_expost': float(np.prod(1+r)**(12/len(r))-1)-same_beta_cagr if not capital else np.nan,
                        'mdd': max_drawdown(r),
                        'turnover': float(x.turnover.mean()),
                        'trade_cost': float(x.trade_cost.mean()) if capital else np.nan,
                        'borrow_fee': float(x.borrow_fee.mean()) if capital else np.nan,
                        'trade_cost_proxy': float(x.trade_cost_proxy.mean()) if not capital else np.nan,
                        'candidate_ls_trade_months': int((x.n_long.gt(0) & x.n_short.gt(0)).sum()) if capital else np.nan})
    return pd.DataFrame(out)


def run(shared=None) -> None:
    import exp_combo_methods as ecm

    print('[1/5] reconstruct frozen legs', flush=True)
    if shared is None:
        legs, candidates, all_books = ecm.build_legs(books=True)
        books = {leg: all_books[leg] for leg in FIVE_LEGS}
        del legs, candidates, all_books
        gc.collect()
    else:
        books = {leg: shared['books'][leg] for leg in FIVE_LEGS}
    if shared is not None and 'w5' in shared:
        w5 = shared['w5']
    else:
        l5 = b4.leg_natural_frame(books, FIVE_LEGS).loc[p01.LEG_START:].dropna()
        w5 = ecm.rolling_alloc(l5, 'iv', warmup=p01.WARMUP, reest=p01.REEST, vol_win=36)
        w5 = w5.loc[(w5.index >= BEGIN) & (w5.index <= END)]
        del l5
        gc.collect()
    if len(w5) != 130 or w5.isna().any().any():
        raise AssertionError('invalid five-leg common window')
    d = (prepare(start='2010-01-01', end='2025-12-31', top_univ=3000)
         if shared is None else shared['data'])
    rf_m = p01.rf_monthly(p01.load_rf_daily())
    market, rf_ff = ff_monthly()
    cfg = c1.load_cap_configs()['PB']
    print('[2/5] construct IBES/Form4 at decision dates', flush=True)
    source = build_ibes_monthly(d.rebal)
    if source.empty or not source.source_date.lt(source.signal_month).all():
        raise AssertionError('IBES future or missing source dates')
    raw = _signal_matrix(source, 'revision_breadth', d.rebal, d.univ.columns)
    count = _signal_matrix(source, 'analyst_count', d.rebal, d.univ.columns)
    del source
    gc.collect()
    smooth3 = raw.rolling(3, min_periods=2).mean().where(raw.notna())
    smooth2 = raw.rolling(2, min_periods=2).mean().where(raw.notna())
    smooth6 = raw.rolling(6, min_periods=3).mean().where(raw.notna())
    confidence = smooth3 * (count / 5).clip(lower=0, upper=1)
    del raw, count
    gc.collect()
    source1 = build_ibes_monthly(d.rebal, max_link_score=1)
    if source1.empty or not source1.source_date.lt(source1.signal_month).all():
        raise AssertionError('IBES score1 availability')
    raw1 = _signal_matrix(source1, 'revision_breadth', d.rebal, d.univ.columns)
    smooth1 = raw1.rolling(3, min_periods=2).mean().where(raw1.notna())
    del source1, raw1
    gc.collect()
    insiders, audit = build_insider_monthly(d.rebal, max_lag_days=30)
    if insiders.empty or not insiders.last_avail.lt(insiders.signal_month).all():
        raise AssertionError('insider availability')
    buy = _signal_matrix(insiders, 'buy_count', d.rebal, d.univ.columns).fillna(0)
    sell = _signal_matrix(insiders, 'sell_count', d.rebal, d.univ.columns).fillna(0)
    buyer = _signal_matrix(insiders, 'buyer_count', d.rebal, d.univ.columns).fillna(0)
    exec_buy = _signal_matrix(insiders, 'exec_buy_count', d.rebal, d.univ.columns).fillna(0)
    notional = _signal_matrix(insiders, 'buy_notional', d.rebal, d.univ.columns).fillna(0)
    del insiders
    gc.collect()
    # Keep current-month availability mandatory for all insider persistence paths.
    pure = buy.gt(0) & sell.eq(0)
    persistent = pure & buyer.rolling(3, min_periods=1).sum().ge(2)
    magnitude = notional / (d.mcap.loc[d.rebal].replace(0, np.nan) * 1e6)
    magnitude = magnitude.where(pure & d.univ & np.isfinite(magnitude))
    size_q = magnitude.quantile(.75, axis=1)
    large_buy = magnitude.gt(size_q, axis=0)
    del notional, magnitude
    gc.collect()
    signal_mats = {'ibes3': smooth3, 'ibes2': smooth2, 'ibes6': smooth6,
                   'ibes_conf': confidence, 'ibes_score1': smooth1}
    hold_targets, count_rows = {}, []
    for key, mat in signal_mats.items():
        tgs, counts = stock_month(d, mat,
                                  lambda t, e, z=mat: ibes_target(z.loc[t], e), key)
        hold_targets[key] = tgs
        count_rows.append(counts)
    tgs, counts = stock_month(d, smooth3,
                              lambda t, e: size_tail_target(smooth3.loc[t], e, d.mcap.loc[t]),
                              'ibes_size')
    hold_targets['ibes_size'] = tgs
    count_rows.append(counts)
    tgs, counts = stock_month(d, smooth3,
                              lambda t, e: guard_target(smooth3.loc[t], e, buy.loc[t], sell.loc[t]),
                              'ibes_guard')
    hold_targets['ibes_guard'] = tgs
    count_rows.append(counts)
    old = pd.read_csv(OUT / 'ibes_mechanism_monthly.csv', parse_dates=['formation_date'])
    old = old.loc[old.signal.eq('revision_breadth_3m')]
    z = count_rows[0]
    if (len(z) != 190 or len(old) != 190
            or not np.array_equal(z.formation_date.to_numpy(dtype='datetime64[ns]'),
                                  old.formation_date.to_numpy(dtype='datetime64[ns]'))
            or not np.array_equal(z[['n_long','n_short']].to_numpy(),
                                  old[['n_long','n_short']].to_numpy())):
        raise AssertionError('IBES original target count regression')
    del old
    gc.collect()
    for key, active in (('purebuy', pure),
                        ('cluster3', buyer.ge(3) & sell.eq(0)),
                        ('persistent', persistent),
                        ('large_buy', large_buy),
                        ('exec_clean', exec_buy.gt(0) & sell.eq(0))):
        def matched(t, eligible, a=active):
            ids = eligible.index[eligible]
            return event_target(ids, d.mcap.loc[t], buy.loc[t], sell.loc[t],
                                a.loc[t].astype(int), 1, 1)[0]
        tgs, counts = stock_month(d, active, matched, key)
        hold_targets[key] = tgs
        count_rows.append(counts)
    tgs, counts = stock_month(d, buy,
                              lambda t,e: matched_buy_sell(e.index[e], d.mcap.loc[t], buy.loc[t], sell.loc[t]),
                              'buyvssell')
    hold_targets['buyvssell'] = tgs
    count_rows.append(counts)
    # Before expensive books, enforce all target weights and existing candidate counts.
    frozen = pd.read_csv(OUT / 'insider_h6_counts.csv', parse_dates=['formation_date'])
    frozen = frozen.loc[(frozen.lag.eq(30)) & frozen.feature.eq('buy_count')]
    old_target, _ = stock_month(d, buy,
                                lambda t,e: event_target(e.index[e], d.mcap.loc[t], buy.loc[t],
                                                         sell.loc[t], buy.loc[t], 1, 1)[0], 'old_buy')
    got = pd.DataFrame([{'formation_date': t, 'n_long': int(w.gt(0).sum()),
                         'n_short': int(w.lt(0).sum())} for t,w in old_target.items()])
    if (len(got) != 190 or len(frozen) != 190
            or not np.array_equal(got.formation_date.to_numpy(dtype='datetime64[ns]'),
                                  frozen.formation_date.to_numpy(dtype='datetime64[ns]'))
            or not np.array_equal(got[['n_long','n_short']].to_numpy(),
                                  frozen[['n_long','n_short']].to_numpy())):
        raise AssertionError('Form4 original buy count regression')
    hold_targets['old_buy'] = old_target
    count_rows.append(stock_month(d, buy, lambda t,e: old_target[t], 'old_buy')[1])
    del frozen, got
    gc.collect()
    frozen_h5 = pd.read_csv(OUT / 'ibes_fiveleg_monthly.csv', parse_dates=['formation_date','realized_month'])
    frozen_h6 = pd.read_csv(OUT / 'insider_h6_monthly.csv', parse_dates=['formation_date','realized_month'])
    month_rows, recon = [], []
    retained = {}

    def evaluate(name: str, insider_key: str | None, weights: pd.DataFrame, target_count: pd.DataFrame | None) -> None:
        use = books if insider_key is None else {**books, 'new': retained[insider_key]}
        exp, det = p03.exposure_from_books(use, weights, cost=COST, return_details=True)
        if not exp.index.equals(w5.index):
            raise AssertionError(f'{name}: missing months')
        mix = c1.measured_short_mix(use, weights, d.mcap, d.univ, dates=exp.index)
        exp = c1.attach_measured_mix(exp, mix)
        ledger, check = p03.build_ledger(exp, rf_m, cfg)
        if check['n_margin_violations'] or not ledger.index.equals(w5.index):
            raise AssertionError(f'{name}: invalid PB ledger')
        if not np.allclose(det.net, ledger.ls_net, rtol=0, atol=1e-12):
            raise AssertionError(f'{name}: inconsistent stock ledger')
        cnt = target_count.set_index('formation_date') if target_count is not None else None
        for t, row in ledger.iterrows():
            realized = row.realized_month
            if realized not in market.index:
                raise AssertionError('missing market realization month')
            month_rows.append({'formation_date': t, 'realized_month': realized,
                               'variant': name, 'net': row.total_net, 'rf': row.rf,
                               'mkt': market.loc[realized], 'ls_net': row.ls_net,
                               'turnover': det.loc[t,'turnover'], 'trade_cost': det.loc[t,'cost'],
                               'borrow_fee': row.borrow_fee,
                               'n_long': int(cnt.loc[t,'n_long']) if cnt is not None else 0,
                               'n_short': int(cnt.loc[t,'n_short']) if cnt is not None else 0,
                               'long_notional': row.long_notional, 'short_notional': row.short_notional})
        recon.append({'variant': name, **check, 'fallback_months': int(mix.fallback_uniform.sum())})
        del exp, mix, ledger, det
        gc.collect()
        print(f'  {name}: 130 months', flush=True)

    print('[3/5] PB ledger one candidate at a time', flush=True)
    wbase = w5.assign(new=0.0)
    evaluate('base5', None, wbase, None)
    cash = w5.mul(.9).assign(new=0.0)
    evaluate('cash10', None, cash, None)
    desc = [('ibes3', 'ibes3_10'), ('ibes2', 'ibes2_10'),
            ('ibes6', 'ibes6_10'), ('ibes_conf', 'ibes_conf_10'),
            ('ibes_size', 'ibes_size_10'), ('ibes_score1', 'ibes_score1_10'),
            ('ibes_guard', 'ibes_guard_10'), ('old_buy', 'old_buy_10'),
            ('purebuy', 'purebuy_10'), ('cluster3', 'cluster3_10'),
            ('persistent', 'persistent_10'), ('large_buy', 'large_buy_10'),
            ('buyvssell', 'buyvssell_10'), ('exec_clean', 'exec_clean_10')]
    counts_by_signal = {x.signal.iloc[0]:x for x in count_rows}
    for key, name in desc:
        targets = hold_targets.pop(key)
        empty = pd.Series(dtype=float)
        book = target_book(d, lambda t,i: targets.get(t, empty), d.rebal, COST,
                           execution_prices=d.close, execution_clock='next_close')
        if not w5.index.isin(book).all() or not all(m.execution_clock == 'next_close' for m in book.values()):
            raise AssertionError(f'{name}: missing next-close book')
        retained[key] = book
        w = w5.mul(.9).assign(new=.1)
        evaluate(name, key, w, counts_by_signal[key])
        if key in ('ibes3','purebuy'):
            evaluate(f'{key}_05',key,w5.mul(.95).assign(new=.05),counts_by_signal[key])
        if key == 'ibes3':
            retained['ibes3'] = book
            # No other candidate can affect these fixed 5/5 allocations.
        if key == 'purebuy':
            retained['purebuy'] = book
            use = {**books, 'new': retained['ibes3'], 'second':book}
            w2 = w5.mul(.9).assign(new=.05, second=.05)
            exp, det = p03.exposure_from_books(use, w2, cost=COST, return_details=True)
            mix = c1.measured_short_mix(use, w2, d.mcap, d.univ, dates=exp.index)
            exp = c1.attach_measured_mix(exp, mix)
            ledger, check = p03.build_ledger(exp, rf_m, cfg)
            if check['n_margin_violations'] or not ledger.index.equals(w5.index):
                raise AssertionError('blend PB ledger invalid')
            if not np.allclose(det.net, ledger.ls_net, rtol=0, atol=1e-12):
                raise AssertionError('blend stock ledger mismatch')
            blend_counts = (counts_by_signal['ibes3'].set_index('formation_date')[['n_long','n_short']]
                            + counts_by_signal['purebuy'].set_index('formation_date')[['n_long','n_short']])
            for t, row in ledger.iterrows():
                month_rows.append({'formation_date':t,'realized_month':row.realized_month,
                                   'variant':'blend_ibes_buy_05_05','net':row.total_net,'rf':row.rf,
                                   'mkt':market.loc[row.realized_month],'ls_net':row.ls_net,
                                   'turnover':det.loc[t,'turnover'],'trade_cost':det.loc[t,'cost'],
                                   'borrow_fee':row.borrow_fee,
                                   'n_long':int(blend_counts.loc[t,'n_long']),
                                   'n_short':int(blend_counts.loc[t,'n_short']),
                                   'long_notional':row.long_notional,'short_notional':row.short_notional})
            recon.append({'variant':'blend_ibes_buy_05_05',**check,
                          'fallback_months':int(mix.fallback_uniform.sum())})
            del exp,mix,ledger,det
            gc.collect()
            print('  blend_ibes_buy_05_05: 130 months',flush=True)
        if key not in ('ibes3','purebuy'):
            del retained[key]
        del targets
        gc.collect()
    del retained, books, hold_targets
    gc.collect()
    mon = pd.DataFrame(month_rows)
    if mon.duplicated(['formation_date','variant']).any() or mon.groupby('variant').size().nunique() != 1:
        raise AssertionError('duplicate or incomplete PB months')
    for label, frozen_months in (('base5',frozen_h5),('cash10',frozen_h5),
                                  ('ibes3_10',frozen_h5),('old_buy_10',frozen_h6)):
        name = ('full6_10' if label=='ibes3_10' else 'ins_buy30_10' if label=='old_buy_10' else label)
        a = mon.loc[mon.variant.eq(label)].sort_values('formation_date')
        b = frozen_months.loc[frozen_months.variant.eq(name)].sort_values('formation_date')
        if len(a)!=130 or len(b)!=130 or not np.array_equal(a.formation_date.to_numpy(dtype='datetime64[ns]'),b.formation_date.to_numpy(dtype='datetime64[ns]')) or not np.array_equal(a.realized_month.to_numpy(dtype='datetime64[ns]'),b.realized_month.to_numpy(dtype='datetime64[ns]')) or not np.allclose(a.net,b.total_net,rtol=0,atol=1e-10):
            raise AssertionError(f'{label}: frozen PB regression failed')
    stats = annual_stats(mon, 'base5', capital=True)
    indexed = {name:g.set_index('formation_date').sort_index().rename(columns={'net':'total_net'})
               for name,g in mon.groupby('variant')}
    boot=[]
    for name in indexed:
        if name in ('base5','cash10'):
            continue
        for control in ('base5','cash10'):
            boot.append({'variant':name,'comparator':control,
                         **paired_capital_bootstrap(indexed[name],indexed[control])})
    stressed = mon.loc[mon.variant.isin(STRESS)].copy()
    stressed['net20_diag'] = stressed.net - .002*stressed.turnover
    stressed['stress_cost_extra'] = .002*stressed.turnover
    # Full-investment branch shares one CRSP panel; no simultaneous large process.
    print('[4/5] fully invested index controls', flush=True)
    industry = load_industry_map(d.close.columns, d.rebal)
    mc = (d.mcap.loc[d.rebal].where(d.univ,0.0).clip(lower=0)
          .fillna(0.0).astype('float64'))
    b = mc.div(mc.sum(axis=1), axis=0)
    if b.isna().any().any() or not np.allclose(b.sum(axis=1),1.0):
        raise AssertionError('invalid index benchmark weights')
    lo_rows=[]
    lo_spec = [('benchmark',None,0.0),('ibes3',smooth3,.5),('ibes6',smooth6,.5),
               ('ins_pure_025',pure.astype(float),.25),
               ('ins_pure_05',pure.astype(float),.5)]
    z_ibes = within_group_z(smooth3.where(d.univ), industry,d.mcap,d.univ)
    z_pure = within_group_z(pure.astype(float).where(d.univ),industry,d.mcap,d.univ)
    lo_spec.append(('blend_ibes_ins_05',.75*z_ibes.fillna(0)+.25*z_pure.fillna(0),.5))
    old_lo = pd.read_csv(OUT/'ibes_application_monthly.csv',parse_dates=['formation_date','realized_month'])
    for name, signal, lam in lo_spec:
        z = (pd.DataFrame(np.nan,index=b.index,columns=b.columns) if signal is None else
             within_group_z(signal.where(d.univ),industry,d.mcap,d.univ)) if name!='blend_ibes_ins_05' else signal
        weights = tilt_weights(b,z,lam)
        if name=='benchmark' and not np.allclose(weights.to_numpy(),b.to_numpy(),rtol=0,atol=1e-12):
            raise AssertionError('zero-active index target differs')
        ledger = long_only_ledger(weights,d.ret,d.rebal,COST,execution_lag=1).loc[d.rebal[:-2]]
        if len(ledger)!=190:
            raise AssertionError('incomplete index book')
        for t,row in ledger.iterrows():
            if not BEGIN <= t <= END:
                continue
            realized=(t.to_period('M')+1).to_timestamp(how='end')
            if realized not in market.index or realized not in rf_ff.index:
                raise AssertionError('index missing rf/market month')
            lo_rows.append({'formation_date':t,'realized_month':realized,'variant':name,
                            'net':row.net,'rf':rf_ff.loc[realized], 'mkt':market.loc[realized],
                            'turnover':row.turnover,'trade_cost_proxy':COST*2*row.turnover,
                            'borrow_fee':0.0,'n_long':0,'n_short':0,'n_bridge':int(row.n_bridge)})
        del z, weights, ledger
        gc.collect()
        print(f'  index {name}: 130 months', flush=True)
    lo = pd.DataFrame(lo_rows)
    if lo.duplicated(['formation_date','variant']).any() or lo.groupby('variant').size().nunique()!=1:
        raise AssertionError('duplicate or incomplete index months')
    for label,ref in (('benchmark','benchmark'),('ibes3','revision_3m')):
        a=lo.loc[lo.variant.eq(label)].sort_values('formation_date')
        o=old_lo.loc[old_lo.variant.eq(ref)&old_lo.formation_date.between(BEGIN,END)].sort_values('formation_date')
        if len(a)!=130 or len(o)!=130 or not np.array_equal(a.formation_date.to_numpy(dtype='datetime64[ns]'),o.formation_date.to_numpy(dtype='datetime64[ns]')) or not np.allclose(a.net,o.net,rtol=0,atol=1e-10):
            raise AssertionError(f'index {label}: H4 frozen regression failed')
    lo_stats=annual_stats(lo,'benchmark',capital=False)
    lo_caps={name:g.set_index('formation_date').sort_index().rename(columns={'net':'total_net'}) for name,g in lo.groupby('variant')}
    lo_boot=[]
    for name in lo_caps:
        if name=='benchmark':
            continue
        lo_boot.append({'variant':name, 'comparator':'benchmark',
                        **paired_capital_bootstrap(lo_caps[name],lo_caps['benchmark'])})
    del d
    gc.collect()
    print('[5/5] save aggregate outputs',flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    mon.to_csv(OUT/'h7_pb_monthly.csv',index=False)
    stats.to_csv(OUT/'h7_pb_summary.csv',index=False)
    pd.DataFrame(boot).to_csv(OUT/'h7_pb_bootstrap.csv',index=False)
    pd.DataFrame(recon).to_csv(OUT/'h7_pb_reconciliation.csv',index=False)
    pd.concat(count_rows,ignore_index=True).to_csv(OUT/'h7_target_counts.csv',index=False)
    stressed.to_csv(OUT/'h7_cost20_diagnostic.csv',index=False)
    lo.to_csv(OUT/'h7_index_monthly.csv',index=False)
    lo_stats.to_csv(OUT/'h7_index_summary.csv',index=False)
    pd.DataFrame(lo_boot).to_csv(OUT/'h7_index_bootstrap.csv',index=False)
    print(stats.loc[stats.period.eq('all'),['variant','net_cagr','sharpe_rf','active_ann']].to_string(index=False))
    print(lo_stats.loc[lo_stats.period.eq('all'),['variant','net_cagr','sharpe_rf','active_ann']].to_string(index=False))


if __name__=='__main__':
    run()
