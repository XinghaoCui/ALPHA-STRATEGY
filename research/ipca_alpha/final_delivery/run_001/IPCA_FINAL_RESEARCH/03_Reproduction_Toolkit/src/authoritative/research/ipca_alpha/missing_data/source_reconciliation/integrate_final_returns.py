"""Reconcile the delivered, action-filtered CIZ events and targeted holding evidence."""
import ast
import json
import sys
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from integrate_final_inventory import ROOT, DATA, OUT, save_json

sys.stdout.reconfigure(encoding='utf-8')
BASE = OUT.parent
PREV = BASE/'holding_return_final_validation_20261204'
SRC = DATA/'Supplement_data_IPCA'
KEY = ['permno','formation_date']
CFG = json.loads((PREV/'phase3_execution_config.json').read_text(encoding='utf-8'))


def read(p, **kwargs):
    f = pd.read_csv(p, **kwargs)
    f.columns = f.columns.str.lower()
    return f


def prep():
    f = pd.read_parquet(CFG['current_panel']['path'])
    screen = pd.read_parquet(PREV/'full_panel_holding_boundary_screen.parquet')
    holding = f[KEY+['execution_date','realization_date','raw_stock_return','matched_rf_return','label_available']].merge(
        screen[KEY+['economic_class','structural_flag','terminal_components','previous35']],how='left',on=KEY,validate='1:1')
    assert len(holding)==784100 and holding.label_available.sum()==783228
    holding['audit_group'] = np.select(
        [~holding.label_available,holding.economic_class.eq('A_CANDIDATE'),
         holding.structural_flag.eq(True)&holding.terminal_components.eq(0)],
        ['original_missing','terminal_candidate','other_anomaly'],default='other')
    assert holding.audit_group.value_counts().to_dict() == {'other':780247,'terminal_candidate':2726,'original_missing':872,'other_anomaly':255}
    return f,holding


def event_matching(holding, events, terminal):
    # Attach both the actual event date and the clean-date proxy independently.
    valid = holding.dropna(subset=['execution_date','realization_date']).sort_values('execution_date')
    def bridge(items, date, prefix):
        dated = items.dropna(subset=[date]).sort_values(date)
        j = pd.merge_asof(dated[[c for c in ['event_row','terminal_row','permno',date] if c in dated]],
                          valid[KEY+['execution_date','realization_date','label_available']],by='permno',
                          left_on=date,right_on='execution_date',allow_exact_matches=False)
        for c in ['formation_date','execution_date','realization_date','label_available']:
            j.loc[j[date].gt(j.realization_date),c]=pd.NaT if c!='label_available' else np.nan
        return j.rename(columns={c:prefix+'_'+c for c in ['formation_date','execution_date','realization_date','label_available']}).drop(columns=['permno',date])
    events=events.merge(bridge(events,'delistingdt','event'),on='event_row',how='left',validate='1:1')
    events=events.merge(bridge(events,'clean_proxy_date','proxy'),on='event_row',how='left',validate='1:1')
    terminal=terminal.merge(bridge(terminal,'date','terminal'),on='terminal_row',how='left',validate='1:1')
    events['crosses_holding_boundary'] = (events.event_formation_date.notna()|events.proxy_formation_date.notna()) & ~events.event_formation_date.eq(events.proxy_formation_date)
    return events,terminal


def clean_scan(holding, events):
    cache=OUT/'clean_cache';cache.mkdir(exist_ok=True)
    crsp=ds.dataset(DATA/'CRSP/crsp_clean_daily.parquet')
    focus=holding[holding.audit_group.ne('other')]
    term=[]; paths=[]; candidates=[]
    for year in range(1999,2026):
        ev=events[events.delistingdt.dt.year.isin([year,year+1])]
        subset=focus[focus.execution_date.dt.year.le(year)&focus.realization_date.dt.year.ge(year)]
        scope = (ds.field('date')>=pd.Timestamp(year,1,1))&(ds.field('date')<pd.Timestamp(year+1,1,1))
        dest=cache/f'{year}.parquet'
        if dest.exists(): annual=pd.read_parquet(dest)
        else:
            ids=sorted(set(ev.permno)|set(subset.permno))
            predicate=scope & (ds.field('permno').isin(ids)|ds.field('delret').is_valid())
            annual=crsp.to_table(columns=['permno','date','exchcd','ret','delret','tot_ret','delret_imputed','prc','prcflg','adjclose'],
                                 filter=predicate).to_pandas()
            annual.to_parquet(dest,index=False)
        if len(ev):
            d=annual[['permno','date']].sort_values('date')
            match=pd.merge_asof(ev[['event_row','permno','delistingdt']].sort_values('delistingdt'),d,
                                by='permno',left_on='delistingdt',right_on='date',tolerance=pd.Timedelta(days=365))
            candidates.append(match[['event_row','date']])
        term.append(annual[annual.delret.notna()])
        paths.append(annual[annual.permno.isin(subset.permno)&annual.exchcd.isin([1,2,3])])
        print('clean',year,len(annual),flush=True)
    matched=pd.concat(candidates).groupby('event_row').date.max()
    terminal=pd.concat(term,ignore_index=True)
    terminal.insert(0,'terminal_row',range(len(terminal)))
    return events.event_row.map(matched),terminal,pd.concat(paths,ignore_index=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    panel,holding=prep()
    events=read(SRC/'crsp_stkdelists_allpermno_2000_2025.csv',parse_dates=['delistingdt'])
    events.insert(0,'event_row',range(len(events)))
    prior=pd.read_parquet(BASE/'source_reconciliation_20261204/delisting_event_reconciliation.parquet')
    events['clean_proxy_date'],terminal,clean=clean_scan(holding,events)
    events,terminal=event_matching(holding,events,terminal)
    module=ast.parse((ROOT/'DATA/Code/_crsp/DataExtraction.py').read_text(encoding='utf-8'))
    bad=set(next(ast.literal_eval(n.value) for n in module.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='BAD_DELIST_REASONS'))
    events['rule_imputation'] = events.delret.isna()&events.delactiontype.eq('GDR')&events.delpaymenttype.eq('PRCF')&events.delstatustype.eq('VCL')&events.delreasontype.isin(bad)
    events['expected_delret']=events.delret.mask(events.rule_imputation,-.30)
    events=events.merge(terminal[['terminal_row','permno','date','delret','delret_imputed','ret','tot_ret']].rename(columns={'date':'clean_proxy_date','delret':'embedded_delret'}),on=['permno','clean_proxy_date'],how='left',validate='m:1')
    events['proxy_days']=(events.delistingdt-events.clean_proxy_date).dt.days
    events['component_agrees']=events.expected_delret.notna()&np.isclose(events.expected_delret,events.embedded_delret,rtol=0,atol=1e-10)
    events['prior_event_same_date']=pd.MultiIndex.from_frame(events[['permno','delistingdt']]).isin(pd.MultiIndex.from_frame(prior[['permno','source_event_date']]))
    old=prior.rename(columns={'source_event_date':'delistingdt','source_delret':'old_source_delret'})
    events=events.merge(old[['permno','delistingdt','old_source_delret','delactiontype','delstatustype','delreasontype','delpaymenttype']],on=['permno','delistingdt'],how='left',suffixes=('','_old'),validate='m:1')
    events['prior_same_date_value_changed']=events.prior_event_same_date & (
        ~np.isclose(events.delret,events.old_source_delret,rtol=0,atol=1e-10,equal_nan=True) |
        np.logical_or.reduce([events[c].fillna('').ne(events[c+'_old'].fillna('')) for c in ['delactiontype','delstatustype','delreasontype','delpaymenttype']]))
    events['source_scope']='Five action types and dates ending Dec30; not a complete source'
    events['attachment_scope']='365-day last clean row proxy; production uses eligible raw rows before NULL return drop'
    terminal['clean_composition_agrees']=np.isclose((1+terminal.ret.fillna(0))*(1+terminal.delret)-1,terminal.tot_ret,rtol=0,atol=1e-10)
    terminal['delivered_event_matches']=terminal.terminal_row.map(events.groupby('terminal_row').size()).fillna(0).astype(int)
    terminal.to_parquet(OUT/'embedded_terminal_reconciliation.parquet',index=False)
    events.to_parquet(OUT/'delisting_full_reconciliation.parquet',index=False)
    focus=holding[holding.audit_group.ne('other')].copy()
    daily=read(SRC/'crsp_daily_239permno_20010718_20251215.csv',parse_dates=['DlyCalDt'])
    history=read(SRC/'crsp_names_history_239permno.csv',parse_dates=['secinfostartdt','secinfoenddt'])
    cal=pd.read_parquet(DATA/'CRSP/ff_factors_daily.parquet',columns=['date','rf']).set_index('date').sort_index()
    targets=ROOT/'research/ipca_alpha/missing_data/final_holding_source_supplement_20261204/holding_return_extended_request_keys.csv'
    padded=pd.read_csv(targets,parse_dates=['formation_date','query_start','query_end']).set_index(KEY)
    dg={k:g for k,g in daily.groupby('permno')};hg={k:g for k,g in history.groupby('permno')}
    cg={k:g for k,g in clean.groupby('permno')};tg={k:g for k,g in terminal.groupby('permno')}
    eg={k:g for k,g in events.groupby('permno')}
    rows=[]; dates=[]
    for r in focus.itertuples():
        z=r._asdict();z.pop('Index',None)
        start,end=r.execution_date,r.realization_date
        d=dg.get(r.permno,daily.iloc[:0]);h=hg.get(r.permno,history.iloc[:0]);cl=cg.get(r.permno,clean.iloc[:0])
        t=tg.get(r.permno,terminal.iloc[:0]);t=t[t.date.gt(start)&t.date.le(end)]
        ev=eg.get(r.permno,events.iloc[:0]); relevant=ev[(ev.delistingdt.gt(start)&ev.delistingdt.le(end))|(ev.clean_proxy_date.gt(start)&ev.clean_proxy_date.le(end))]
        eq=relevant[relevant.component_agrees]
        k=(r.permno,r.formation_date);lo,hi=(padded.loc[k,['query_start','query_end']] if k in padded.index else (start,end))
        expected=cal.loc[lo:hi].index
        d=d[d.dlycaldt.between(lo,hi)]; cl=cl[cl.date.between(lo,hi)]
        counts=d.groupby('dlycaldt').size()
        idx=expected.union(pd.DatetimeIndex(d.dlycaldt).unique())
        coverage=pd.DataFrame(dict(date=idx));coverage['permno']=r.permno;coverage['formation_date']=r.formation_date
        coverage['market_session']=coverage.date.isin(expected)
        coverage['raw_rows']=coverage.date.map(counts).fillna(0).astype(int)
        unique=d[~d.dlycaldt.duplicated(False)].set_index('dlycaldt')
        for c in ['dlyret','dlyprc','dlyprcflg','dlyprevprc','dlyretdurflg','dlydelflg','dlyvol']:
            coverage[c]=coverage.date.map(unique[c])
        coverage['clean_return']=coverage.date.map(cl.set_index('date').tot_ret)
        coverage['clean_present']=coverage.date.isin(cl.date)
        day=idx.to_numpy(dtype='datetime64[ns]')[:,None]
        hstart=h.secinfostartdt.to_numpy(dtype='datetime64[ns]')[None,:]
        hend=h.secinfoenddt.to_numpy(dtype='datetime64[ns]')[None,:]
        coverage['history_rows']=((hstart<=day)&((hend>=day)|np.isnat(hend))).sum(axis=1)
        coverage['inside_holding']=coverage.date.gt(start)&coverage.date.le(end)
        coverage['entry_day']=coverage.date.eq(start)
        coverage['planned_exit_day']=coverage.date.eq(end)
        expected_window=coverage[coverage.market_session&coverage.date.between(start,end)]
        path=expected_window[expected_window.inside_holding]
        if k in padded.index: pad=coverage[coverage.market_session&~coverage.date.between(start,end)]
        else: pad=coverage.iloc[:0]
        raw_compound=float(np.prod(1+path.dlyret.to_numpy(dtype=float),dtype=np.float64)-1) if len(path) and path.dlyret.notna().all() and path.dlydelflg.eq('N').all() and path.dlyretdurflg.isin(['D1','D2','D3','D4','DU']).all() else np.nan
        overlap=path[path.clean_present&path.dlyret.notna()&path.dlydelflg.eq('N')&path.clean_return.notna()]
        diffs=int((~np.isclose(overlap.dlyret,overlap.clean_return,rtol=0,atol=5e-7)).sum())
        rf=cal.loc[(cal.index>start)&(cal.index<=end),'rf']
        rf_value=float(np.prod(1+rf)-1) if len(rf) else np.nan
        clean_ret=cl[cl.date.gt(start)&cl.date.le(end)].tot_ret.to_numpy(dtype=np.float32)
        observed=float(np.nanprod(1+clean_ret)-1) if len(clean_ret) else np.nan
        z.update(raw_holding_sessions=len(path),raw_days_present=int(path.raw_rows.gt(0).sum()),raw_finite_returns=int(path.dlyret.notna().sum()),
                 raw_duplicate_dates=int(coverage.raw_rows.gt(1).sum()),raw_entry_rows=int(coverage.loc[coverage.entry_day,'raw_rows'].sum()),raw_exit_rows=int(coverage.loc[coverage.planned_exit_day,'raw_rows'].sum()),
                 entry_trade_flag=str(coverage.loc[coverage.entry_day,'dlyprcflg'].iloc[0]) if coverage.entry_day.any() else '',
                 exit_trade_flag=str(coverage.loc[coverage.planned_exit_day,'dlyprcflg'].iloc[0]) if coverage.planned_exit_day.any() else '',
                 full_holding_rows_observed=bool(len(expected_window) and expected_window.raw_rows.eq(1).all()),
                 complete_history_days=int(expected_window.history_rows.eq(1).sum()),expected_history_days=len(expected_window),
                 padded_missing_rows=int(pad.raw_rows.eq(0).sum()),raw_clean_overlap=len(overlap),raw_clean_differences=diffs,
                 finite_raw_return_without_clean=int((~path.clean_present&path.dlyret.notna()&path.dlydelflg.eq('N')).sum()),
                 diagnostic_raw_compounded_return=raw_compound,diagnostic_delta=raw_compound-r.raw_stock_return,
                 clean_compounded_return=observed,clean_reproduction_delta=observed-r.raw_stock_return,rf_reproduction_delta=rf_value-r.matched_rf_return,
                 clean_terminal_rows=len(t),delivered_related_events=len(relevant),matched_event_components=len(eq),
                 event_types='|'.join(sorted(set(relevant.delactiontype.dropna()))),
                 missing_fields='dlyprevdt|dlyprevprcflg|dlyretmissflg|dlycumfacpr|dlyclose; history conditionaltype absent',
                 official_label_changed=False,verified_corrected_return=np.nan)
        if r.audit_group=='terminal_candidate' and len(t)==1 and len(eq)==1 and eq.proxy_days.eq(0).all() and not eq.crosses_holding_boundary.any() and start in set(cl.date):
            last=t.date.iloc[0]
            required=cal.loc[start:last].index
            path_to_term=coverage[coverage.market_session&coverage.date.between(start,last)]
            z['audit_status']='EVENT_AND_CLEAN_PATH_AGREE_RAW_UNVERIFIED' if pd.Index(required).isin(cl.date).all() else 'EVENT_MATCH_PATH_GAPS'
            z['terminal_raw_path_complete']=bool(len(path_to_term) and path_to_term.raw_rows.eq(1).all())
        elif r.audit_group=='original_missing':
            z['audit_status']='ORIGINAL_MISSING_WITH_RELATED_EVENT' if len(relevant) else 'ORIGINAL_MISSING_RETAINED'
        elif diffs:
            z['audit_status']='VERSION_DIFFERENCE_PENDING_ATTRIBUTION'
        else:
            z['audit_status']='SOURCE_OR_ECONOMIC_EVIDENCE_GAP'
        rows.append(z)
        dates.append(coverage)
    audit=pd.DataFrame(rows)
    old_intervals=pd.read_parquet(BASE/'final_completion_20261204/03_return_audit/audit_intervals.parquet')
    keep=[c for c in ['permno','t','audit_kind','prior_reason','primary_reason','root_cause','existing_label_available'] if c in old_intervals]
    if 't' in keep:
        old=old_intervals[keep].rename(columns={'t':'formation_date'})
        audit=audit.merge(old,on=KEY,how='left',validate='1:1')
    audit.to_parquet(OUT/'holding_return_final_reconciliation.parquet',index=False)
    pd.concat(dates,ignore_index=True).to_parquet(OUT/'security_date_holding_coverage.parquet',index=False)
    holding=holding.merge(events.groupby(['permno','event_formation_date']).size().rename('delivered_events_in_window').reset_index().rename(columns={'event_formation_date':'formation_date'}),on=KEY,how='left')
    holding=holding.merge(terminal.groupby(['permno','terminal_formation_date']).size().rename('embedded_delret_rows_in_window').reset_index().rename(columns={'terminal_formation_date':'formation_date'}),on=KEY,how='left')
    assert len(holding)==784100 and not holding.duplicated(KEY).any()
    holding.to_parquet(OUT/'all_m1_event_window_bridge.parquet',index=False)
    stats=dict(event_rows=len(events),prior_overlap=int(events.prior_event_same_date.sum()),prior_version_difference=int(events.prior_same_date_value_changed.sum()),
               clean_embedded_rows=len(terminal),clean_embedded_in_M1=int(terminal.terminal_formation_date.notna().sum()),
               delivered_event_in_M1=int(events.event_formation_date.notna().sum()),proxy_crossings=int(events.crosses_holding_boundary.sum()),
               component_agrees=int(events.component_agrees.sum()),all_groups={})
    for name,g in audit.groupby('audit_group'):
        stats['all_groups'][name]=dict(rows=len(g),unique_permno=g.permno.nunique(),all_entry_exit_and_session_rows=int(g.full_holding_rows_observed.sum()),
                                      raw_any_holding_return=int(g.raw_finite_returns.gt(0).sum()),all_history_days=int(g.complete_history_days.eq(g.expected_history_days).sum()),
                                      raw_price_trade_entry=int(g.entry_trade_flag.eq('TR').sum()),related_events=int(g.delivered_related_events.gt(0).sum()),
                                      status=g.audit_status.value_counts().to_dict(),raw_clean_differences=int(g.raw_clean_differences.sum()),
                                      finite_raw_missing_from_clean=int(g.finite_raw_return_without_clean.sum()),paired_overlap=int(g.raw_clean_overlap.sum()),
                                      daily_compound_diagnostic_available=int(g.diagnostic_raw_compounded_return.notna().sum()))
    save_json('return_integration_statistics.json',stats)
    print(json.dumps(stats,ensure_ascii=False,default=str),flush=True)


if __name__ == '__main__':
    main()
