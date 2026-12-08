"""Final completion from verified repaired M1; targeted local reads only.

No estimation, networking, installation, raw writes, or production changes.
Each completed stage and each targeted-read year has immutable evidence.
"""
from pathlib import Path
import argparse,io,json,hashlib,sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from formation_gvkey_repair import sha,save,csv,js,parq,load_panel,R,C,O,DATA,N,FUND,KEY

D=O/'final_completion_20261204'
ID=O/'formation_current_gvkey_20261204'
P0=R/'results/independent_ipca_alpha/phase2/l18_panel.parquet'
EXPECTED='bf198bdb246b8a612fb1955889f7f606e6b52f20f64954376ad2926da4c04302'
CRSP=DATA/'CRSP/crsp_clean_daily.parquet'

def inputs():
    pointer=json.loads((C/'CURRENT_M1.json').read_text())
    assert pointer['sha256']==EXPECTED and sha(pointer['panel_path'])==EXPECTED
    return pointer,load_panel(pointer['panel_path']),pd.read_parquet(ID/'02_M1_repair/M1_corrected_pre_imputation_characteristics.parquet')

def checkpoint(stage,next_action):
    text=f'''# Phase 2.5 Final Completion checkpoint

2026-12-04 Asia/Shanghai。阶段：{stage}。

本轮授权为完成剩余价格/收益/lineage审计、M0对最终M1差异、基于最终M1的稳健面板及最终验收。已完成身份修复不重跑；旧Gate C未批准政策问题已解决，不另做报告对账。

已验证当前M1 SHA256：{EXPECTED}。本轮目录：{D}。

确切下一动作：{next_action}

保留全部历史产物。禁止IPCA、任何Bootstrap、L36、优化、生产/原始数据修改、上传/commit/push。按年度目标键缓存续跑，已验证文件跳过，不重扫全部CRSP。最终Phase3是否可进入须由质量门决定并等待明确批准。
'''
    backup=D/'00_inventory/previous_checkpoint.md'
    if not backup.exists():save(backup,(C/'PHASE2_5_CHECKPOINT.md').read_bytes())
    (C/'PHASE2_5_CHECKPOINT.md').write_text(text,encoding='utf-8')
    D.mkdir(parents=True,exist_ok=True);(D/'PHASE2_5_CHECKPOINT.md').write_text(text,encoding='utf-8')

def done(stage,details):
    folder=D/stage;save(folder/'executed_code.py.txt',Path(__file__).read_bytes())
    files=[dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(folder.glob('*')) if p.is_file() and p.name!='manifest.json']
    js(folder/'manifest.json',dict(stage=stage,code_sha256=sha(__file__),details=details,outputs=files))

def read_target_year(kind,year,requests,columns):
    folder=D/'01_targeted_cache'/kind;path=folder/f'{year}.parquet';mp=folder/f'{year}.json'
    target=requests[['permno','date']].drop_duplicates().sort_values(['permno','date']).reset_index(drop=True)
    fingerprint=hashlib.sha256(pd.util.hash_pandas_object(target,index=False).to_numpy().tobytes()).hexdigest()
    if mp.exists():
        m=json.loads(mp.read_text());assert m['request_sha256']==fingerprint and m['columns']==columns and sha(path)==m['sha256']
        return pd.read_parquet(path)
    assert not path.exists(),'Uncommitted target cache exists; verify rather than overwrite'
    dates=pd.DatetimeIndex(target.date.unique());ids=target.permno.unique().tolist()
    predicate=ds.field('date').isin(pa.array(dates,type=pa.timestamp('ns')))&ds.field('permno').isin(ids)
    tab=ds.dataset(CRSP,format='parquet').to_table(columns=columns,filter=predicate)
    frame=tab.to_pandas();frame=frame.merge(target,on=['permno','date'],how='inner',validate='one_to_one')
    assert not frame.duplicated(['permno','date']).any()
    parq(path,frame)
    pf=pq.ParquetFile(CRSP);selected=[]
    for j in range(pf.metadata.num_row_groups):
        g=pf.metadata.row_group(j);st=g.column(pf.schema_arrow.names.index('date')).statistics
        if st and pd.Timestamp(st.max)>=dates.min() and pd.Timestamp(st.min)<=dates.max():selected.append(j)
    assert len(selected)<pf.metadata.num_row_groups,'Refuse full-file row-group selection'
    js(mp,dict(year=int(year),request_sha256=fingerprint,columns=columns,requested_keys=len(target),returned_rows=len(frame),
        candidate_row_groups=selected,all_file_groups=pf.metadata.num_row_groups,
        physical_read_note='Predicate selects exact dates and affected identifiers; rowgroups are coarser and column chunks may decode nonmatching rows.',
        source_bytes=CRSP.stat().st_size,source_mtime_ns=CRSP.stat().st_mtime_ns,sha256=sha(path)))
    return frame

def price_reads():
    pointer,m1,src=inputs();ff=pd.read_parquet(DATA/'CRSP/ff_factors_daily.parquet')
    calendar=pd.DatetimeIndex(ff.date[ff.date.ge('2000-01-03')].sort_values().unique())
    at=calendar.get_indexer(src.t);assert (at>=252).all()
    frames=[]
    for kind,lag in [('formation',0),('lag21',21),('lag252',252)]:
        q=src[KEY].copy();q['kind']=kind;q['date']=calendar[at-lag];frames.append(q)
    req=pd.concat(frames,ignore_index=True)
    parq(D/'01_targeted_cache/price_endpoint_requests.parquet',req)
    # Verify the FF trading calendar against ALL existing holding-clock records.
    clock=m1[['t','execution_date','realization_date']].drop_duplicates('t')
    i=calendar.get_indexer(clock.t);assert (calendar[i+1]==clock.execution_date.to_numpy()).all()
    existing=pd.read_csv(R/'results/independent_ipca_alpha/phase2/l18_temporal_alignment_audit.csv',parse_dates=['formation_date','execution_date','realization_date'])
    span=calendar.get_indexer(existing.realization_date)-calendar.get_indexer(existing.execution_date)
    assert np.array_equal(span,existing.holding_daily_observations.to_numpy())
    cols=['permno','date','adjclose','close','cfacpr','prc','mvel1','exchcd','securitybegdt']
    for year,q in req.groupby(req.date.dt.year,sort=True):
        frame=read_target_year('price_endpoints',year,q,cols)
        checkpoint(f'A1 price endpoint cache through {year}',f'继续price_reads，复用已验证年度缓存；随后执行prices阶段。下一尚未完成年份为{year+1}（若存在）。')
        print('price endpoints',year,len(frame),flush=True)
    js(D/'01_targeted_cache/calendar_validation.json',dict(status='PASS',source='latest FF daily trading dates',holding_clocks_checked=len(existing),
        formation_next_session_checked=len(clock),source_sha256=sha(DATA/'CRSP/ff_factors_daily.parquet')))
    save(D/'00_inventory/FINAL_COMPLETION_USER_SPEC.md',Path(r'C:\Users\Han\.codex\attachments\4728a46d-00e3-4d0f-affc-06e83d03fa6f\已粘贴的文本.txt').read_bytes())
    done('00_inventory',dict(current_M1_verified=True,M1_sha256=EXPECTED,no_identity_audit_repeated=True))
    checkpoint('A1 endpoint reads complete','执行prices，使用已缓存端点值与历史证券属性逐键归因；不重复读取年度缓存。')

def history_at(requests):
    s=pd.read_parquet(DATA/'Compustat/raw/crsp_secinfo.parquet',columns=['permno','secinfostartdt','secinfoenddt','securitybegdt','securityenddt','tradingstatusflg','primaryexch'])
    s=s.sort_values(['secinfostartdt','permno']);q=requests.sort_values(['date','permno'])
    out=pd.merge_asof(q,s,left_on='date',right_on='secinfostartdt',by='permno',direction='backward')
    good=out.secinfostartdt.notna()&(out.secinfoenddt.isna()|out.date.le(out.secinfoenddt))
    out.loc[~good,['tradingstatusflg','primaryexch']]=None
    return out

def prices():
    pointer,m1,src=inputs();req=pd.read_parquet(D/'01_targeted_cache/price_endpoint_requests.parquet')
    frames=[pd.read_parquet(p) for p in sorted((D/'01_targeted_cache/price_endpoints').glob('*.parquet'))]
    prices=pd.concat(frames,ignore_index=True);assert not prices.duplicated(['permno','date']).any()
    q=req.merge(prices,on=['permno','date'],how='left',validate='many_to_one',indicator=True)
    q['row_present']=q.pop('_merge').eq('both');q['exch_eligible']=q.exchcd.isin([1,2,3])
    # Exactly preserve production float32 endpoint arithmetic.
    def endpoint(kind):return q[q.kind==kind].set_index(KEY).reindex(pd.MultiIndex.from_frame(src[KEY]))
    p0,p21,p252=[endpoint(k) for k in ['formation','lag21','lag252']]
    a=p0.adjclose.astype('float32').where(p0.exch_eligible);b=p21.adjclose.astype('float32').where(p21.exch_eligible);c=p252.adjclose.astype('float32').where(p252.exch_eligible)
    with np.errstate(divide='ignore',invalid='ignore'):
        mom=(b/c-1).replace([np.inf,-np.inf],np.nan);rev=(a/b-1).replace([np.inf,-np.inf],np.nan)
    size=np.log(p0.mvel1.astype('float32').where(p0.mvel1.gt(0)))
    check=pd.DataFrame({'characteristic':['size','mom','rev'],
        'missing_mask_identical':[np.array_equal(size.isna(),src['size'].isna()),np.array_equal(mom.isna(),src.mom.isna()),np.array_equal(rev.isna(),src.rev.isna())],
        'max_raw_value_error':[float(np.nanmax(np.abs(size.to_numpy()-src['size'].to_numpy()))),float(np.nanmax(np.abs(mom.to_numpy()-src.mom.to_numpy()))),float(np.nanmax(np.abs(rev.to_numpy()-src.rev.to_numpy())))]})
    assert check.missing_mask_identical.all() and check.max_raw_value_error.lt(1e-6).all()
    csv(D/'02_price_audit/raw_price_formula_reproduction.csv',check)
    missing=src.mom.isna().to_numpy();keys=src.loc[missing,KEY]
    hist=history_at(req[req.kind!='formation'].merge(keys,on=KEY,validate='many_to_one'))
    h=hist.set_index(KEY+['kind'])
    attribution=src.loc[missing,KEY+['industry','listing_age_years']].copy()
    for kind,p in [('lag21',p21),('lag252',p252)]:
        z=p.iloc[np.flatnonzero(missing)].reset_index(drop=True)
        for col in ['date','row_present','adjclose','close','cfacpr','exchcd','securitybegdt']:
            attribution[kind+'_'+col]=z[col].to_numpy()
        hi=h.xs(kind,level='kind').reindex(pd.MultiIndex.from_frame(keys))
        attribution[kind+'_status']=hi.tradingstatusflg.to_numpy()
        attribution[kind+'_nonactive_history']=hi.tradingstatusflg.notna().to_numpy()&hi.tradingstatusflg.ne('A').to_numpy()
    # Formation securitybegdt also covers lag dates before the first history row.
    beg=p0.securitybegdt.iloc[np.flatnonzero(missing)].reset_index(drop=True)
    attribution['insufficient_listing_history']=attribution.lag252_date.reset_index(drop=True).lt(beg).to_numpy()
    attribution['historical_exchange_exclusion']=((attribution.lag252_row_present&~attribution.lag252_exchcd.isin([1,2,3]))|(attribution.lag21_row_present&~attribution.lag21_exchcd.isin([1,2,3])))
    attribution['nonactive_status_evidence']=attribution.lag21_nonactive_history|attribution.lag252_nonactive_history
    attribution['invalid_adjusted_price']=((attribution.lag252_row_present&(attribution.lag252_adjclose.isna()|attribution.lag252_adjclose.le(0)))|(attribution.lag21_row_present&(attribution.lag21_adjclose.isna()|attribution.lag21_adjclose.le(0))))
    attribution['missing_endpoint_observation']=~attribution.lag252_row_present|~attribution.lag21_row_present
    attribution['annual_chunk_boundary_truncation']=attribution.lag252_date.lt(pd.to_datetime((attribution.t.dt.year-1).astype(str)+'-01-01'))
    attribution['warmup_less_than_252_sessions']=False
    attribution['primary_reason']='UNRESOLVED_ENDPOINT_ABSENCE'
    for flag,reason in [('invalid_adjusted_price','INVALID_ADJUSTED_PRICE'),('historical_exchange_exclusion','HISTORICAL_EXCHANGE_FILTER'),('nonactive_status_evidence','HISTORICAL_NONACTIVE_STATUS'),('insufficient_listing_history','INSUFFICIENT_LISTING_HISTORY')]:
        attribution.loc[attribution[flag],'primary_reason']=reason
    parq(D/'02_price_audit/momentum_stock_month_attribution.parquet',attribution)
    csv(D/'02_price_audit/momentum_reason_summary.csv',attribution.groupby('primary_reason').size().reset_index(name='stock_months'))
    csv(D/'02_price_audit/momentum_reason_overlap.csv',attribution[['insufficient_listing_history','historical_exchange_exclusion','nonactive_status_evidence','invalid_adjusted_price','missing_endpoint_observation','annual_chunk_boundary_truncation']].sum().rename_axis('flag').reset_index(name='count'))
    yearly=src.groupby(src.t.dt.year).agg(universe=('permno','size'),missing_mom=('mom',lambda x:x.isna().sum())).reset_index(names='year')
    yearly['coverage']=1-yearly.missing_mom/yearly.universe
    csv(D/'02_price_audit/yearly_price_coverage.csv',yearly)
    csv(D/'02_price_audit/2021_momentum_attribution.csv',attribution[attribution.t.dt.year.eq(2021)])
    # Overlapping windows have identical endpoint dates and original float32
    # values when the full 252-session horizon exists inside both windows.
    boundaries=[]
    ff=pd.read_parquet(DATA/'CRSP/ff_factors_daily.parquet',columns=['date']);cal=pd.DatetimeIndex(ff.date[ff.date.ge('2000-01-03')])
    for year in [2002,2008,2015,2021,2025]:
        dates=src.loc[src.t.dt.year.eq(year),'t'].drop_duplicates().sort_values().iloc[:2]
        for t in dates:
            full=cal[cal<=t];chunk=cal[(cal>=pd.Timestamp(year-1,1,1))&(cal<=t)]
            assert len(chunk)>252
            lo1,lo2=full[-253],chunk[-253];hi1,hi2=full[-22],chunk[-22]
            sample=src.t.eq(t);x=src.loc[sample,'mom'].to_numpy();y=mom.to_numpy()[sample]
            err=float(np.nanmax(np.abs(x-y)))
            boundaries.append(dict(t=t,year_chunk_lag252=lo2,extended_window_lag252=lo1,
                same_lag252=lo1==lo2,same_lag21=hi1==hi2,stock_months=int(sample.sum()),max_raw_momentum_error=err))
    csv(D/'02_price_audit/overlapping_annual_boundary_checks.csv',pd.DataFrame(boundaries))
    js(D/'02_price_audit/limitations.json',dict(primary_reason_priority=['INSUFFICIENT_LISTING_HISTORY','HISTORICAL_NONACTIVE_STATUS','HISTORICAL_EXCHANGE_FILTER','INVALID_ADJUSTED_PRICE','UNRESOLVED_ENDPOINT_ABSENCE'],
        note='Nonactive codes are retained literally; H/S not assumed to be certified delisting/suspension events. Source extraction filters status A and drops missing tot_ret rows. Without raw monthly inputs, absent clean rows cannot always be decomposed further.',
        full_universe_endpoints_verified=True,no_full_CRSP_scan=True))
    done('02_price_audit',dict(stock_month_exclusions=int(missing.sum()),formula_check='PASS',annual_boundary_check='PASS'))
    checkpoint('A1 complete','执行return_reads和returns；仅读取872缺失标签与代表性普通/证券终止区间所需证券和日期。')
    print(attribution.primary_reason.value_counts().to_dict(),flush=True)

def return_reads():
    pointer,m1,src=inputs();cal=pd.DatetimeIndex(pd.read_parquet(DATA/'CRSP/ff_factors_daily.parquet',columns=['date']).date)
    missing=m1[~m1.label_available].copy();assert len(missing)==872
    missing['audit_kind']='missing_label'
    ordinary=m1[m1.label_available].groupby(m1.loc[m1.label_available,'t'].dt.year,sort=True).head(2).copy();ordinary['audit_kind']='ordinary_control'
    s=pd.read_parquet(DATA/'Compustat/raw/crsp_secinfo.parquet',columns=['permno','securityenddt'])
    s['securityenddt']=pd.to_datetime(s.securityenddt,errors='coerce');ends=s.groupby('permno').securityenddt.max()
    term=m1[m1.label_available].copy();term['security_end']=term.permno.map(ends)
    term=term[term.security_end.gt(term.execution_date)&term.security_end.le(term.realization_date)]
    term=term.groupby(term.t.dt.year,sort=True).head(3).copy();term['audit_kind']='termination_interval_control'
    events=pd.concat([missing,ordinary,term],ignore_index=True).drop_duplicates(KEY)
    events['event_id']=np.arange(len(events));events['security_end']=events.permno.map(ends)
    parq(D/'03_return_audit/audit_intervals.parquet',events)
    requests=[]
    for e in events.itertuples():
        lo=cal.get_indexer([e.execution_date])[0];hi=cal.get_indexer([e.realization_date])[0]
        assert lo>=0 and hi>=lo
        for date in cal[max(0,lo-10):min(len(cal),hi+3)]:requests.append(dict(permno=e.permno,date=date))
    q=pd.DataFrame(requests).drop_duplicates()
    parq(D/'01_targeted_cache/return_daily_requests.parquet',q)
    cols=['permno','date','ret','delret','delret_imputed','tot_ret','exchcd','adjclose']
    for year,g in q.groupby(q.date.dt.year,sort=True):
        f=read_target_year('return_intervals',year,g,cols)
        checkpoint(f'A2 return cache through {year}','继续return_reads，复用年度缓存；完成后执行returns。')
        print('return intervals',year,len(f),flush=True)
    checkpoint('A2 targeted reads complete','执行returns，逐一核验872个缺失标签和代表性普通/终止区间，不重复读取CRSP缓存。')

def returns():
    pointer,m1,src=inputs();events=pd.read_parquet(D/'03_return_audit/audit_intervals.parquet')
    daily=pd.concat([pd.read_parquet(p) for p in sorted((D/'01_targeted_cache/return_intervals').glob('*.parquet'))],ignore_index=True)
    assert not daily.duplicated(['permno','date']).any()
    ff=pd.read_parquet(DATA/'CRSP/ff_factors_daily.parquet').set_index('date');cal=pd.DatetimeIndex(ff.index)
    index=daily.set_index(['permno','date']);history=[];rows=[]
    all_status_requests=[]
    for e in events.itertuples():
        lo=cal.get_indexer([e.execution_date])[0];hi=cal.get_indexer([e.realization_date])[0]
        all_status_requests.append(pd.DataFrame({'event_id':e.event_id,'permno':e.permno,'date':cal[lo+1:hi+1]}))
    status_table=history_at(pd.concat(all_status_requests,ignore_index=True))
    status_groups={k:g.tradingstatusflg for k,g in status_table.groupby('event_id')}
    daily_groups={k:g.sort_values('date') for k,g in daily.groupby('permno')}
    for e in events.itertuples():
        lo=cal.get_indexer([e.execution_date])[0];hi=cal.get_indexer([e.realization_date])[0];dates=cal[lo+1:hi+1]
        window=index.reindex(pd.MultiIndex.from_product([[e.permno],dates],names=['permno','date'])).copy()
        valid=window.exchcd.isin([1,2,3]);rv=window.tot_ret.where(valid).to_numpy(dtype='float32')
        count=int(np.isfinite(rv).sum());expected=float(np.nanprod(1+rv)-1) if count else np.nan
        double=float(np.nanprod(1+rv.astype('float64'))-1) if count else np.nan
        rf=float(np.prod(1+ff.loc[dates,'rf'].to_numpy(dtype=float))-1)
        gd=daily_groups.get(e.permno,daily.iloc[:0])
        obs=gd[gd.date.gt(e.execution_date)&gd.date.le(e.realization_date)&gd.exchcd.isin([1,2,3])]
        before=gd[gd.date.le(e.execution_date)]
        delrows=obs[obs.delret.notna()]
        formula=(1+delrows.ret.fillna(0))*(1+delrows.delret)-1
        formulaerr=float((formula-delrows.tot_ret).abs().max()) if len(delrows) else 0.
        assert formulaerr<1e-12
        rerr=abs(expected-e.raw_stock_return) if np.isfinite(expected) and np.isfinite(e.raw_stock_return) else 0. if pd.isna(expected) and pd.isna(e.raw_stock_return) else np.inf
        assert rerr<2e-5 and abs(rf-e.matched_rf_return)<1e-13
        status=status_groups[e.event_id]
        nonactive=int((status.notna()&status.ne('A')).sum())
        has_embedded_delret=before.delret.notna().any() or obs.delret.notna().any()
        if e.audit_kind!='missing_label':reason='RETURN_REPRODUCED'
        elif count:reason='ERROR_LABEL_MISSING_DESPITE_OBSERVATIONS'
        elif has_embedded_delret:reason='NO_HOLDING_OBSERVATIONS_WITH_EMBEDDED_DELIST_RETURN_NEAR_BOUNDARY'
        elif nonactive==len(dates):reason='NO_HOLDING_OBSERVATIONS_ALL_KNOWN_NONACTIVE'
        else:reason='NO_HOLDING_OBSERVATIONS_EVENT_CAUSE_UNRESOLVED'
        rows.append(dict(event_id=e.event_id,t=e.t,permno=e.permno,audit_kind=e.audit_kind,execution_date=e.execution_date,realization_date=e.realization_date,
            expected_trading_days=len(dates),observed_total_return_days=count,nonactive_status_days=nonactive,
            observed_entry_row=bool(gd.date.eq(e.execution_date).any()),
            observed_exit_row=bool(gd.date.eq(e.realization_date).any()),
            security_end=e.security_end,security_end_by_execution=pd.notna(e.security_end) and e.security_end<=e.execution_date,
            last_observation_near_entry=before.date.max(),last_embedded_delret_date=before.loc[before.delret.notna(),'date'].max(),
            delret_rows_inside_interval=len(delrows),imputed_delret_rows_inside_interval=int(delrows.delret_imputed.fillna(False).sum()),
            max_tot_ret_composition_error=formulaerr,ret_f32_reproduction=expected,ret_float64_diagnostic=double,stored_stock_return=e.raw_stock_return,
            stock_return_reproduction_error=rerr,rf_reproduction_error=abs(rf-e.matched_rf_return),
            incomplete_observation_interval=count<len(dates),end_of_sample_truncation=e.realization_date>cal.max(),primary_reason=reason))
        if len(delrows):
            dr=delrows.copy();dr['event_id']=e.event_id;history.append(dr)
    results=pd.DataFrame(rows)
    assert results[results.audit_kind=='missing_label'].observed_total_return_days.eq(0).all()
    csv(D/'03_return_audit/missing_return_event_audit.csv',results[results.audit_kind=='missing_label'])
    csv(D/'03_return_audit/representative_interval_validation.csv',results[results.audit_kind!='missing_label'])
    csv(D/'03_return_audit/embedded_delisting_return_observations.csv',pd.concat(history,ignore_index=True) if history else pd.DataFrame(columns=['event_id','permno','date']))
    csv(D/'03_return_audit/return_reason_summary.csv',results.groupby(['audit_kind','primary_reason']).size().reset_index(name='count'))
    js(D/'03_return_audit/limitations_and_data_request.json',dict(status='Actual label/return arithmetic verified; external delisting event timing not fully independently certified',
        absent_local_inputs=['Original CRSP monthly daily rows prior to active-status filtering and missing-tot_ret removal','Original crsp.stkdelists event table with actual delistingdt and action/reason/payment codes'],
        needed_if_closing_event_timing=dict(table='crsp.stkdelists',fields=['permno','delistingdt','delret','delactiontype','delstatustype','delreasontype','delpaymenttype'],
            identifiers=sorted(events.permno.unique().tolist()),frequency='event-level',date_start=str(events.t.min().date()),date_end='2025-12-31'),
        caveat='Local extraction source back-matches delret to the last trading row within up to 365 days. Embedded delret proves the clean-row composition, not actual event/payment timing. Never add it again. Missing raw event dates leave timing limitations unresolved.',
        no_WRDS_connection=True,no_return_imputation=True,no_extra_delret_addition=True))
    done('03_return_audit',dict(missing_labels=872,control_intervals=int(results.audit_kind.ne('missing_label').sum()),arithmetic_checks='PASS',event_timing='WARNING: original event table unavailable'))
    checkpoint('A2 complete with event-source limitations','执行lineage/differences，然后用最终M1重建稳健规格；保留事件时点限制供最终质量门评估。')
    print(results.groupby(['audit_kind','primary_reason']).size().to_dict(),flush=True)

def lineage():
    pointer,m1,src=inputs();out=D/'04_lineage'
    eff=pd.read_parquet(ID/'01_identity_audit/new_effective_accounting_inputs.parquet')
    assert src[KEY].equals(eff[KEY])
    annual=DATA/'Compustat/clean/comp_funda.parquet'
    ids=pd.read_parquet(annual,columns=['gvkey','datadate']);ids['annual_row_id']=np.arange(len(ids))
    ids=ids.sort_values(['gvkey','datadate']);ids['prior_annual_row_id']=ids.groupby('gvkey').annual_row_id.shift()
    source=eff[KEY+['active_gvkey','active_gvkey_count','report_gvkey','datadate','avail','qualified_report','report_stale']].merge(ids,left_on=['report_gvkey','datadate'],right_on=['gvkey','datadate'],how='left',validate='many_to_one')
    parq(out/'accounting_source_row_map.parquet',source)
    # Current ME was not in earlier price caches. Read this one missing source
    # column at formation keys, without re-reading other daily fields.
    req=src[KEY].rename(columns={'t':'date'})
    for year,q in req.groupby(req.date.dt.year,sort=True):
        read_target_year('formation_ME',year,q,['permno','date','mktcap'])
    states=src[KEY].copy();rates=[];params=[];donors=[]
    si=pd.MultiIndex.from_frame(src[KEY]);mi=pd.MultiIndex.from_frame(m1[KEY]);retained=si.isin(mi)
    labels=si.isin(mi[m1.label_available.to_numpy()]);complete_index=src.index[retained]
    flagsmap={'source_required_missing':0,'economically_invalid':1,'artificial_zero_affects_valid_value':2,
        'raw_characteristic_missing':3,'median_imputed':4,'winsorized':5,'feature_eligible':6,'label_eligible':7,
        'genuine_observed_characteristic_zero':8,'unqualified_financial_report':9,'before_internal_zero_missing':10}
    requirements={'bm':['ceq','seq','txditc','pstk'],'gp':['sale','cogs','at'],'ag':['at','at_lag'],'accr':['ni','oancf','at'],
        'lev':['lt','at'],'ep':['ib'],'roe':['ib','ceq_lag'],'roa':['ib','at_lag'],'cfo_at':['oancf','at'],'ato':['sale','at'],
        'pm':['ib','sale'],'capx_at':['capx','at'],'issuance':['shares','shares_lag'],
        'accr_bs':['act','act_lag','che','che_lag','lct','lct_lag','dlc','dlc_lag','txp','txp_lag','dp','at_lag'],'rd_at':['xrd','at']}
    denom={'gp':'at','ag':'at_lag','accr':'at','lev':'at','roe':'ceq_lag','roa':'at_lag','cfo_at':'at','ato':'at','pm':'sale','capx_at':'at','issuance':'shares_lag','accr_bs':'at_lag','rd_at':'at'}
    for n in N:
        missing=src[n].isna().to_numpy();art=np.zeros(len(src),bool);invalid=np.zeros(len(src),bool)
        rawsource=missing.copy()
        if n in requirements:
            rawsource=eff[requirements[n]].isna().any(axis=1).to_numpy()
            if n=='bm':rawsource=((eff.ceq.isna()&eff.seq.isna())|eff.txditc.isna()|eff.pstk.isna()).to_numpy()
        if n=='rd_at':art=src[n].notna().to_numpy()&eff.xrd.isna().to_numpy()
        if n=='bm':
            art=src[n].notna().to_numpy()&(eff.txditc.isna()|eff.pstk.isna()).to_numpy()
            be=eff.ceq.fillna(eff.seq)+eff.txditc.fillna(0)-eff.pstk.fillna(0);invalid=be.le(0).to_numpy()
        if n in denom:invalid=eff[denom[n]].le(0).to_numpy()
        if n in FUND:
            donor=src.groupby('t')[n].transform('median');post=src[n].fillna(donor)
            dr=pd.DataFrame({'t':src.t,'characteristic':n,'market_median':donor}).drop_duplicates('t');donors.append(dr)
            imp=missing&post.notna().to_numpy()
        else:post=src[n];imp=np.zeros(len(src),bool)
        win=np.zeros(len(src),bool)
        for t,g in src.loc[retained].groupby('t',sort=False):
            x=post.loc[g.index].to_numpy();lo,hi=np.nanpercentile(x,[1,99]);w=np.clip(x,lo,hi);mu,sd=np.nanmean(w),np.nanstd(w)
            win[g.index]=(x<lo)|(x>hi)
            params.append(dict(t=t,characteristic=n,lo=lo,hi=hi,mean=float(mu),sd=float(sd),dtype=str(post.dtype),n=len(x)))
        flags={'source_required_missing':rawsource,'economically_invalid':invalid,'artificial_zero_affects_valid_value':art,
            'raw_characteristic_missing':missing,'median_imputed':imp,'winsorized':win,'feature_eligible':retained,'label_eligible':labels,
            'genuine_observed_characteristic_zero':src[n].eq(0).to_numpy()&~art,
            'unqualified_financial_report':~eff.qualified_report.to_numpy() if n in FUND else np.zeros(len(src),bool),
            'before_internal_zero_missing':missing|art}
        packed=np.zeros(len(src),np.uint16)
        for flag,bit in flagsmap.items():packed|=flags[flag].astype(np.uint16)<<bit
        states[n]=packed
        for scope,select in [('universe',np.ones(len(src),bool)),('feature_valid',retained),('return_labeled',labels)]:
            for flag in flagsmap:rates.append(dict(characteristic=n,denominator=scope,denominator_rows=int(select.sum()),stage=flag,count=int((flags[flag]&select).sum()),rate=float(flags[flag][select].mean())))
    parq(out/'processing_stage_state_mask.parquet',states)
    csv(out/'processing_stage_lineage_summary.csv',pd.DataFrame(rates));csv(out/'M1_transformation_parameters.csv',pd.DataFrame(params))
    csv(out/'M1_market_median_donors.csv',pd.concat(donors,ignore_index=True))
    js(out/'lineage_storage_contract.json',dict(M1_path=pointer['panel_path'],M1_sha256=EXPECTED,
        original_annual_source=dict(path=str(annual),sha256=sha(annual),row_id='zero-based physical pandas row order of this exact Parquet version'),
        accounting_source_values='accounting_source_row_map.parquet annual/prior row IDs recover original float64 source fields. Effective float32 fields and lagged values reference existing new_effective_accounting_inputs.parquet with financial qualification masking.',
        price_source_values='01_targeted_cache/price_endpoints/*.parquet plus formation_ME/*.parquet; join requested endpoint keys; source formula is original 252/21-session adjclose and log mvel1.',
        raw_characteristics=dict(path=str(ID/'02_M1_repair/M1_corrected_pre_imputation_characteristics.parquet'),sha256=sha(ID/'02_M1_repair/M1_corrected_pre_imputation_characteristics.parquet')),
        flag_bits=flagsmap,before_internal_fill='RD is missing before zero filling if XRD missing. BM is missing before artificial TXDITC/PSTK zero fallback; valid observed SEQ fallback is not artificial.',
        post_imputation='raw finite value else donor median for fundamentals only; donor computed before price/label eligibility',
        winsorization='numpy clip to monthly lo/hi; dtype recorded per parameter row; mean/std population; zero variance -> zero',
        final_standardized_value='Read exact stored M1 column. Reconstructed source/parameter arithmetic agrees within documented float32 error; exact final bytes are not replaced.',
        feature_vs_label='Bit6/7 separate; label does not control donor or transformation',
        internal_source_genuine_zeros='Use effective source XRD/TXDITC/PSTK observed zero; never infer raw nondisclosure from final standardized values.'))
    # Reuse completed financial qualification audit, produce current full-universe classification.
    status=np.where(eff.active_gvkey_count.gt(1),'ambiguous',np.where(eff.active_gvkey_count.eq(0),'no_active_gvkey',np.where(eff.datadate.isna(),'no_available_report',np.where(eff.report_stale,'stale_report','qualified'))))
    table=src[KEY].copy();table['status']=status
    parq(out/'financial_link_qualification_mask.parquet',table)
    csv(out/'full_universe_financial_link_qualification_summary.csv',table.groupby('status').size().reset_index(name='stock_months'))
    systematic=[]
    for s,g in src.assign(link_status=status).groupby('link_status'):
        for n in N:systematic.append(dict(link_status=s,characteristic=n,denominator=len(g),missing=int(g[n].isna().sum()),rate=float(g[n].isna().mean())))
    csv(out/'missingness_by_financial_link_qualification.csv',pd.DataFrame(systematic))
    done('04_lineage',dict(status='PASS with recorded floating-point reconstruction precision',characteristics=18,universe_rows=len(src),storage='source-row references + numeric donors/parameters + per-key packed states'))
    checkpoint('A3 lineage complete','执行differences，然后重建M2–M5及M3双变换；最终M1仍为已验证hash，不重复身份修复。')
    print('Compact lineage complete for',len(src),'stock-months and 18 characteristics',flush=True)

def differences():
    pointer,m1,src=inputs();m0=load_panel(P0).set_index(KEY);m=m1.set_index(KEY)
    common=m0.index.intersection(m.index,sort=False);assert len(common)==len(m)==len(m0)
    m0=m0.reindex(common);m=m.reindex(common)
    direct=pd.read_parquet(ID/'02_M1_repair/M1_changed_stock_month_keys.parquet').set_index(KEY).reindex(common).direct_source_fields_invalidated
    params=pd.read_csv(ID/'02_M1_repair/affected_transformation_parameters.csv',parse_dates=['t'])
    records=[];monthly=[]
    for n in N:
        x=m0[n].to_numpy();y=m[n].to_numpy();delta=y-x;a=np.abs(delta)
        rows=pd.DataFrame({'t':common.get_level_values('t'),'x':x,'y':y})
        correlations=rows.groupby('t').apply(lambda g:g.x.corr(g.y),include_groups=False)
        affected_dates=set(params.loc[params.characteristic.eq(n),'t'])
        mechanism=np.where(direct,'direct_source_correction',np.where(common.get_level_values('t').isin(affected_dates),'indirect_monthly_imputation_transform','unchanged_transform'))
        for scope,sel in [('all_common_keys',np.ones(len(common),bool))]+[(s,mechanism==s) for s in ['direct_source_correction','indirect_monthly_imputation_transform','unchanged_transform']]:
            z=a[sel];d=delta[sel]
            records.append(dict(characteristic=n,scope=scope,n=int(sel.sum()),changed_values=int((z>0).sum()),changed_proportion=float((z>0).mean()) if len(z) else np.nan,
                changed_above_2e_5=int((z>2e-5).sum()),mean_abs_difference=float(z.mean()) if len(z) else np.nan,
                RMSE=float(np.sqrt(np.mean(d*d))) if len(z) else np.nan,median_abs_difference=float(np.median(z)) if len(z) else np.nan,
                p95_abs_difference=float(np.quantile(z,.95)) if len(z) else np.nan,p99_abs_difference=float(np.quantile(z,.99)) if len(z) else np.nan,
                max_abs_difference=float(z.max()) if len(z) else np.nan,pooled_correlation=float(np.corrcoef(x[sel],y[sel])[0,1]) if sel.sum()>1 else np.nan,
                mean_monthly_cross_section_correlation=float(correlations.mean()) if scope=='all_common_keys' else np.nan))
        for t,v in correlations.items():monthly.append(dict(t=t,characteristic=n,cross_sectional_correlation=v))
    csv(D/'05_M0_M1_differences/characteristic_difference_statistics.csv',pd.DataFrame(records))
    csv(D/'05_M0_M1_differences/monthly_cross_sectional_correlations.csv',pd.DataFrame(monthly))
    calibration=pd.read_csv(ID/'02_M1_repair/original_cache_calibration.csv')
    csv(D/'05_M0_M1_differences/numerical_reconstruction_differences.csv',calibration.groupby('characteristic').old_cache_reconstruction_max_abs_error.agg(['max','mean']).reset_index())
    js(D/'05_M0_M1_differences/sample_clock_return_comparison.json',dict(common_keys=len(common),M0_only=len(m0.index.difference(m.index)),M1_only=len(m.index.difference(m0.index)),
        returns_RF_clocks_labels_identical=m0[['raw_stock_return','matched_rf_return','excess_return','execution_date','realization_date','label_available']].equals(m[['raw_stock_return','matched_rf_return','excess_return','execution_date','realization_date','label_available']]),
        direct_source_rows=int(direct.sum()),mechanism_note='Mechanism groups are key/month exposures, not a mathematical additive decomposition. Numerical reconstruction residuals are separately measured by original-cache calibration; they are not called identity errors.'))
    done('05_M0_M1_differences',dict(characteristics=18,common_keys=len(common),exact_common_key_comparison=True))
    checkpoint('Task B complete','执行panels，以最终M1原始输入重建全部M2–M5和M3双变换。')

def normalized(frame,names):
    z=frame.copy();parameters=[]
    for n in names:
        v=np.empty(len(z))
        for t,ix in z.groupby('t',sort=False).groups.items():
            a=z.loc[ix,n].to_numpy();lo,hi=np.nanpercentile(a,[1,99]);w=np.clip(a,lo,hi);mu,sd=np.nanmean(w),np.nanstd(w)
            v[np.asarray(ix)]=(w-mu)/sd if sd>0 else 0
            parameters.append(dict(t=t,characteristic=n,lo=lo,hi=hi,mean=float(mu),sd=float(sd),n=len(a)))
        z[n]=v
    return z,pd.DataFrame(parameters)

def panels():
    pointer,m1,src=inputs();out=D/'06_panels'
    si=pd.MultiIndex.from_frame(src[KEY]);mi=pd.MultiIndex.from_frame(m1[KEY]);m1i=m1.set_index(KEY)
    eff=pd.read_parquet(ID/'01_identity_audit/new_effective_accounting_inputs.parquet')
    assert eff[KEY].equals(src[KEY])
    before=src[N].isna();no_price=before[N[:3]].any(axis=1)
    bkeep=~before.any(axis=1)&src.xrd_reported
    akeep=bkeep&eff.txditc.notna()&eff.pstk.notna()
    validAT=eff['at'].gt(0)&np.isfinite(eff['at'])
    catalogs=[];monthly=[];imprates=[];composition=[]
    def store(name,p,names,transform,imputed=None,fallback=None,reference=None):
        assert not p.duplicated(KEY).any() and np.isfinite(p[names].to_numpy()).all()
        pi=pd.MultiIndex.from_frame(p[KEY]);base=m1i.reindex(pi)
        control=['execution_date','realization_date','raw_stock_return','matched_rf_return','excess_return','label_available','constant']
        assert p[control].reset_index(drop=True).equals(base[control].reset_index(drop=True))
        path=Path(reference) if reference else out/f'{name}_panel.parquet'
        if reference is None:parq(path,p.rename(columns={'t':'formation_date'}))
        flags=si.isin(pi);labels=si.isin(pi[p.label_available.to_numpy()])
        for n in names:
            mask=imputed[n].to_numpy() if imputed is not None else before[n].to_numpy() if n in FUND else np.zeros(len(src),bool)
            for scope,select in [('universe',np.ones(len(src),bool)),('feature_valid',flags),('return_labeled',labels)]:
                imprates.append(dict(model=name,characteristic=n,denominator=scope,denominator_rows=int(select.sum()),imputed_rows=int((mask&select).sum()),
                    imputation_rate=float(mask[select].mean()),industry_fallback_rows=int((fallback[n].to_numpy()&select).sum()) if fallback is not None else 0))
        for t,g in p.groupby('t'):
            monthly.append(dict(model=name,t=t,feature_rows=len(g),labeled_rows=int(g.label_available.sum())))
        sx=src.set_index(KEY).reindex(pi)
        original_deciles=pd.Series(np.ceil(src.groupby('t').market_cap_millions.rank(method='first',pct=True)*10).to_numpy(),index=si).reindex(pi)
        for dim,groups in [('year',pd.Series(pi.get_level_values('t').year,index=pi)),('industry',sx.industry.fillna(-1)),('size_decile',original_deciles),
            ('listing_age',pd.cut(sx.listing_age_years,[-np.inf,1,3,10,np.inf],labels=['under1','1to3','3to10','10plus']).astype(str))]:
            for g,c in groups.value_counts(dropna=False).items():composition.append(dict(model=name,dimension=dim,group=str(g),stock_months=int(c),fraction=c/len(p)))
        cache=O/'pre_imputation_characteristics.parquet' if name=='M0' else ID/'02_M1_repair/M1_corrected_pre_imputation_characteristics.parquet'
        record=dict(model=name,path=str(path),sha256=sha(path),stock_months=len(p),labeled_rows=int(p.label_available.sum()),
            months=p.t.nunique(),characteristics=len(names),instruments=len(names)+1,transformation=transform,
            final_M1_path=pointer['panel_path'] if name!='M0' else None,final_M1_sha256=EXPECTED if name!='M0' else None,input_cache_path=str(cache),
            input_cache_sha256=sha(cache),
            approved_final_spec_sha256=sha(D/'00_inventory/FINAL_COMPLETION_USER_SPEC.md'),
            names=names,excluded_vs_M1=int(len(m1)-len(p)),formed_before_label_filter=True)
        catalogs.append(record);js(out/f'{name}_lineage.json',record)
        print('panel',name,len(p),int(p.label_available.sum()),flush=True)
    def attach(z):
        pi=pd.MultiIndex.from_frame(z[KEY]);p=m1i.reindex(pi).reset_index()
        assert p.execution_date.notna().all()
        for n in [x for x in N if x in z]:p[n]=z[n].to_numpy()
        return p
    original_raw=pd.read_parquet(O/'pre_imputation_characteristics.parquet')
    origimp=pd.DataFrame(False,index=src.index,columns=N)
    origimp[FUND]=original_raw[FUND].isna()
    m0=load_panel(P0);store('M0',m0,N,'immutable original',origimp,reference=P0)
    store('M1',m1,N,'approved repaired baseline',reference=pointer['panel_path'])
    # M2: count/median from original, un-imputed characteristic values only.
    work=src[KEY+N].copy();imp=pd.DataFrame(False,index=src.index,columns=N);fallback=imp.copy();donors=[]
    for n in FUND:
        market=src.groupby('t')[n].transform('median');group=src.groupby(['t','industry'],dropna=False)[n]
        count=group.transform('count');median=group.transform('median');eligible=src.industry.notna()&count.ge(30)
        fill=median.where(eligible,market);imp[n]=src[n].isna()&fill.notna();fallback[n]=imp[n]&~eligible
        work[n]=work[n].fillna(fill)
        table=src.groupby(['t','industry'],dropna=False)[n].agg(['count','median']).reset_index();table['characteristic']=n;donors.append(table)
    z,params=normalized(work.loc[~no_price].reset_index(drop=True),N)
    store('M2',attach(z),N,'industry-month imputation; original internal RD zero convention',imp,fallback)
    csv(out/'M2_transformation_parameters.csv',params);parq(out/'M2_observed_industry_donor_statistics.parquet',pd.concat(donors,ignore_index=True))
    parq(out/'M2_industry_fallback_mask.parquet',pd.concat([src[KEY],fallback],axis=1))
    ccimp=pd.DataFrame(False,index=src.index,columns=N)
    for name,keep in [('M3_A',akeep),('M3_B',bkeep)]:
        z,params=normalized(src.loc[keep,KEY+N].reset_index(drop=True),N)
        p=attach(z);store(name+'_restandardized',p,N,'complete-case sample own transformation',ccimp)
        csv(out/f'{name}_transformation_parameters.csv',params)
        fixed=m1i.reindex(pd.MultiIndex.from_frame(src.loc[keep,KEY])).reset_index()
        store(name+'_fixed_M1',fixed,N,'exact restriction of final M1 transformations',ccimp)
    names=[n for n in N if n!='accr_bs'];p=m1.drop(columns=['accr_bs','accr_bs_source_missing'])
    assert p[names].equals(m1[names]);store('M4',p,names,'M1 exact keys and remaining 17 values')
    rd=src.rd_at.where(src.xrd_reported&validAT);market=rd.groupby(src.t).transform('median')
    fill=rd.fillna(market).where(validAT);keep=~no_price&fill.notna()
    pi=pd.MultiIndex.from_frame(src.loc[keep,KEY]);p=m1i.reindex(pi).reset_index()
    zz,params=normalized(pd.DataFrame({'t':src.loc[keep,'t'].to_numpy(),'permno':src.loc[keep,'permno'].to_numpy(),'rd_at':fill.loc[keep].to_numpy()}),['rd_at'])
    p['rd_at']=zz.rd_at;p['rd_at_source_missing']=~src.loc[keep,'xrd_reported'].to_numpy()|src.loc[keep,'rd_at'].isna().to_numpy()
    mask=pd.DataFrame(False,index=src.index,columns=N);mask[FUND]=before[FUND];mask['rd_at']=rd.isna()&fill.notna()
    store('M5',p,N,'RD observed-only median; valid AT only; other17 exact final M1',mask)
    csv(out/'M5_transformation_parameters.csv',params)
    ex=src.loc[~keep,KEY].copy();ex['price_ineligible']=no_price.loc[~keep].to_numpy();ex['invalid_or_missing_AT']=~validAT.loc[~keep].to_numpy();ex['no_observed_monthly_RD_donor']=market.loc[~keep].isna().to_numpy()
    csv(out/'M5_sample_exclusions.csv',ex)
    flags=src[KEY].copy();flags['M3_B_eligible']=bkeep;flags['M3_A_eligible']=akeep;flags['XRD_missing']=~src.xrd_reported
    flags['TXDITC_missing']=eff.txditc.isna();flags['PSTK_missing']=eff.pstk.isna();flags['M5_eligible']=keep
    parq(out/'complete_case_and_RD_eligibility_masks.parquet',flags)
    csv(out/'final_M0_M5_panel_comparison.csv',pd.DataFrame(catalogs))
    csv(out/'monthly_panel_coverage.csv',pd.DataFrame(monthly));csv(out/'panel_imputation_rates.csv',pd.DataFrame(imprates));csv(out/'panel_sample_composition.csv',pd.DataFrame(composition))
    js(out/'robustness_panel_lineage_manifest.json',dict(final_M1_sha256=EXPECTED,panels=catalogs,all_robustness_from_final_M1_inputs=True,no_estimation=True))
    # Four-way exact common-sample comparison, distinct from pairwise samples.
    indices={x['model']:pd.MultiIndex.from_frame(load_panel(x['path'])[KEY]) for x in catalogs if x['model'] in ['M0','M1','M2','M5']}
    common=indices['M1']
    for ix in indices.values():common=common.intersection(ix,sort=False)
    parq(out/'M0_M1_M2_M5_common_keys.parquet',common.to_frame(index=False))
    commons=[];baseline=m1i.reindex(common)
    for x in catalogs:
        if x['model'] not in indices:continue
        p=load_panel(x['path']).set_index(KEY).reindex(common)
        for n in N:
            delta=(p[n]-baseline[n]).abs();commons.append(dict(model=x['model'],characteristic=n,common_keys=len(common),mean_abs_delta_vs_M1=float(delta.mean()),max_abs_delta_vs_M1=float(delta.max())))
    csv(out/'four_way_common_sample_comparison.csv',pd.DataFrame(commons))
    done('06_panels',dict(panel_count=len(catalogs),final_M1_sha256=EXPECTED,previous_panels_preserved=True))
    checkpoint('Task C complete','执行validate，独立核验新稳健面板的原始输入、插补、变换和样本资格，然后编写最终质量报告。')

def validate():
    import duckdb
    pointer,m1,src=inputs();out=D/'07_quality_gate';checks=[];metrics=[]
    def check(name,value,details=''):checks.append(dict(check=name,status='PASS' if value else 'FAIL',details=details))
    eff=pd.read_parquet(ID/'01_identity_audit/new_effective_accounting_inputs.parquet')
    me=pd.concat([pd.read_parquet(p) for p in sorted((D/'01_targeted_cache/formation_ME').glob('*.parquet'))],ignore_index=True)
    me=src[KEY].rename(columns={'t':'date'}).merge(me,on=['date','permno'],validate='one_to_one').mktcap.astype('float32')/1000
    e=eff;at=e['at'];al=e.at_lag;be=e.ceq.fillna(e.seq)+e.txditc.fillna(0)-e.pstk.fillna(0)
    with np.errstate(divide='ignore',invalid='ignore'):
        raw={'bm':be.where(be>0)/me.where(me>0),'gp':(e.sale-e.cogs)/at.where(at>0),'ag':at.where(at>0)/al.where(al>0)-1,
            'accr':(e.ni-e.oancf)/at.where(at>0),'lev':e['lt']/at.where(at>0),'ep':e.ib/me,
            'roe':e.ib/e.ceq_lag.where(e.ceq_lag>0),'roa':e.ib/al.where(al>0),'cfo_at':e.oancf/at.where(at>0),
            'ato':e.sale/at.where(at>0),'pm':e.ib/e.sale.where(e.sale>0),'capx_at':e.capx/at.where(at>0),
            'issuance':e.shares/e.shares_lag.where(e.shares_lag>0)-1,
            'accr_bs':((e.act-e.act_lag)-(e.che-e.che_lag)-((e.lct-e.lct_lag)-(e.dlc-e.dlc_lag)-(e.txp-e.txp_lag))-e.dp)/al.where(al>0),
            'rd_at':e.xrd.fillna(0)/at.where(at>0)}
    rawstats=[]
    for n,v in raw.items():
        v=v.replace([np.inf,-np.inf],np.nan);mask=np.array_equal(v.isna(),src[n].isna());err=float(np.nanmax(np.abs(v-src[n])))
        good=mask and np.allclose(v,src[n],rtol=2e-6,atol=2e-6,equal_nan=True)
        rawstats.append(dict(characteristic=n,missing_mask_identical=mask,max_abs_difference=err,status='PASS' if good else 'FAIL'))
    csv(out/'independent_raw_fundamental_checks.csv',pd.DataFrame(rawstats))
    check('Raw 15 fundamentals from effective source fields and exact formation ME',all(x['status']=='PASS' for x in rawstats))
    catalogs=json.loads((D/'06_panels/robustness_panel_lineage_manifest.json').read_text())['panels']
    con=duckdb.connect();con.execute("SET memory_limit='2GB'");con.execute('SET threads=2');con.register('raw',src)
    mi=m1.set_index(KEY);si=pd.MultiIndex.from_frame(src[KEY]);masks=pd.read_parquet(D/'06_panels/complete_case_and_RD_eligibility_masks.parquet')
    con.register('effective_AT',eff[KEY+['at']])
    for rec in catalogs:
        p=load_panel(rec['path']);pi=pd.MultiIndex.from_frame(p[KEY]);names=rec['names'];model=rec['model']
        check(model+' unique finite inputs',not pi.duplicated().any() and np.isfinite(p[names].to_numpy()).all())
        base=mi.reindex(pi);control=['raw_stock_return','matched_rf_return','excess_return','execution_date','realization_date','label_available','constant']
        check(model+' exact common-key returns RF and clocks',p[control].reset_index(drop=True).equals(base[control].reset_index(drop=True)))
        check(model+' instrument dimensions',len(names)==(17 if model=='M4' else 18) and rec['instruments']==len(names)+1)
        if model!='M0':check(model+' verified final M1 parent',rec['final_M1_sha256']==EXPECTED and rec['input_cache_sha256']==sha(ID/'02_M1_repair/M1_corrected_pre_imputation_characteristics.parquet'))
        check(model+' output hash',sha(rec['path'])==rec['sha256'])
        if model=='M0' or model=='M1':continue # verified baseline transformations are reused
        if model=='M4':
            check('M4 exact M1 keys and17 values',pi.equals(pd.MultiIndex.from_frame(m1[KEY])) and p[names].reset_index(drop=True).equals(m1[names]));continue
        if model.startswith('M3'):
            strict=model.startswith('M3_A');expected_mask=(~src[N].isna().any(axis=1)&src.xrd_reported)
            if strict:expected_mask&=eff.txditc.notna()&eff.pstk.notna()
            expected_keys=si[expected_mask]
            check(model+' exact complete-case source eligibility',len(pi)==len(expected_keys) and pi.isin(expected_keys).all())
            if 'fixed' in model:
                check(model+' exact fixed M1 values',p[N].reset_index(drop=True).equals(base[N].reset_index(drop=True)));continue
        if model=='M5':
            expected_mask=si.isin(pd.MultiIndex.from_frame(m1[KEY]))&eff['at'].gt(0).to_numpy()
            check('M5 valid AT and exact expected keys',len(pi)==expected_mask.sum() and pi.isin(si[expected_mask]).all())
            other=[n for n in N if n!='rd_at']
            check('M5 other17 exact M1',p[other].reset_index(drop=True).equals(base[other].reset_index(drop=True)))
        con.register('sample_keys',p[KEY]);aligned=p.set_index(KEY)
        for n in (FUND if model=='M2' else ['rd_at'] if model=='M5' else N):
            if model=='M2':
                fill=f'''SELECT t,permno,coalesce("{n}",CASE WHEN industry IS NOT NULL AND count("{n}") OVER(PARTITION BY t,industry)>=30
                   THEN median("{n}") OVER(PARTITION BY t,industry) ELSE median("{n}") OVER(PARTITION BY t) END) x FROM raw'''
            elif model=='M5':
                fill='''SELECT r.t,r.permno,CASE WHEN e.at>0 THEN coalesce(CASE WHEN r.xrd_reported THEN r.rd_at END,
                  median(CASE WHEN r.xrd_reported AND e.at>0 THEN r.rd_at END) OVER(PARTITION BY r.t)) END x
                  FROM raw r JOIN effective_AT e USING(t,permno)'''
            else:fill=f'SELECT t,permno,"{n}" x FROM raw'
            result=con.execute(f'''WITH filled AS ({fill}), selected AS (SELECT f.* FROM filled f JOIN sample_keys k USING(t,permno)),
             bounds AS (SELECT *,quantile_cont(x,.01) OVER(PARTITION BY t) lo,quantile_cont(x,.99) OVER(PARTITION BY t) hi FROM selected),
             clipped AS (SELECT t,permno,least(greatest(x,lo),hi) w FROM bounds)
             SELECT t,permno,CASE WHEN stddev_pop(w) OVER(PARTITION BY t)>0 THEN (w-avg(w) OVER(PARTITION BY t))/stddev_pop(w) OVER(PARTITION BY t) ELSE 0 END z FROM clipped''').fetchdf().set_index(KEY).reindex(aligned.index)
            error=float(np.max(np.abs(result.z.to_numpy()-aligned[n].to_numpy())))
            metrics.append(dict(model=model,characteristic=n,max_abs_error=error,tolerance=2e-5,status='PASS' if error<2e-5 else 'FAIL'))
        print('independent transform checks',model,flush=True)
    csv(out/'independent_panel_transformation_checks.csv',pd.DataFrame(metrics))
    check('All new panel transformations independently reconstructed',all(x['status']=='PASS' for x in metrics))
    # Test original production momentum implementation on two overlapping
    # calendar windows, filling only the endpoints its formula actually uses.
    from types import SimpleNamespace
    sys.path.insert(0,str(R));from factors import raw_momentum
    boundary=pd.read_csv(D/'02_price_audit/overlapping_annual_boundary_checks.csv',parse_dates=['t'])
    cal=pd.DatetimeIndex(pd.read_parquet(DATA/'CRSP/ff_factors_daily.parquet',columns=['date']).date)
    prices=pd.concat([pd.read_parquet(p) for p in sorted((D/'01_targeted_cache/price_endpoints').glob('*.parquet'))],ignore_index=True).set_index(['date','permno'])
    overlap=[]
    for t in boundary.t:
        ids=src.loc[src.t.eq(t),'permno'].iloc[:16].to_list();signals=[]
        for start in [pd.Timestamp(t.year-1,1,1),pd.Timestamp(t.year-2,1,1)]:
            dates=cal[(cal>=start)&(cal<=t)];close=pd.DataFrame(np.nan,index=dates,columns=ids,dtype='float32')
            for when in [dates[-22],dates[-253]]:
                vals=prices.reindex(pd.MultiIndex.from_product([[when],ids],names=['date','permno']))
                close.loc[when]=vals.adjclose.where(vals.exchcd.isin([1,2,3])).to_numpy(dtype='float32')
            signals.append(raw_momentum(SimpleNamespace(rebal=pd.DatetimeIndex([t]),close=close,univ=pd.DataFrame(True,index=[t],columns=ids))).iloc[0].to_numpy())
        good=np.allclose(signals[0],signals[1],rtol=0,atol=0,equal_nan=True);overlap.append(dict(t=t,permnos=len(ids),exactly_equal=good))
    csv(out/'production_momentum_overlapping_window_tests.csv',pd.DataFrame(overlap));check('Production momentum overlapping-window tests',all(x['exactly_equal'] for x in overlap))
    frozenroot=R/'results/independent_ipca_alpha/l18_alpha_test'
    frozen=json.loads((R/'results/independent_ipca_alpha/phase3a_inference_validation/M0_frozen_inventory.json').read_text())
    check('47 frozen original inference outputs unchanged',all(sha(frozenroot/n)==v['sha256'] for n,v in frozen.items()))
    original=json.loads((O/'phase2_5_step0_inventory.json').read_text());check('7 original panel files unchanged',all(sha(x['path'])==x['sha256'] for x in original['panels']))
    prod=json.loads((frozenroot/'reproducibility_manifest.json').read_text())['production_hashes'];check('7 production files unchanged',all(sha(R/n)==h for n,h in prod.items()))
    check('Final M1 unchanged from approved repaired version',sha(pointer['panel_path'])==EXPECTED)
    csv(out/'structural_independent_checks.csv',pd.DataFrame(checks))
    status='PASS' if all(x['status']=='PASS' for x in checks) else 'FAIL'
    js(out/'independent_validation_summary.json',dict(status=status,checks=len(checks),new_transform_checks=len(metrics),
        maximum_transform_error=max(x['max_abs_error'] for x in metrics),tolerance=2e-5,full_cold_start_tested=False))
    done('07_quality_gate',dict(independent_checks=status,event_source_limits='must be included in final acceptance recommendation'))
    checkpoint('Independent validation '+status,'若PASS，执行report生成中文最终报告、最终manifest和质量门；不得估计或Bootstrap。')
    print('Independent checks:',status,len(checks),'checks;',len(metrics),'new feature transforms',flush=True)
    assert status=='PASS','Review saved failure evidence before final acceptance'

def trace_examples():
    pointer,m1,src=inputs();out=D/'08_lineage_trace'
    states=pd.read_parquet(D/'04_lineage/processing_stage_state_mask.parquet')
    params=pd.read_csv(D/'04_lineage/M1_transformation_parameters.csv',parse_dates=['t']).set_index(['t','characteristic'])
    donors=pd.read_csv(D/'04_lineage/M1_market_median_donors.csv',parse_dates=['t']).set_index(['t','characteristic']).market_median
    eff=pd.read_parquet(ID/'01_identity_audit/new_effective_accounting_inputs.parquet')
    source_map=pd.read_parquet(D/'04_lineage/accounting_source_row_map.parquet')
    annual=pd.read_parquet(DATA/'Compustat/clean/comp_funda.parquet')
    idx=set(np.random.default_rng(20261204).choice(len(src),12,replace=False).tolist())
    for n in N:
        for bit in [2,3,4,8,9]:
            candidates=np.flatnonzero((states[n].to_numpy()&(1<<bit))!=0)
            if len(candidates):idx.add(int(candidates[0]))
    prices=pd.concat([pd.read_parquet(p) for p in sorted((D/'01_targeted_cache/price_endpoints').glob('*.parquet'))],ignore_index=True).set_index(['permno','date'])
    requests=pd.read_parquet(D/'01_targeted_cache/price_endpoint_requests.parquet').set_index(KEY+['kind'])
    final=m1.set_index(KEY);rows=[]
    def plain(v):
        if pd.isna(v):return None
        if hasattr(v,'item'):return v.item()
        return str(v) if isinstance(v,pd.Timestamp) else v
    for i in sorted(idx):
        t,perm=src.loc[i,KEY];key=(t,perm);rmap=source_map.iloc[i]
        database={}
        if pd.notna(rmap.annual_row_id):database={c:plain(v) for c,v in annual.iloc[int(rmap.annual_row_id)].items()}
        if pd.notna(rmap.prior_annual_row_id):database['prior_report']={c:plain(v) for c,v in annual.iloc[int(rmap.prior_annual_row_id)].items()}
        effective={c:plain(v) for c,v in eff.iloc[i].items() if c not in KEY}
        pricefields={}
        for kind in ['formation','lag21','lag252']:
            date=requests.loc[(t,perm,kind),'date'];row=prices.reindex(pd.MultiIndex.from_tuples([(perm,date)],names=['permno','date'])).iloc[0]
            pricefields[kind]={'date':str(date),**{c:plain(v) for c,v in row.items()}}
        for n in N:
            state=int(states.loc[i,n]);raw=float(src.loc[i,n]);eligible=bool(state&(1<<6));label=bool(state&(1<<7))
            art=bool(state&(1<<2));donor=float(donors.loc[(t,n)]) if n in FUND else np.nan
            post=raw if np.isfinite(raw) else donor if n in FUND else np.nan
            w=z=stored=np.nan
            if eligible:
                par=params.loc[(t,n)];a=np.asarray([post],dtype=par['dtype']);w=float(np.clip(a,par.lo,par.hi)[0])
                z=float(((np.clip(a,par.lo,par.hi)-par['mean'])/par.sd)[0]) if par.sd>0 else 0.
                stored=float(final.loc[key,n])
            rows.append(dict(t=t,permno=perm,characteristic=n,raw_source_values_json=json.dumps(pricefields if n in N[:3] else database,ensure_ascii=False,default=str),
                effective_input_values_json=json.dumps(pricefields if n in N[:3] else effective,ensure_ascii=False,default=str),
                source_required_missing=bool(state&1),economically_invalid=bool(state&2),artificial_zero_affects_valid_value=art,
                raw_characteristic_before_artificial_zero=np.nan if art else raw,raw_characteristic_after_internal_conventions=raw,
                median_donor=donor,median_imputed=bool(state&(1<<4)),post_median_value=post,post_winsor_value=w,
                reconstructed_standardized=z,stored_final_standardized=stored,feature_eligible=eligible,forward_label_eligible=label,
                reconstruction_error=abs(z-stored) if eligible else np.nan))
    table=pd.DataFrame(rows);assert table.reconstruction_error.dropna().lt(2e-5).all()
    parq(out/'processing_stage_examples.parquet',table)
    save(out/'RECONSTRUCTION.md','# 全量可恢复处理阶段\n\n全部股票月以04_lineage/accounting_source_row_map的最新年报行ID、前期行ID和有效性标记恢复源值；价格源值以缓存端点请求键恢复。原始特征缓存、位图、月度donor、winsor界限/均值/总体标准差和精确最终面板共同保存全量阶段信息。无需重复复制原始年报或完整日频。\n\n本表仅为确定性分层示例，不冒称全量stage数值表。全量恢复使用相同键连接与参数算法；浮点重构精度记录为2e-5内，精确最终值以已hash面板为准。源数据库值与因资格约束掩码后的有效输入分别列出。forward-label资格不影响源特征、donor、winsor或样本资格。\n')
    # Key-based intersecting exclusion reasons; never add marginal counts.
    f=pd.read_parquet(D/'06_panels/complete_case_and_RD_eligibility_masks.parquet')
    before=src[N].isna().any(axis=1).to_numpy();flags=np.column_stack([before,f.XRD_missing,f.TXDITC_missing,f.PSTK_missing])
    names=['raw_feature_invalid','XRD_zero_fallback','TXDITC_zero_fallback','PSTK_zero_fallback'];si=pd.MultiIndex.from_frame(src[KEY]);mi=pd.MultiIndex.from_frame(m1[KEY]);records=[];patterns=[]
    code=(flags.astype(np.uint8)*np.array([1,2,4,8],np.uint8)).sum(axis=1)
    for scope,select in [('universe',np.ones(len(src),bool)),('M1_feature_valid',si.isin(mi))]:
        for j,name in enumerate(names):records.append(dict(denominator=scope,denominator_rows=int(select.sum()),reason=name,marginal_count=int((flags[:,j]&select).sum()),sole_count=int((flags[:,j]&(flags.sum(axis=1)==1)&select).sum())))
        for pattern in range(16):patterns.append(dict(denominator=scope,reason_bit_pattern=pattern,stock_months=int(((code==pattern)&select).sum())))
    csv(out/'M3_exclusion_attribution.csv',pd.DataFrame(records));csv(out/'M3_exclusion_intersections.csv',pd.DataFrame(patterns))
    zero=[]
    eff=pd.read_parquet(ID/'01_identity_audit/new_effective_accounting_inputs.parquet')
    for model,keep in [('M3_A',f.M3_A_eligible),('M3_B',f.M3_B_eligible)]:
        zero.append(dict(model=model,reported_zero_XRD=int((eff.xrd.eq(0)&keep).sum()),reported_zero_TXDITC=int((eff.txditc.eq(0)&keep).sum()),reported_zero_PSTK=int((eff.pstk.eq(0)&keep).sum()),valid_CEQ_to_SEQ_fallback=int((eff.ceq.isna()&eff.seq.notna()&keep).sum())))
    csv(out/'M3_retained_true_zeros_and_observed_fallbacks.csv',pd.DataFrame(zero))
    done('08_lineage_trace',dict(example_rows=len(table),key_based_overlap_attribution=True))
    checkpoint('Full lineage references/examples and M3 intersections complete','执行report，生成最终中文报告、质量门和版本化可复现manifest，随后停止。')

def report():
    import os
    out=D/'09_final_report';out.mkdir(parents=True,exist_ok=True)
    os.environ['MPLCONFIGDIR']=str(out/'mplconfig')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pointer,m1,src=inputs()
    validation=json.loads((D/'07_quality_gate/independent_validation_summary.json').read_text())
    assert validation['status']=='PASS'
    catalog=json.loads((D/'06_panels/robustness_panel_lineage_manifest.json').read_text())
    panels_df=pd.DataFrame(catalog['panels'])
    differences=pd.read_csv(D/'05_M0_M1_differences/characteristic_difference_statistics.csv')
    diff=differences[differences.scope=='all_common_keys'].copy()
    reason=pd.read_csv(D/'02_price_audit/momentum_reason_summary.csv')
    year2021=pd.read_csv(D/'02_price_audit/2021_momentum_attribution.csv').primary_reason.value_counts()
    returns_df=pd.read_csv(D/'03_return_audit/missing_return_event_audit.csv')
    controls=pd.read_csv(D/'03_return_audit/representative_interval_validation.csv')
    # Historical outputs are immutable; the old policy gate is resolved by the
    # approved, completed identity repair. No separate report reconciliation.
    prior=json.loads((O/'reproducibility_manifest.json').read_text())
    for item in prior['outputs']:assert sha(R/item['path'])==item['sha256']
    identity=json.loads((ID/'reproducibility_manifest.json').read_text())
    for item in identity['outputs']:assert sha(R/item['path'])==item['sha256']
    for manifest in sorted(D.glob('*/manifest.json')):
        data=json.loads(manifest.read_text())
        for item in data['outputs']:assert sha(R/item['path'])==item['sha256'],item['path']
    # Raw price/return event inputs absent locally cannot be silently inferred.
    # The clean source backdates a delret attachment by up to 365 days, so actual
    # event date is a material timing acceptance question despite correct math.
    gates=pd.DataFrame([
        dict(gate='A Baseline and Data Integrity',status='WARNING',finding='M0, 47 inference files, seven old panels, old reports and identity outputs preserved; current M1 hash verified. Targeted CRSP bytes/mtime/footer checked, not fresh full-file data hash.'),
        dict(gate='B Attribution and Processing Lineage',status='WARNING',finding='All18 source/formula/stage references, masks, three denominators, donor/transform parameters and financial qualification saved. 1379 momentum endpoint causes and30 missing-return event causes remain unresolved source cases, not invented errors.'),
        dict(gate='C Data Remediation',status='PASS',finding='Approved formation-company repair remains valid and unchanged; independent source/price/return arithmetic found no additional confirmed research calculation error. Earlier unapproved-policy Gate C is resolved.'),
        dict(gate='D Panel Integrity and Specification',status='FAIL',finding='All numerical, key, dimension, M3/M4/M5 and final-M1-parent checks PASS. Actual delisting event dates are unavailable while clean delret may be attached up to365 days earlier; material event-timing acceptance cannot be closed. FAIL refers to acceptance, not a claim that computed clean-row returns are wrong.'),
        dict(gate='E Reproducibility',status='WARNING',finding='Checkpointed target-year caches, source/input/output hashes and independent reconstruction retained. Full cold-start reproduction and original raw event reconstruction not performed.')])
    csv(out/'final_quality_gate_summary.csv',gates)
    js(out/'acceptance_decision.json',dict(execution_deliverables_complete=True,phase2_5_accepted=False,phase3_ready=False,phase3_authorized=False,
        blocking_issue='Actual delisting event/return timing not independently verifiable from available local clean data; material timing uncertainty remains despite arithmetic PASS.',
        confirmed_new_computation_errors=0,approved_identity_policy_gate_resolved=True,
        audit_interpretation='High legitimate missingness and explicitly unresolved source causes alone are not failures; the blocked gate is event-timing acceptance.',
        no_estimation_executed=True))
    evidence=returns_df[['t','permno','execution_date','realization_date','last_embedded_delret_date']].copy()
    csv(out/'event_timing_data_request_keys.csv',evidence)
    js(out/'remaining_source_data_request.json',dict(no_network_action_taken=True,no_WRDS_connection=True,
        required_to_close_gate_D=dict(table='crsp.stkdelists',fields=['permno','delistingdt','delret','delactiontype','delstatustype','delreasontype','delpaymenttype'],
            identifiers_file=str(D/'03_return_audit/audit_intervals.parquet'),identifier_field='permno',frequency='delisting event',
            date_start='2001-07-31',date_end='2025-12-31',purpose='Compare actual event dates with clean-row attachment dates and holding realizations; do not add delret twice.'),
        helpful_for_unresolved_price_rows=dict(table='crsp.dsf_v2 joined dated crsp.stksecurityinfohist',
            fields=['permno','dlycaldt','dlyprc','dlyclose','dlyret','dlydelflg','secinfostartdt','secinfoenddt','tradingstatusflg','primaryexch'],
            identifiers_and_dates=str(D/'02_price_audit/momentum_stock_month_attribution.parquet'),
            filter='Only UNRESOLVED_ENDPOINT_ABSENCE keys and their lag21/lag252 date neighborhoods',
            frequency='daily',purpose='Differentiate original source absence from active-status filtering and dropped missing-total-return observations.'),
        policy='Use an existing latest local event file if available; otherwise user must supply/authorize acquisition separately. Do not use legacy or connect to WRDS automatically.'))
    remediation=pd.DataFrame([
        dict(item='Formation-time current GVKEY',status='IMPLEMENTED AND REUSED',evidence='Completed identity audit and repair; not rerun',affected_universe_keys=2202,affected_M1_keys=1702,
            action='Preserve verified repaired M1 '+EXPECTED,requires_new_M1=False),
        dict(item='Momentum / warmup / annual boundaries',status='NO ADDITIONAL CONFIRMED CALCULATION ERROR',evidence='All raw price formulas/masks reproduced; production overlapping-window tests pass',affected_universe_keys=0,affected_M1_keys=0,
            action='Do not fill missing price signals or alter characteristic definitions',requires_new_M1=False),
        dict(item='872 missing labels',status='ARITHMETIC VERIFIED; EVENT TIMING SOURCE GAP',evidence='All have zero observed eligible daily total returns in original holding window;125 controls reproduced',affected_universe_keys=None,affected_M1_keys=872,
            action='Keep NaN labels; request original event dates; no extra delret',requires_new_M1=False),
        dict(item='Raw fundamental lineage',status='VERIFIED',evidence='15 source-formula missing masks and values exactly equal final repaired raw cache',affected_universe_keys=0,affected_M1_keys=0,
            action='Final M1 remains existing repaired version',requires_new_M1=False)])
    csv(out/'final_remediation_register.csv',remediation)
    final_m1=dict(panel_path=pointer['panel_path'],sha256=EXPECTED,stock_months=784100,labeled_rows=783228,months=292,characteristics=18,instruments=19,
        no_new_version_required=True,reason='Outstanding audits found no additional confirmed research calculation error; existing repaired M1 preserved.',
        final_quality_acceptance='NOT ACCEPTED: event-timing gate remains open',source_input_version='formation_current_gvkey_20261204',phase3_authorized=False)
    js(out/'final_current_M1_manifest.json',final_m1)
    js(out/'future_phase3_configuration.json',dict(execute=False,primary=dict(M1_sha256=EXPECTED,K=5,instruments=19),secondary=dict(M1_sha256=EXPECTED,K=6,instruments=19),M4_instruments=18,
        historic_K4_K8='preserve only; no rerun',reuse_M0_as_M1_estimates=False,approval_needed='Final data acceptance and explicit Phase3 execution approval'))
    def figsave(name,fn):
        p=out/name
        if p.exists():return
        fig=fn();fig.tight_layout();fig.savefig(p,dpi=140);plt.close(fig)
    def coverage():
        f=pd.read_csv(D/'02_price_audit/yearly_price_coverage.csv');fig,ax=plt.subplots(figsize=(10,4));ax.plot(f.year,f.coverage,marker='o',markersize=3);ax.axvline(2021,color='gray',linestyle='--');ax.set_ylim(.75,1);ax.set_ylabel('Price-feature coverage');ax.set_xlabel('Formation year');return fig
    def c2021():
        fig,ax=plt.subplots(figsize=(10,4));ax.barh(year2021.index,year2021.values);ax.set_xlabel('Missing-momentum stock-months in2021');return fig
    def differenceplot():
        fig,ax=plt.subplots(figsize=(10,5));ax.barh(diff.characteristic,diff.RMSE);ax.invert_yaxis();ax.set_xlabel('RMSE of standardized characteristic: M0 vs final M1');return fig
    def sampleplot():
        f=panels_df[~panels_df.model.str.contains('fixed')];fig,ax=plt.subplots(figsize=(11,4));ax.bar(f.model,f.stock_months);ax.tick_params(axis='x',rotation=25);ax.set_ylabel('Feature-valid stock-months');return fig
    figsave('price_coverage_by_year.png',coverage);figsave('2021_momentum_missing_causes.png',c2021);figsave('M0_M1_difference_RMSE.png',differenceplot);figsave('final_panel_samples.png',sampleplot)
    def md(frame):
        f=frame.copy()
        for c in f.select_dtypes(include='float').columns:f[c]=f[c].map(lambda x:f'{x:.6g}')
        return '| '+' | '.join(f.columns)+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(str(v) for v in row)+' |' for row in f.itertuples(index=False,name=None))+'\n'
    paneltable=panels_df[['model','stock_months','labeled_rows','characteristics','instruments']]
    stats=diff[['characteristic','changed_values','changed_proportion','mean_abs_difference','RMSE','max_abs_difference','mean_monthly_cross_section_correlation']]
    reporttext='''# Phase 2.5 最终完成报告

日期：2026-12-04（Asia/Shanghai）。**本轮审计、面板及可复现交付已完成；最终验收尚未通过，当前不建议批准Phase3。**

## 一、已解决与尚未解决

此前未批准公司身份政策的Gate C问题已经解决。本轮直接使用后续已批准、已完成的形成时GVKEY修复M1，不重做身份审计，也不另做两份历史报告的对账项目。当前Gate C为PASS。

本轮全部新增数值检查通过：60项结构、来源和保护检查，52项新面板特征变换独立SQL复算，15项基本面原始值与有效财报/实际形成日市值完全相同。新的计算或索引错误未被确认，因此没有再造M1版本，也没有为了提升覆盖率填补价格信号或更换定义。

重要未决项是实际退市事件日期：本地只有clean日收益中的嵌入delret，没有原始stkdelists事件表。清洗源码允许将退市收益向前回配到最长365日内的最后交易行；数值合成正确不能证明事件和标签实现时点也正确。此项重要时点不确定性尚未闭环，Gate D验收FAIL。这里的FAIL不是宣称已观察到的clean-row收益算错，而是拒绝在缺乏事件日期时签发完整时点验收。

## 二、最终M1与不可变结果

最终M1为784,100条特征股票月、783,228条有标签、292个月、18特征加常数共19 instruments。

SHA256：`'''+EXPECTED+'''`。

文件：`'''+pointer['panel_path']+'''`。

指针及hash已核验，原M0、原IPCA/Bootstrap、早期M1/稳健候选、两份历史报告、公司身份审计均保留。原M0的1000次bootstrap结果不能被当作新M1结果。

沿用形成时唯一active GVKEY、原report-date linking、年报固定六日历月滞后、已有549日陈旧规则、原18个定义、宇宙、持有时钟、收益/RF、插补和标准化。没有合格财报的字段仍NaN，按已授权M1后续规则插补，不用predecessor回填。

## 三、Momentum与价格历史

针对需要的证券、形成日和21/252交易日端点读取所需列，按年缓存。逻辑过滤为精确请求日期/证券，Parquet物理列块可能解码额外行；没有对整份1958–2025 CRSP作全文件重扫或重复profiling。FF交易日历与292个原持有时钟核对，并用全部845,691条原始股票月重现size/mom/rev值及缺失掩码。

61,591条Momentum缺失的排他主因如下，多重flags另存，不能将边际数量相加：

'''+md(reason)+'''
上市历史不足以历史securitybegdt晚于252日回看日为证据；非活跃状态保留原代码，不把说明不足的H/S等自动当作已认证退市/停牌事件。调整价格无效包括实际存在的源行但adjclose不可用；不将所有源缺失都称为研究计算错误。1,379条仍为未解释端点缺失，保留为M10类源证据不足。

2021年36,000条universe、5,661条Momentum缺失，价格特征覆盖84.275%。其中5,292条（约93.5%的当年缺失）有上市历史不足证据，122条调整价格无效、103条非活跃状态、144条未解释。低覆盖主要由新上市证券尚无252日历史解释，不能据此修改宇宙或填Momentum。

代表性2002/2008/2015/2021/2025年度边界共10个形成月，原生产raw_momentum函数在一年与两年重叠窗口中的端点/信号精确一致，年度分块截断和不足252日暖机未发现。完整日历史未逐日复制进窗口缓存；该测试按原端点公式和已核验交易日历执行。

![]('''+str(out/'price_coverage_by_year.png').replace('\\','/')+''')

![]('''+str(out/'2021_momentum_missing_causes.png').replace('\\','/')+''')

## 四、872条缺失收益与代表性区间

全部872条在原(entry,exit]窗口都没有可用的合格日总收益，保留NaN。836条在边界附近有已嵌入delret的源行，6条整个持有窗口都有已知非活跃状态，30条具体事件原因仍未解释。security termination日期仅作辅助证据，未将其当作退市收益正确入账的证明。

50个普通区间和75个证券终止区间已独立复算。75个终止区间均有区间内嵌入delret；合成式(1+ret)*(1+delret)-1逐行验证，没有再加一次退市收益。125个控制区间最大股票收益复算误差为'''+str(controls.stock_return_reproduction_error.max())+'''，RF误差为0；其中72个区间存在非全日观测，严格沿用原nanprod及至少1个有效日的标签语义，不擅自换成完整日筛选或零收益标签。

原始stkdelists的delistingdt/action/reason/payment字段在本地未找到。清洗代码最长365日回配政策的实际个案时点因此不能独立核验。所需表、字段、标识符和日期范围已在remaining_source_data_request.json及逐键文件中列明；未连接WRDS、未下载或上传数据。

## 五、18特征处理阶段追溯

全量通过紧凑列式结构保存：最新版年报及前期报告行ID、资格mask、有效float32财务输入引用、价格端点/市值缓存、原始特征、11位状态mask、市场/行业donor统计、winsor界限、均值/总体标准差，以及精确最终面板值。源字段原始值与资格掩码后有效输入分开，真实零、源缺失、经济无效、人工零、特征中位数插补、价格资格和收益标签资格分别标记。

04_lineage/lineage_storage_contract.json说明全量恢复规则；08_lineage_trace提供覆盖源缺失、人工零、真零及资格变化的确定性逐阶段示例。示例不是冒称全量冗余stage数值表。原始源值以hash固定的年报行及缓存恢复；post-median/winsor/standardized由参数恢复，浮点误差与精确存储值单列。没有重新复制整份原始数据。

全universe财报资格：qualified796,337，no_available_report43,591，no_active_gvkey5,286，stale_report477，ambiguous0，合计845,691。此前accr_bs、BM、ROE、XRD和系统性诊断保留；新增身份失效的影响通过已完成修复表和当前lineage体现，未盲目重跑旧诊断。

## 六、M0与最终M1差异

共同键精确相同，收益标签、RF、执行/实现时钟和三个价格特征保持一致。直接原始字段失效为2,202条universe、1,702条保留股票月；同月中位数/变换传播使682,065条股票月至少一个标准化值改变。后者不能被描述为682,065条原公司匹配错误。

下表给出核心指标。完整每特征的变化比例、MAE、RMSE、中位绝对差、95/99分位、最大差及月度截面相关已保存于05_M0_M1_differences。直接源修复键、间接月度变换暴露及未变月份分组报告；这些机制组不是数学上的加法分解。原缓存重构数值差异另列，最大约1.28e-6，不被称为数据错误。

'''+md(stats)+'''
![]('''+str(out/'M0_M1_difference_RMSE.png').replace('\\','/')+''')

## 七、基于最终M1的新稳健面板

'''+md(paneltable)+'''
除不可变M0外，全部本轮稳健规格都记录最终M1的版本/hash和修复后的原始缓存hash，不使用早期候选当成新M1的稳健面板。每个模型有JSON lineage、月度覆盖、三分母插补率和输出hash。

M2只对15基本面使用原始有效特征donor，同行业同月每特征n>=30，否则回退市场；不递归使用中位数填充值，保留原内部会计/XRD约定，不改变价格特征处理。

M3-A/B各有重新标准化及固定最终M1变换两版。严格A排除XRD/TXDITC/PSTK人工零，保留真零和原公式有效观察字段回退；B保留原BM内部回退。按股票月键交叉归因，真零保留数量和原因重叠单列。BM未使用的PSTKRV/PSTKL缺失不构成额外剔除。

M4与最终M1同键且保留17项值精确相同。M5只在AT有效时用真实披露研发观测作当月donor；AT缺失/无效不制造rd_at，其它17项按共同键取最终M1值。所有M5排除单独记录。

M0/M1/M2/M5还有一份四方精确共同样本比较，区别于各自全样本。未比较不同缩放或维度的Gamma_alpha范数，也没有任何新Alpha/p值。

![]('''+str(out/'final_panel_samples.png').replace('\\','/')+''')

## 八、最终质量门及可复现边界

'''+md(gates[['gate','status']])+'''
Gate A的冻结结果与生产保护检查通过；当前CRSP仅作目标读取及大小/mtime/footer指纹核验，未声称重新完成全文件数据hash。Gate B全量处理追溯已补齐，但源缺失细因仍有未解释项。Gate C已解决旧公司身份政策问题。Gate D的面板数值/结构全部通过，退市事件时点认证未闭环，故验收仍不通过。Gate E阶段缓存可恢复、源码快照与输入/输出hash可查，未执行完整冷启动或原始事件重构。

独立新面板变换最大误差为'''+str(validation['maximum_transform_error'])+'''，小于2e-5容差；原始15基本面复算误差为0。RESTATED Compustat不是严格as-reported PIT，历史复权价版本与本地Link/表头回退限制继续披露。高合法缺失本身不是失败原因。

## 九、结论与停止点

已完成本轮可用数据下的剩余审计、差异量化、全部稳健面板及验收报告，历史产物完整保留。最终M1版本未变，全部稳健规格均以其为父输入。

**Phase2.5当前可提交审阅，但不能标为无保留意见验收通过；Phase3当前不建议批准。** 先用原始退市事件记录关闭重要时点不确定性，再复核Gate D。若未来需改变原收益或事件日期约定，必须另行方法批准，不能静默修改M1或M0。

没有执行IPCA、KPS/Moving Block Bootstrap、L36、优化、五腿回归、WRDS连接、上传或commit/push，没有修改原始数据或生产代码。至此停止，等待用户下一步明确指示。
'''
    save(out/'phase2_5_final_report_cn.md',reporttext)
    # Final pointer is additive: preserve the earlier reports and manifests.
    js(O/'PHASE2_5_FINAL_OUTPUTS.json',dict(date='2026-12-04 Asia/Shanghai',report=str(out/'phase2_5_final_report_cn.md'),M1_manifest=str(out/'final_current_M1_manifest.json'),
        panels=str(D/'06_panels/robustness_panel_lineage_manifest.json'),quality_gates=str(out/'final_quality_gate_summary.csv'),accepted=False,phase3_authorized=False))
    checkpoint('Final Completion交付完成；事件时点验收未通过；Phase3未授权','停止。下一步先取得/定位原始退市事件表并按remaining_source_data_request.json定向核验真实事件日期与持有实现时点；未获新指示不运行估计或Bootstrap。')
    done('09_final_report',dict(deliverables_complete=True,acceptance='NOT PASSED: material event-timing evidence gap',phase3_authorized=False))
    # Small footer fingerprint instead of a quota-expensive full CRSP rehash.
    with CRSP.open('rb') as f:
        f.seek(-8,2);last=f.read(8);length=int.from_bytes(last[:4],'little');f.seek(-(length+8),2);footer=hashlib.sha256(f.read(length+8)).hexdigest()
    rootinputs=json.loads((R/'results/independent_ipca_alpha/phase2/data_version_manifest.json').read_text())
    crsp_reference=next(x for x in rootinputs if x['dataset']=='crsp')
    first_target=json.loads((D/'01_targeted_cache/price_endpoints/2000.json').read_text())
    assert CRSP.stat().st_size==first_target['source_bytes'] and CRSP.stat().st_mtime_ns==first_target['source_mtime_ns']
    files=[dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(D.rglob('*')) if p.is_file() and p.name!='final_reproducibility_manifest.json' and 'mplconfig' not in p.parts]
    js(D/'final_reproducibility_manifest.json',dict(date='2026-12-04 Asia/Shanghai',outputs=files,final_M1=final_m1,
        input_sources=dict(annual=dict(path=str(DATA/'Compustat/clean/comp_funda.parquet'),sha256=sha(DATA/'Compustat/clean/comp_funda.parquet')),
            link=dict(path=str(DATA/'Compustat/link.parquet'),sha256=sha(DATA/'Compustat/link.parquet')),
            ff=dict(path=str(DATA/'CRSP/ff_factors_daily.parquet'),sha256=sha(DATA/'CRSP/ff_factors_daily.parquet')),
            security_history=dict(path=str(DATA/'Compustat/raw/crsp_secinfo.parquet'),sha256=sha(DATA/'Compustat/raw/crsp_secinfo.parquet')),
            CRSP=dict(path=str(CRSP),bytes=CRSP.stat().st_size,mtime_ns=CRSP.stat().st_mtime_ns,footer_sha256=footer,
                prior_verified_full_file_sha256=crsp_reference['sha256'],fresh_full_file_hash_performed=False)),
        current_code=dict(path=str(Path(__file__).relative_to(R)),sha256=sha(__file__)),full_cold_start_tested=False,
        independent_validation=validation,phase2_5_accepted=False,phase3_authorized=False,
        restrictions=dict(no_estimation=True,no_bootstrap=True,no_raw_or_production_writes=True,no_upload_commit_push=True)))
    print('Final deliverables saved. Numerical checks PASS; final acceptance blocked by original delisting-event timing evidence. STOP, no Phase3.',flush=True)

if __name__=='__main__':
    stages={'price_reads':price_reads,'prices':prices,'return_reads':return_reads,'returns':returns,'lineage':lineage,'differences':differences,'panels':panels,'validate':validate,'trace_examples':trace_examples,'report':report}
    p=argparse.ArgumentParser();p.add_argument('stage',choices=list(stages));a=p.parse_args()
    folders={'prices':'02_price_audit','returns':'03_return_audit','lineage':'04_lineage','differences':'05_M0_M1_differences','panels':'06_panels','validate':'07_quality_gate','trace_examples':'08_lineage_trace','report':'09_final_report'}
    completed=D/folders.get(a.stage,'__none__')/'manifest.json'
    if completed.exists():
        manifest=json.loads(completed.read_text())
        for item in manifest['outputs']:assert sha(R/item['path'])==item['sha256'],item['path']
        print('SKIP verified completed stage:',a.stage)
    else:stages[a.stage]()
