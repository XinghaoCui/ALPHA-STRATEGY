"""Use frozen audits to prepare two independent return eligibility scenarios."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from integrate_final_inventory import ROOT, DATA, sha

sys.stdout.reconfigure(encoding='utf-8')
BASE = ROOT/'results/independent_ipca_alpha/phase2_5_missing_data'
PREV = BASE/'final_source_integration_20261204'
OUT = BASE/'final_return_eligibility_20261204'
KEY = ['permno','formation_date']
TRAITS = 'size mom rev bm gp ag accr lev ep roe roa cfo_at ato pm capx_at issuance accr_bs rd_at'.split()


def write(name, value):
    (OUT/name).write_text(value,encoding='utf-8')


def dump(name, value):
    write(name,json.dumps(value,ensure_ascii=False,indent=2,default=str))


def read(name):
    return pd.read_parquet(PREV/f'{name}.parquet')


def audit_crossings(bridge):
    events = read('delisting_full_reconciliation')
    terminal = read('embedded_terminal_reconciliation')
    assert len(bridge) == 784100 and not bridge.duplicated(KEY).any()
    windows = bridge.dropna(subset=['execution_date','realization_date']).sort_values('realization_date')
    for date, field in [('delistingdt','event_window'),('clean_proxy_date','proxy_window')]:
        subset = events[events[date].notna()][['event_row','permno',date]].sort_values(date)
        joined = pd.merge_asof(subset,windows[KEY+['execution_date','realization_date']],
                               left_on=date,right_on='realization_date',by='permno',direction='forward')
        joined[field] = joined.formation_date.where(joined[date].gt(joined.execution_date))
        events[field] = events.event_row.map(joined.set_index('event_row')[field])
    present = events.event_window.notna() | events.proxy_window.notna()
    cross = events[present & ~events.event_window.eq(events.proxy_window)].copy()
    assert set(cross.event_row)==set(events.loc[events.crosses_holding_boundary,'event_row'])
    cross = cross.merge(terminal[['terminal_row','prc','prcflg','adjclose']],on='terminal_row',how='left',validate='m:1')
    cross['certified_replacement'] = np.nan
    cross['boundary_evidence'] = 'Filtered delivered event snapshot, all M1 windows; production raw eligibility demonstrated only where separately checked'
    p = DATA/'Supplement_data_IPCA/crsp_daily_raw.rar'
    archived=[]
    for m in pd.period_range('2021-09','2022-07',freq='M'):
        command=[r'C:\Program Files\WinRAR\UnRAR.exe','p','-inul','-cfg-','-p-',str(p),f'{m}.parquet']
        member=subprocess.run(command,capture_output=True,check=True).stdout
        table=pq.read_table(pa.BufferReader(member),columns=['permno','date','ret','prc','prcflg','delflg'])
        block=table.to_pandas().query('permno==90507')
        archived.append(block)
    raw=pd.concat(archived,ignore_index=True)
    raw.to_csv(OUT/'90507_eligible_archive_rows.csv',index=False)
    hit = cross[cross.permno.eq(90507)].iloc[0]
    last = raw.loc[raw.delflg.ne('Y'),'date'].max()
    assert last==hit.clean_proxy_date==pd.Timestamp('2021-09-22') and hit.proxy_days==301
    item=bridge[bridge.permno.eq(90507)&bridge.formation_date.eq(hit.proxy_window)].iloc[0]
    cross['last_eligible_raw_date']=pd.NaT
    cross.loc[cross.permno.eq(90507),'last_eligible_raw_date']=last
    cross['original_stock_return']=cross.apply(lambda r: bridge.loc[bridge.permno.eq(r.permno)&bridge.formation_date.eq(r.proxy_window),'raw_stock_return'].iloc[0] if pd.notna(r.proxy_window) else np.nan,axis=1)
    cross['counterfactual_without_delret']=(1+cross.original_stock_return)/(1+cross.embedded_delret).where(cross.embedded_delret.ne(-1))-1
    cross.to_csv(OUT/'cross_window_delisting_audit.csv',index=False)
    return cross,item


def write_queries(extended, detailed, cross, source_evidence):
    calendar=pd.DatetimeIndex(pd.read_parquet(DATA/'CRSP/ff_factors_daily.parquet',columns=['date']).date)
    coverage=read('security_date_holding_coverage')
    last = read('embedded_terminal_reconciliation')[['permno','terminal_formation_date','date']].rename(columns={'terminal_formation_date':'formation_date','date':'terminal_date'})
    last=last.dropna(subset=['formation_date']).groupby(KEY,as_index=False).terminal_date.max()
    detail=coverage.merge(detailed[KEY+['audit_group','unavailable_candidate']],on=KEY,how='inner',validate='m:1')
    detail=detail.merge(last,on=KEY,how='left',validate='m:1')
    detail=detail[detail.market_session|detail.raw_rows.gt(0)].copy()
    # For other anomalies, request only unresolved/omitted rows, entry/exit,
    # multi-session returns, and the next observed row after a gap.
    detail=detail.sort_values(KEY+['date'])
    gap=(~detail.clean_present|detail.raw_rows.ne(1)|detail.dlyret.isna())
    after_gap=gap.groupby([detail.permno,detail.formation_date]).shift(1).fillna(False).astype(bool)
    focal=detail.entry_day|detail.planned_exit_day|gap|after_gap|detail.dlyretdurflg.str.fullmatch(r'P[1-9]',na=False)
    other=detail.audit_group.eq('other_anomaly')&(detail.inside_holding|detail.entry_day|after_gap)&focal
    # Conditional terminal-path request. Known 643 previously certified terminations excluded.
    terminal=detail.audit_group.eq('terminal_candidate')&detail.date.le(detail.terminal_date)&(detail.inside_holding|detail.entry_day)
    terminal_noncertified=terminal&detail.permno.ne(90507)
    terminal_missing=terminal_noncertified&(~detail.raw_rows.eq(1)|detail.dlyret.isna()|~detail.history_rows.eq(1)|detail.entry_day|~detail.clean_present)
    terminal_gaps=terminal_noncertified&(~detail.clean_present|detail.entry_day)
    targets=[]
    def add(frame,batch):
        for r in frame.itertuples():
            targets.append(dict(batch=batch,permno=r.permno,formation_date=r.formation_date,date=r.date,
                                raw_presence='PRESENT' if r.raw_rows==1 else ('DUPLICATE' if r.raw_rows>1 else 'ABSENT'),
                                need='MISSING_FIELDS_AND_ALIGNMENT_ANCHORS' if r.raw_rows==1 else 'MISSING_OR_AMBIGUOUS_RAW_ROW'))
    add(detail[other],'core_holdings')
    add(detail[terminal_missing & detail.unavailable_candidate],'core_terminal_gap')
    add(detail[terminal_missing & ~detail.unavailable_candidate],'conditional_terminal_path')
    # Matching the last eligible September record does not establish the rest of this path.
    r=cross[cross.permno.eq(90507)].iloc[0]
    dates=calendar[(calendar>=r.proxy_execution_date)&(calendar<=r.delamtdt)]
    dates=dates.union(pd.DatetimeIndex([r.delistingdt,r.delamtdt,r.deldlydt]).dropna())
    for date in dates:
        targets.append(dict(batch='90507',permno=90507,formation_date=r.proxy_window,date=date,
                            raw_presence='NO_UNFILTERED_DELIVERY',need='MISSING_OR_AMBIGUOUS_RAW_ROW'))
    targets=pd.DataFrame(targets).drop_duplicates()
    targets.to_csv(OUT/'incremental_source_request_keys.csv',index=False,date_format='%Y-%m-%d')
    date_block="""SELECT e.*
FROM crsp.stkdelists AS e
WHERE e.delistingdt >= DATE '1957-12-01'
  AND e.delistingdt < DATE '2026-01-01';
"""
    write('stkdelists_full_frozen_clean_bounds.sql','-- Confirm CIZ schema first. Original download start through frozen raw archive cutoff.\n'+date_block)
    def sql_for(name, frame):
        # Use exact distinct days to avoid expanding sparse windows and multiplying rows.
        core=frame[['permno','date','need']].drop_duplicates()
        # A complete-row requirement dominates a metadata-only request for the same day.
        core=core.sort_values('need',ascending=False).drop_duplicates(['permno','date'])
        def coalesce(data):
            records=[]
            for key,g in data.groupby('permno'):
                distinct=sorted(set(g.date))
                a=b=distinct[0]
                for d in distinct[1:]:
                    if d-b>pd.Timedelta(days=1):
                        records.append((key,a,b));a=d
                    b=d
                records.append((key,a,b))
            return ',\n'.join(f"({p},DATE '{a.date()}',DATE '{b.date()}')" for p,a,b in records)
        def cte(rows):return 'WITH w(permno,first_date,last_date) AS (VALUES\n'+coalesce(rows)+'\n)\n'
        queries=['-- Run schema_discovery.sql first. Verify actual catalog names and flag definitions.\n-- Record actual query SQL/time/release, duplicates and NULLs.']
        for kind,g in core.groupby('need'):
            columns=('d.permno,d.dlycaldt,d.dlyret,d.dlyprc,d.dlyprevdt,d.dlyprevprcflg,d.dlyretmissflg,d.dlycumfacpr,d.dlyclose'
                     if kind=='MISSING_FIELDS_AND_ALIGNMENT_ANCHORS' else
                     'd.permno,d.dlycaldt,d.dlyret,d.dlyprc,d.dlyclose,d.dlydelflg,d.dlyprevdt,d.dlyprevprc,d.dlyprevprcflg,d.dlyretdurflg,d.dlyretmissflg,d.dlyprcflg,d.dlycumfacpr,d.dlyvol')
            queries.append(cte(g)+f'SELECT {columns} FROM crsp.dsf_v2 d\nWHERE EXISTS (SELECT 1 FROM w WHERE d.permno=w.permno AND d.dlycaldt BETWEEN w.first_date AND w.last_date);')
        queries.append(cte(core)+"SELECT h.* FROM crsp.stksecurityinfohist h\nWHERE EXISTS (SELECT 1 FROM w WHERE h.permno=w.permno AND h.secinfostartdt<=w.last_date AND (h.secinfoenddt>=w.first_date OR h.secinfoenddt IS NULL));")
        write(name,'\n\n'.join(queries)+'\n')
        return dict(days=len(core),securities=core.permno.nunique(),fields_only_days=int(core.need.eq('MISSING_FIELDS_AND_ALIGNMENT_ANCHORS').sum()))
    stats=sql_for('daily_incremental_core.sql',targets[targets.batch.ne('conditional_terminal_path')])
    conditional=sql_for('daily_incremental_conditional_terminal.sql',targets[targets.batch.eq('conditional_terminal_path')])
    shutil.copyfile(ROOT/'research/ipca_alpha/missing_data/final_holding_source_supplement_20261204/schema_discovery.sql',OUT/'schema_discovery.sql')
    dump('incremental_source_request.json',dict(status='PREPARED_NOT_EXECUTED',source_evidence=source_evidence,
        required_event=dict(sql='stkdelists_full_frozen_clean_bounds.sql',actual_range=['1957-12-01','2025-12-31'],
                            reason='Unfiltered events for all securities and the frozen raw archive production bounds. Partial earlier export was action-filtered and ends Dec30; preserve the complete new extract to reconcile source versions.'),
        daily_core=dict(sql='daily_incremental_core.sql',**stats),
        daily_conditional=dict(sql='daily_incremental_conditional_terminal.sql',**conditional,
          execute_only_if='Approved acceptance requires source-level certification beyond matched clean path plus event. No automatic broad download.'),
        exact_key_map='incremental_source_request_keys.csv',schema_sql='schema_discovery.sql',
        prior_raw_data_request='Obtain actual executed 239-security SQL, release and schema metadata first. Already qualified source rows and the 643 certified termination keys are excluded from blanket requests.',
        archive_destination=str(ROOT/'research_data/ipca_alpha/supplements/final_return_eligibility_20261204'),
        sql_conditions='No status or stock pool predicates, no dedup, preserve original rows and NULLs. Missing fields/models are not fabricated.',
        future_event_policy='Later release 2026 events require separate sensitivity review. Not part of frozen clean cutoff or a new look-ahead rule.',
        no_auto_WRDS=True))
    return stats,conditional


def distribution(panel, registry):
    source=ds.dataset(DATA/'CRSP/crsp_clean_daily.parquet')
    formation=pd.DatetimeIndex(panel.formation_date.unique())
    attrs=[]
    cache=BASE/'final_completion_20261204/01_targeted_cache/formation_ME'
    for year in sorted(set(formation.year)):
        dates=formation[formation.year==year]
        a=source.to_table(columns=['permno','date','siccd','exchcd'],filter=ds.field('date').isin(dates)).to_pandas()
        cap=pd.read_parquet(cache/f'{year}.parquet',columns=['permno','date','mktcap'])
        attrs.append(a.merge(cap,on=['permno','date'],how='left',validate='1:1'))
    attr=pd.concat(attrs).rename(columns={'date':'formation_date'})
    x=panel[KEY+['label_available','raw_stock_return','excess_return']+TRAITS].merge(
        registry[KEY+['candidate_B_unavailable','terminal_components','event_types','delivered_events_in_window']],on=KEY,validate='1:1')
    x=x[x.label_available].merge(attr,on=KEY,how='left',validate='1:1')
    x['sic2']=(x.siccd//100).astype('Int64').astype('string').fillna('UNKNOWN')
    x['exchcd']=x.exchcd.astype('Int64').astype('string').fillna('UNKNOWN')
    rank=x.groupby('formation_date').mktcap.rank(pct=True,method='average')
    x['mktcap_quintile']=np.ceil(rank*5).astype('Int64').astype('string').fillna('UNKNOWN')
    x['delisting_evidence']=np.where(x.terminal_components.gt(0),'EMBEDDED',np.where(x.delivered_events_in_window.gt(0),'EVENT_WITHOUT_COMPONENT','NONE_IN_AVAILABLE_SOURCE'))
    x['event_types']=x.event_types.fillna('').replace('','UNAVAILABLE_OR_NONE')
    x['scenario_group']=np.where(x.candidate_B_unavailable,'B_EXCLUDED','B_RETAINED')
    counts=x.groupby('formation_date').candidate_B_unavailable.agg(A='size',B_excluded='sum')
    counts['B']=counts.A-counts.B_excluded
    counts.to_csv(OUT/'label_selection_monthly.csv')
    counts.groupby(counts.index.year).sum().to_csv(OUT/'label_selection_annual.csv',index_label='year')
    x.groupby('scenario_group')[TRAITS].mean().T.assign(
        standardized_mean_difference=lambda f:(f.B_EXCLUDED-f.B_RETAINED)/x[TRAITS].std()).to_csv(OUT/'label_selection_18_traits.csv',index_label='characteristic')
    dimensions=[]
    for name in ['sic2','exchcd','mktcap_quintile','delisting_evidence','event_types']:
        g=x.groupby([name,'scenario_group']).size().unstack(fill_value=0).reset_index().rename(columns={name:'value'})
        g['dimension']=name;g['excluded_share_within_category']=g.B_EXCLUDED/(g.B_EXCLUDED+g.B_RETAINED);dimensions.append(g)
    pd.concat(dimensions,ignore_index=True).to_csv(OUT/'label_selection_dimensions.csv',index=False)
    samples={'A':x,'B':x[~x.candidate_B_unavailable],'B_EXCLUDED':x[x.candidate_B_unavailable]}
    tails=[]
    for name,g in samples.items():
        for c in ['raw_stock_return','excess_return']:
            v=g[c];tails.append(dict(scenario=name,measure=c,n=len(v),mean=v.mean(),sd=v.std(),
                min=v.min(),p01=v.quantile(.01),p05=v.quantile(.05),median=v.median(),p95=v.quantile(.95),
                p99=v.quantile(.99),max=v.max(),below_minus30pct=int(v.lt(-.3).sum()),above_30pct=int(v.gt(.3).sum())))
    pd.DataFrame(tails).to_csv(OUT/'label_selection_return_distribution.csv',index=False)
    return counts, x, pd.DataFrame(tails)


def main():
    OUT.mkdir(exist_ok=True)
    previous=json.loads((PREV/'reproducibility_manifest.json').read_text(encoding='utf-8'))
    for f in previous['files']:
        assert sha(ROOT/f['path'])==f['sha256'],f['path']
    config=json.loads((PREV/'phase3_execution_config.json').read_text(encoding='utf-8'))
    current=Path(config['current_panel']['path'])
    digest=sha(current);assert digest==config['current_panel']['sha256']
    sources=json.loads((PREV/'data_registry.json').read_text(encoding='utf-8'))['delivered']
    source_names={Path(r['source']).name for r in sources if 'Supplement_data_IPCA' in r['source']}
    actual={p.name for p in (DATA/'Supplement_data_IPCA').rglob('*') if p.is_file()}
    assert actual==source_names
    inventory=[]
    for r in sources:
        if 'Supplement_data_IPCA' not in r['source']:continue
        p=Path(r['source']); assert p.stat().st_size==r['bytes'] and p.stat().st_mtime_ns==r['modified_ns']
        if r.get('backup'): assert sha(r['backup'])==r['sha256']
        inventory.append(dict(file=p.name,sha256=r['sha256'],backup=r.get('backup'),prior_duplicate=r.get('duplicate_sha256_path'),formal_status=r['formal_status']))
    panel=pd.read_parquet(current)
    bridge=read('all_m1_event_window_bridge')
    detail=read('holding_return_final_reconciliation')
    rem=pd.read_csv(PREV/'remediation_register.csv',parse_dates=['formation_date'])
    flags=rem.pivot_table(index=KEY,columns='status',values='issue',aggfunc='size',fill_value=0).gt(0)
    flags=flags.rename(columns={'NUMERIC_DIAGNOSTIC_PENDING_SOURCE_VERSION_AND_COVERAGE':'truncation_candidate',
                               'UNAVAILABLE_POLICY_REVIEW_ONLY':'unavailable_candidate','METHOD_APPROVAL_REQUIRED':'method_issue'})
    detail=detail.merge(flags.reset_index(),on=KEY,how='left',validate='1:1')
    for field in ['truncation_candidate','unavailable_candidate','method_issue']:
        detail[field]=detail[field].eq(True)
    assert detail.truncation_candidate.sum()==44 and detail.unavailable_candidate.sum()==257
    assert (detail.truncation_candidate&detail.unavailable_candidate).sum()==44
    cross,case=audit_crossings(bridge)
    assert len(cross)==1
    registry=bridge.merge(detail.drop(columns=bridge.columns.intersection(detail.columns).difference(KEY)),on=KEY,how='left',validate='1:1')
    audited=registry.audit_group.isin(['other_anomaly','terminal_candidate','original_missing'])
    registry['eligibility_class']='VERIFIED'
    registry['verification_scope']='CLEAN_STRUCTURE_AND_AVAILABLE_EVENT_SCREEN'
    registry['remaining_evidence']='No affirmative issue in available scope. Full unfiltered event export needed to exclude uncovered actions.'
    registry.loc[registry.economic_class.eq('A'),'eligibility_class']='VALID_TERMINATION'
    registry.loc[registry.economic_class.eq('A'),'verification_scope']='PREVIOUS_EVENT_AND_CLEAN_PATH_CERTIFICATION'
    registry.loc[audited,'eligibility_class']='UNVERIFIABLE_HOLDING_RETURN'
    registry.loc[audited,'verification_scope']='TARGETED_CLEAN_AND_PARTIAL_SOURCE'
    registry.loc[audited,'remaining_evidence']='Unfiltered export provenance and exact previous-date and return-span checks remain, or post-entry returns are absent.'
    entry=(registry.audit_group.eq('other_anomaly')&~registry.entry_trade_flag.eq('TR'))|registry.assessment_final.str.startswith(('ENTRY_ON_OR_AFTER','ORIGINAL_POOL_INELIGIBLE'),na=False)
    registry.loc[entry,'eligibility_class']='UNVERIFIABLE_ENTRY'
    registry.loc[entry,'remaining_evidence']='Entry execution evidence fails or is incomplete at the required date. Retain existing formation key.'
    aligned=registry.audit_status.eq('EVENT_AND_CLEAN_PATH_AGREE_RAW_UNVERIFIED')
    registry.loc[aligned,'remaining_evidence']='Event/date/component and clean path agree. Raw history to terminal is incomplete; policy review of acceptable certification scope remains.'
    registry.loc[aligned,'verification_scope']='MATCHED_EVENT_AND_CONTIGUOUS_CLEAN_PATH_RAW_PENDING'
    registry.loc[registry.method_issue.eq(True),'eligibility_class']='METHODOLOGY_AMBIGUITY'
    registry.loc[registry.method_issue.eq(True),'remaining_evidence']='301-day return attachment crosses holding window. Filtered archive ends 2021-09-22. Actual executable exit and correct economic attribution unresolved.'
    registry.loc[registry.truncation_candidate.eq(True),'remaining_evidence']='Daily product and available overlap support suspected truncation. Require actual source release/SQL, dated price anchors and unfiltered event/version reconciliation.'
    registry['candidate_B_unavailable']=registry.unavailable_candidate.eq(True)
    registry['candidate_A_label_available']=registry.label_available
    registry['candidate_B_label_available']=registry.label_available&~registry.candidate_B_unavailable
    registry['pending_terminal_policy_review']=aligned
    registry['approved_label_change']=False
    registry.to_parquet(OUT/'final_return_eligibility_registry.parquet',index=False)
    selected=registry[registry.candidate_B_unavailable|registry.truncation_candidate.eq(True)]
    selected[KEY+['execution_date','realization_date','audit_group','previous35','truncation_candidate',
        'unavailable_candidate','eligibility_class','audit_status','entry_trade_flag','exit_trade_flag',
        'raw_days_present','raw_holding_sessions','raw_finite_returns','raw_clean_overlap','raw_clean_differences',
        'finite_raw_return_without_clean','matched_event_components','event_types','diagnostic_delta','remaining_evidence']].to_csv(OUT/'return_candidate_overlap.csv',index=False)
    core,conditional=write_queries(selected,detail,cross,inventory)
    paths={}
    for label in ['A','B']:
        dest=OUT/f'M1_candidate_{label}.parquet'
        if label=='A':
            shutil.copyfile(current,dest)
            assert sha(dest)==digest
        else:
            b=panel.copy()
            mask=pd.MultiIndex.from_frame(b[KEY]).isin(pd.MultiIndex.from_frame(selected[KEY]))
            assert int(mask.sum())==257 and b.loc[mask,'label_available'].all()
            b.loc[mask,['raw_stock_return','excess_return']]=np.nan
            b.loc[mask,'label_available']=False
            b.to_parquet(dest,index=False)
            actual_b=pd.read_parquet(dest)
            fixed=panel.columns.difference(['raw_stock_return','excess_return','label_available'])
            pd.testing.assert_frame_equal(panel[fixed],actual_b[fixed],check_exact=True)
            pd.testing.assert_frame_equal(panel.loc[~mask],actual_b.loc[~mask],check_exact=True)
            assert actual_b.label_available.sum()==782971 and sha(current)==digest
            selected[KEY+['raw_stock_return','eligibility_class','remaining_evidence']].assign(new_label_available=False,new_raw_stock_return=np.nan,new_excess_return=np.nan).to_csv(OUT/'candidate_B_label_changes.csv',index=False)
        paths[label]=dict(path=str(dest),sha256=sha(dest),rows=len(panel),labeled_rows=int(registry[f'candidate_{label}_label_available'].sum()),approved=False)
    monthly,x,tails=distribution(panel,registry)
    nmonths=int(monthly.B_excluded.gt(0).sum())
    event_groups=x[x.candidate_B_unavailable].delisting_evidence.value_counts().to_dict()
    extremes=tails[tails.measure.eq('raw_stock_return')].set_index('scenario')
    write('label_selection_bias_report.md',f"""# 收益标签资格与选择偏差

A 保留783,228个有效标签，B保留782,971个，两个候选都保留784,100条形成记录与292个月。B排除涉及{nmonths}个月，单月最多{monthly.B_excluded.max()}条。A为当前M1逐字节复制，因为没有达到充分证据门槛的计算修正。B的257条是目前有具体执行、持有或归属证据缺口的有标签键，仍有44条优先截断候选可随补件获得重裁决。2,724条同日事件与clean路径相符、但原始路径证据仍不足的终止候选保留为待解决覆盖问题，未被B自动删去或认证。

B排除组的退市证据构成为 {event_groups}。排除组既有原始收益均值 {extremes.loc['B_EXCLUDED','mean']:.4%}，整体A均值 {extremes.loc['A','mean']:.4%}，B均值 {extremes.loc['B','mean']:.4%}。A低于−30%的标签 {extremes.loc['A','below_minus30pct']} 条，B为 {extremes.loc['B','below_minus30pct']} 条。行业为形成日二位SIC，交易所为形成日exchcd，市值为当月有标签观察的形成日市值分位，未知单列。详见 label_selection_dimensions.csv、label_selection_18_traits.csv、label_selection_return_distribution.csv 及月度、年度对照。

退市、停牌、转板和形成后资格变化会改变收益可观察性，排除可能改变尾部、行业、市值和特征暴露。B明确了哪些标签不应用于估计，但排除并不消除样本选择偏差。审批需接受可审计的因果判定规则与目标估计样本，后续若补件恢复可靠标签可重新审查，不按显著性选择。
""")
    dump('candidate_panel_manifest.json',dict(current=config['current_panel'],candidates=paths,
         overlap=dict(truncation=44,unavailable=257,intersection=44,union=257,other_anomaly=255,terminal_candidate=2,original_missing=0),
         changes=dict(A=0,B=257,columns=['raw_stock_return','excess_return','label_available']),formation_features_exact=True,
         future_sync='Only approved label columns/availability on M2–M5 common keys and estimation samples. Preserve all formation inputs, donors and transformations.',
         previous_reproducibility_sha256=sha(PREV/'reproducibility_manifest.json'),previous_outputs_reverified=len(previous['files'])))
    gate=dict(Gate_D='FAIL',phase3_ready=False,execute=False,gates={'A':'PASS','B':'WARNING','C':'WARNING','D':'FAIL','E':'WARNING'},
              reasons=['Incomplete event universe and CIZ release metadata','90507 holding attribution/execution ambiguity',
                       'Unresolved source coverage in B-retained terminal candidate group','No approval for a new label availability policy'])
    dump('final_quality_gate_summary.json',gate)
    config.update(gate_D_status_file=str(OUT/'final_quality_gate_summary.json'),execute=False,approved_K=[],explicit_user_execution_approval=False)
    dump('phase3_execution_config.json',config)
    write('FINAL_ACCEPTANCE_DECISION.md',f"""# 最终验收决策待审批

当前 Gate D FAIL，M1继续冻结。A无经证实可数值修复，B是257条标签不可用的候选，尚未批准成为正式样本。44条全部在257条内，257=255其他异常+2终止候选，原872条缺失无交集。逐键原因与已有证据见CSV及注册表。注册表 VERIFIED 指当前clean结构及可用事件核验范围，未获得原始冷启动认证。

全784,100窗口按(entry,realization]独立重算交付事件与clean附着归属，发现同类跨窗口1例。90507于2021-08-31形成，2021-09-01执行，计划2021-10-01退出。最后合格原始交易和clean附着均为2021-09-22。原日收益−0.0497%，退市收益0.4890%，合成日收益约0.4391%。正式退市2022-07-20，DelAmtDt为2022-07-21。归档的2021-09至2022-07仅9月有该证券记录，后续归档缺行受股票池筛选。相隔301天，已验证回挂机制但计划退出无法认证。原标签{case.raw_stock_return:.6%}，移除分量反事实{cross.counterfactual_without_delret.iloc[0]:.6%}，该值不可作正式替代，B保留其形成观察且将标签置空。

Gate A PASS（冻结与哈希）；B WARNING（逐键来源有剩余缺口）；C WARNING（修复与资格需批准）；D FAIL；E WARNING（可复现当前核验，未冷启动认证）。L36独立保留，RESTATED、历史复权和链接版本限制继续披露。

明确的收益资格政策可以成为Gate D通过条件。仍须完成全量事件及差额核验，处理保留样本的重大归属风险，确认哪些无法构造的键允许排除，并接受披露的样本选择风险。B当前单独不足以通过。仅在数据验收与用户批准后，更新估计配置、同步各规格共同键标签及估计样本。形成特征、donor、winsorization、标准化不参与标签修复。

差额查询核心{core['days']}个证券日，其中{core['fields_only_days']}个仅补缺失字段和对齐锚点。条件性终止路径查询{conditional['days']}个证券日，仅在验收标准要求额外原始认证时执行。未自动连接WRDS。
""")
    command='.venv_ipca\\Scripts\\python.exe research/ipca_alpha/estimate_panel_ipca.py'
    pre=[]; future=[]
    for name,info in paths.items():
        for k in [5,6]:
            base=f'{command} --panel "{info["path"]}" --panel-sha256 {info["sha256"]} --K {k} --model both --identification audited-l18 --seeds 0 101 202 --tol 1e-8 --max-iter 2000'
            pre.append(base)
            future.append(base+f' --output-root "results/independent_ipca_alpha/phase3_M1_{name}_K{k}" --acceptance "{OUT/"phase3_execution_config_approved.json"}" --execute')
    write('PHASE3_HANDOFF.md','# Phase 3 交接\n\nGate D FAIL，当前M1冻结。选择并批准一个候选且更新通过的验收配置后，才执行对应K5主规格和K6稳健性规格。命令使用现有识别及归一化，双方模型均运行。L36独立。\n\n## 可执行只读预检\n\n```powershell\n'+'\n'.join(pre)+'\n```\n\n## 通过验收并在新配置中批准所选面板和K后使用\n\n以下正式命令当前不具备执行条件。批准的配置须包含选定面板绝对路径和SHA256、approved_K=[5,6]、execute=true、explicit_user_execution_approval=true，并引用独立PASS Gate D及phase3_ready=true。\n\n```powershell\n'+'\n'.join(future)+'\n```\n')
    output_files=[dict(file=p.name,sha256=sha(p),bytes=p.stat().st_size) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='reproducibility_manifest.json']
    dump('reproducibility_manifest.json',dict(files=output_files,script_sha256=sha(__file__),historical_outputs_verified=len(previous['files']),M1_sha256=sha(current),no_real_fit=True))
    print(dict(outputs=len(output_files)+1,core=core,conditional=conditional,candidate_B=int(registry.candidate_B_label_available.sum()),out=str(OUT)),flush=True)


if __name__=='__main__':
    main()
