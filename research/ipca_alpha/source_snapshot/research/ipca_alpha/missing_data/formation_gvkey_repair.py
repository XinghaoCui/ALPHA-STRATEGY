"""Approved formation-time company eligibility audit and isolated M1 repair.

Never scans CRSP, fits a model, or writes any production/raw/baseline file.
Stages have explicit manifests; existing outputs are compared, never overwritten.
"""
from pathlib import Path
import argparse
import hashlib
import io
import json
import sys
import numpy as np
import pandas as pd
import duckdb

R=Path(__file__).resolve().parents[3]
C=Path(__file__).parent
O=R/'results/independent_ipca_alpha/phase2_5_missing_data'
D=O/'formation_current_gvkey_20261204'
DATA=Path(r'E:\Alpha lab data\Data\Data')
KEY=['t','permno']
N='size mom rev bm gp ag accr lev ep roe roa cfo_at ato pm capx_at issuance accr_bs rd_at'.split()
FUND=N[3:]
FIELDS='ceq seq at sale cogs ni oancf lt pstk txditc ib capx xrd act che lct txp dlc dp csho ajex'.split()

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()

def save(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if isinstance(data,str):data=data.encode('utf-8')
    if p.exists():
        if p.read_bytes()!=data:raise RuntimeError('Refuse different existing output: '+str(p))
        return
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_bytes(data);tmp.replace(p)

def csv(p,df):save(p,df.to_csv(index=False))
def js(p,x):save(p,json.dumps(x,ensure_ascii=False,indent=2,default=str))
def parq(p,df):
    b=io.BytesIO();df.to_parquet(b,index=False,compression='zstd');save(p,b.getvalue())

def load_panel(p):
    f=pd.read_parquet(p)
    return f.drop(columns='t',errors='ignore').rename(columns={'formation_date':'t'})

def mark(stage,details):
    save(D/stage/'executed_code.py.txt',Path(__file__).read_bytes())
    files=[dict(path=str(p.relative_to(R)),sha256=sha(p),bytes=p.stat().st_size)
           for p in sorted((D/stage).glob('*')) if p.is_file() and p.name!='manifest.json']
    js(D/stage/'manifest.json',dict(date='2026-12-04 Asia/Shanghai',stage=stage,code_sha256=sha(__file__),details=details,outputs=files))

def audit():
    out=D/'01_identity_audit'
    src=pd.read_parquet(O/'pre_imputation_characteristics.parquet')
    cached=pd.read_parquet(O/'accounting_component_disclosure.parquet')
    assert src[KEY].equals(cached[KEY]) and not src.duplicated(KEY).any()
    sys.path.insert(0,str(R/'research/ipca_alpha'));sys.path.insert(0,str(R))
    from data_adapter import bind
    dl=bind()
    source=DATA/'Code/_compustat/02_build_link.py'
    text=source.read_text(encoding='utf-8-sig')
    # Static source inspection only: never import or execute raw-data writers.
    assert all(s in text for s in ['def identity_priority','def primary_priority','check_overlap(link, "permno")',
                                   '"LC" if row["tic_match"] else "LU"','"P" if row is winner else "C"'])
    save(out/'latest_link_builder_source.txt',source.read_bytes())
    lk=pd.read_parquet(DATA/'Compustat/link.parquet')
    lk['gvkey']=lk.gvkey.astype(str)
    assert not lk.duplicated().any() and not lk.linkdt.gt(lk.linkenddt).any()
    assert set(lk.linktype)<=set(['LC','LU']) and set(lk.linkprim)<=set(['P','C'])
    # Full interval overlap verification, including nested intervals.
    temp=lk.sort_values(['permno','linkdt','linkenddt'])
    prev=temp.groupby('permno').linkenddt.transform(lambda x:x.cummax().shift())
    overlaps=temp.linkdt.le(prev)
    assert not overlaps.any(), 'Link overlap: stop before applying repair'
    counts=lk.groupby(['linktype','linkprim','match_method'],dropna=False).size().reset_index(name='intervals')
    csv(out/'linktype_linkprim_distribution.csv',counts)
    # No invented preference for LC/P. The latest builder has already resolved
    # company evidence strength; P/C is primary security within a GVKEY.
    # Original L18 consumes both LC/LU and P/C, which this audit preserves.
    con=duckdb.connect();con.execute("SET memory_limit='2GB'");con.execute('SET threads=2')
    con.register('u',src[KEY]);con.register('lk',lk)
    active=con.execute('''SELECT u.t,u.permno,count(DISTINCT lk.gvkey) active_gvkey_count,
       CASE WHEN count(DISTINCT lk.gvkey)=1 THEN min(lk.gvkey) ELSE NULL END active_gvkey,
       string_agg(DISTINCT lk.gvkey,',') active_gvkeys,
       string_agg(DISTINCT lk.linktype,',') active_linktypes,
       string_agg(DISTINCT lk.linkprim,',') active_linkprims
       FROM u LEFT JOIN lk ON u.permno=lk.permno
       AND (lk.linkdt IS NULL OR u.t>=lk.linkdt)
       AND (lk.linkenddt IS NULL OR u.t<=lk.linkenddt)
       GROUP BY u.t,u.permno''').fetchdf()
    active=src[KEY].merge(active,on=KEY,validate='one_to_one')
    assert len(active)==len(src)
    fa=dl.load_comp('a',columns=['gvkey','datadate','fyear','fyr']+FIELDS)
    fa['gvkey']=fa.gvkey.astype(str);fa=fa.sort_values(['gvkey','datadate'])
    for col in 'at ceq act che lct dlc txp'.split():fa[col+'_lag']=fa.groupby('gvkey')[col].shift()
    fa['shares']=fa.csho*fa.ajex;fa['shares_lag']=fa.groupby('gvkey').shares.shift()
    fa['prev_datadate']=fa.groupby('gvkey').datadate.shift();fa['prev_fyear']=fa.groupby('gvkey').fyear.shift()
    assert dl.COMP_AVAIL_LAG_MONTHS['a']==6
    # Preserve the existing 549-day rule as verified in current source; it is
    # not a newly imposed age restriction.
    maxage=dl.COMP_MAX_AGE_DAYS['a']
    old=dl.merge_comp_crsp(fa,src[KEY].rename(columns={'t':'date'}),link=lk).rename(columns={'date':'t'})
    old=src[KEY].merge(old,on=KEY,validate='one_to_one')
    for field in ['gvkey','datadate','avail']:
        assert (old[field].eq(cached[field])|(old[field].isna()&cached[field].isna())).all(), 'Original selection cache mismatch: '+field
    # Establish report eligibility with the ORIGINAL report-date link rule.
    reports=dl.add_avail(dl.attach_permno(fa,lk),'a')
    reports=reports.sort_values(['avail','permno','datadate'])
    left=active[KEY+['active_gvkey']].copy();left['gvkey']=left.active_gvkey.fillna('__NO_UNIQUE_GVKEY__')
    left=left.sort_values(['t','permno'])
    new=pd.merge_asof(left,reports,left_on='t',right_on='avail',by=['permno','gvkey'],direction='backward')
    new['report_gvkey']=new.gvkey.where(new.datadate.notna())
    new=new.drop(columns=['gvkey','active_gvkey'])
    new=src[KEY].merge(new,on=KEY,how='left',validate='one_to_one')
    age=(new.t-new.datadate).dt.days;stale=age.gt(maxage)
    features=[f for f in reports if f not in ['gvkey','permno','datadate','avail','linkdt','linkenddt']]
    new.loc[stale,features]=np.nan
    old_stale=(old.t-old.datadate).dt.days.gt(maxage)
    qualified=new.datadate.notna()&~stale&active.active_gvkey_count.eq(1)
    assert not (new.avail>new.t).any()
    assert new.loc[qualified,'report_gvkey'].eq(active.loc[qualified,'active_gvkey']).all()
    assert new.loc[~qualified,FIELDS].isna().all().all()
    new['qualified_report']=qualified;new['report_stale']=stale
    new['active_gvkey']=active.active_gvkey;new['active_gvkey_count']=active.active_gvkey_count
    parq(out/'new_effective_accounting_inputs.parquet',new)
    parq(out/'original_effective_accounting_inputs.parquet',old)
    comparison=active.copy()
    for f in ['gvkey','datadate','avail','linkdt','linkenddt']:
        comparison['old_'+f]=old[f]
        comparison['new_'+f]=new['report_gvkey' if f=='gvkey' else f]
    comparison['old_qualified_report']=old.datadate.notna()&~old_stale
    comparison['new_qualified_report']=qualified
    comparison['old_report_identity_mismatch']=old.gvkey.notna()&active.active_gvkey_count.eq(1)&old.gvkey.ne(active.active_gvkey)
    comparison['old_report_link_expired']=old.linkenddt.notna()&old.t.gt(old.linkenddt)
    comparison['no_active_gvkey']=active.active_gvkey_count.eq(0)
    comparison['ambiguous_identity']=active.active_gvkey_count.gt(1)
    same_gv=old.gvkey.eq(new.report_gvkey)|(old.gvkey.isna()&new.report_gvkey.isna())
    same_date=old.datadate.eq(new.datadate)|(old.datadate.isna()&new.datadate.isna())
    comparison['report_reassigned']=~(same_gv&same_date)
    comparison['lost_qualified_report']=comparison.old_qualified_report&~qualified
    comparison['gained_qualified_report']=~comparison.old_qualified_report&qualified
    comparison['effective_fields_changed']=False
    fieldrows=[];fieldflags=comparison[KEY].copy()
    b=load_panel(R/'results/independent_ipca_alpha/phase2/l18_panel.parquet')
    si=pd.MultiIndex.from_frame(src[KEY]);bi=pd.MultiIndex.from_frame(b[KEY]);selected=si.isin(bi)
    labeled=si.isin(bi[b.label_available.to_numpy()]);comparison['in_M0_feature_sample']=selected;comparison['in_M0_labeled_sample']=labeled
    for f in FIELDS:
        different=~(old[f].eq(new[f])|(old[f].isna()&new[f].isna()))
        comparison['effective_fields_changed']|=different
        newmiss=old[f].notna()&new[f].isna();fieldflags[f+'_newly_missing']=newmiss
        for scope,select in [('universe',np.ones(len(src),bool)),('M0_feature_valid',selected),('M0_return_labeled',labeled)]:
            fieldrows.append(dict(field=f,denominator=scope,denominator_rows=int(select.sum()),old_missing=int((old[f].isna()&select).sum()),
                new_missing=int((new[f].isna()&select).sum()),newly_missing=int((newmiss&select).sum()),changed_values=int((different&select).sum())))
    parq(out/'stock_month_matching_comparison.parquet',comparison)
    csv(out/'formation_link_identity_exceptions.csv',comparison[comparison.old_report_identity_mismatch|comparison.old_report_link_expired|comparison.no_active_gvkey|comparison.ambiguous_identity])
    csv(out/'gvkey_transition_audit.csv',comparison[comparison.old_report_identity_mismatch])
    csv(out/'financial_statement_reassignment.csv',comparison[comparison.report_reassigned|comparison.lost_qualified_report|comparison.gained_qualified_report])
    csv(out/'newly_missing_fundamental_fields.csv',pd.DataFrame(fieldrows))
    parq(out/'newly_missing_source_field_flags.parquet',fieldflags)
    stats=[]
    for scope,select in [('universe',np.ones(len(src),bool)),('M0_feature_valid',selected),('M0_return_labeled',labeled)]:
        row=dict(denominator=scope,denominator_rows=int(select.sum()))
        for f in ['old_report_identity_mismatch','old_report_link_expired','no_active_gvkey','ambiguous_identity','report_reassigned','lost_qualified_report','gained_qualified_report','effective_fields_changed']:
            row[f]=int((comparison[f]&select).sum())
        row['new_qualified_reports']=int((qualified&select).sum());stats.append(row)
    csv(out/'current_gvkey_eligibility_summary.csv',pd.DataFrame(stats))
    groupframe=src[KEY+['industry','market_cap_millions']].copy()
    groupframe['year']=src.t.dt.year;groupframe['size_decile']=np.ceil(src.groupby('t').market_cap_millions.rank(pct=True,method='first')*10)
    groupframe=groupframe.join(comparison[['old_report_identity_mismatch','lost_qualified_report','report_reassigned','effective_fields_changed']])
    segments=[]
    for dim in ['industry','size_decile','year']:
        for g,frame in groupframe.groupby(dim,dropna=False):
            row=dict(dimension=dim,group=g,denominator_rows=len(frame))
            for f in ['old_report_identity_mismatch','lost_qualified_report','report_reassigned','effective_fields_changed']:row[f]=int(frame[f].sum())
            segments.append(row)
    csv(out/'gvkey_transition_sample_impact.csv',pd.DataFrame(segments))
    require_me=comparison.effective_fields_changed&qualified
    csv(out/'changed_valid_reports_requiring_current_ME.csv',comparison[require_me])
    manifest=json.loads((R/'results/independent_ipca_alpha/phase2/data_version_manifest.json').read_text())
    inputs={x['dataset']:dict(path=x['path'],current_sha256=sha(x['path']),expected_sha256=x['sha256']) for x in manifest if x['dataset'] in ['annual','link']}
    assert all(x['current_sha256']==x['expected_sha256'] for x in inputs.values())
    js(out/'link_semantics_verification.json',dict(status='PASS: static builder inspection + actual interval checks + cached original-match reproduction',
        builder_path=str(source),builder_sha256=sha(source),link_rows=len(lk),link_sha256=sha(DATA/'Compustat/link.parquet'),
        interval_semantics='Closed effective identity intervals: CRSP security interval intersected with issuer report lifespan +/-366 days and dated Compustat CUSIP interval; NOT first/last matched report dates.',
        linktype_semantics='Local generated LC=ticker match, LU=no ticker match. These labels must not be represented as official CCM quality codes.',
        linkprim_semantics='P=primary security chosen per company and time using PRIHISTUSA plus common-stock/exchange rules; C=other mapped security. P/C is not permission to switch company for a fixed PERMNO.',
        acceptance_rule='Preserve original consumption of both LC/LU and P/C. Latest builder already resolves identity evidence and omits same-strength multi-company conflicts. No arbitrary preference added.',
        overlapping_permno_intervals=int(overlaps.sum()),annual_fixed_lag_months=6,existing_max_report_age_days=maxage,
        age_policy='Inherited from current production COMP_MAX_AGE_DAYS[a]; no new max-age restriction.',
        unchanged_original_selection_reproduced=True,inputs=inputs,
        source_provenance_limit='Located builder uses a directory-relative BASE and was copied with datasets; exact execution hash is not embedded in link footer. Its report counts/schema match current table; historical CUSIP corroboration provides additional evidence.'))
    save(out/'authorization.md','# 授权与范围\n\n2026-12-04；用户明确批准 Formation-time Current GVKEY Eligibility Constraint，并限定公司身份审计、财报资格验证、必要M1修复。\n\n不修改M0、原始数据或生产代码；不继续其它模型规格，不估计IPCA/Bootstrap。无唯一active GVKEY则原始字段缺失，不猜测、不删股票月。549日为现有生产规则，未新增。\n')
    mark('01_identity_audit',dict(status='PASS',summary=stats,changed_valid_reports_requiring_current_ME=int(require_me.sum())))
    print(json.dumps(dict(summary=stats,changed_valid_reports_requiring_current_ME=int(require_me.sum())),ensure_ascii=False),flush=True)

def repair():
    out=D/'02_M1_repair';aud=D/'01_identity_audit'
    # Verify the completed audit before using its cached matches.
    mf=json.loads((aud/'manifest.json').read_text())
    for item in mf['outputs']:assert sha(R/item['path'])==item['sha256'],item['path']
    src=pd.read_parquet(O/'pre_imputation_characteristics.parquet')
    compare=pd.read_parquet(aud/'stock_month_matching_comparison.parquet')
    new=pd.read_parquet(aud/'new_effective_accounting_inputs.parquet')
    assert src[KEY].equals(compare[KEY]) and src[KEY].equals(new[KEY])
    changed=compare.effective_fields_changed
    assert not (changed&new.qualified_report).any(), 'New valid reassignment needs exact source ME; do not proxy'
    assert new.loc[changed,FIELDS].isna().all().all()
    assert (changed==compare.lost_qualified_report).all()
    corrected=src.copy()
    # All original fundamental formulas evaluate missing if every effective
    # accounting input is missing. No zero is written to a raw accounting field.
    corrected.loc[changed,FUND]=np.nan
    corrected.loc[changed,['xrd_reported','xrd_reported_zero']]=False
    corrected['accounting_age_days']=(new.t-new.datadate).dt.days
    parq(out/'M1_corrected_pre_imputation_characteristics.parquet',corrected)
    srcindex=pd.MultiIndex.from_frame(src[KEY])
    b=load_panel(R/'results/independent_ipca_alpha/phase2/l18_panel.parquet')
    bindex=pd.MultiIndex.from_frame(b[KEY]);keep=srcindex.isin(bindex)
    assert np.array_equal(keep,~src[N[:3]].isna().any(axis=1).to_numpy())
    work=corrected[KEY+N].copy();oldwork=src[KEY+N].copy()
    medians=[]
    for n in FUND:
        oldmed=oldwork.groupby('t')[n].transform('median')
        med=work.groupby('t')[n].transform('median')
        oldwork[n]=oldwork[n].fillna(oldmed);work[n]=work[n].fillna(med)
        rows=pd.DataFrame({'t':src.t,'old_donor_median':oldmed,'new_donor_median':med}).drop_duplicates('t')
        rows['characteristic']=n;medians.append(rows)
    assert work.loc[keep,N].notna().all().all(), 'Unexpected sample loss; do not silently drop'
    complete=work.loc[keep].reset_index(drop=True)
    completeold=oldwork.loc[keep].reset_index(drop=True)
    ci=pd.MultiIndex.from_frame(complete[KEY]);pos=ci.get_indexer(bindex)
    assert (pos>=0).all()
    complete=complete.iloc[pos].reset_index(drop=True);completeold=completeold.iloc[pos].reset_index(drop=True)
    assert complete[KEY].equals(b[KEY])
    p=b.copy();parameters=[];calibration=[];rows=[]
    affected_pairs=set()
    for n in FUND:
        raw_changed=~(src[n].eq(corrected[n])|(src[n].isna()&corrected[n].isna()))
        affected_months=set(src.loc[raw_changed,'t'])
        for t in affected_months:affected_pairs.add((t,n))
        for t,idx in b.groupby('t',sort=False).groups.items():
            ix=np.asarray(idx);oldx=completeold.loc[ix,n].to_numpy()
            oldlo,oldhi=np.nanpercentile(oldx,[1,99]);oldw=np.clip(oldx,oldlo,oldhi)
            oldmu,oldsd=np.nanmean(oldw),np.nanstd(oldw)
            oldz=(oldw-oldmu)/oldsd if oldsd>0 else np.zeros(len(oldw))
            err=float(np.max(np.abs(oldz-b.loc[ix,n].to_numpy())))
            calibration.append(dict(t=t,characteristic=n,old_cache_reconstruction_max_abs_error=err))
            assert err<2e-5, (t,n,err)
            if t not in affected_months:continue
            x=complete.loc[ix,n].to_numpy();lo,hi=np.nanpercentile(x,[1,99]);w=np.clip(x,lo,hi)
            mu,sd=np.nanmean(w),np.nanstd(w);z=(w-mu)/sd if sd>0 else np.zeros(len(w))
            p.loc[ix,n]=z
            parameters.append(dict(t=t,characteristic=n,low=lo,high=hi,mean=mu,sd=sd,
                old_low=oldlo,old_high=oldhi,old_mean=oldmu,old_sd=oldsd,rows=len(ix)))
    for n in N:
        p[n+'_source_missing']=pd.Series(corrected[n].isna().to_numpy(),index=srcindex).reindex(bindex).to_numpy()
        if n in FUND:
            for scope,select in [('universe',np.ones(len(src),bool)),('M0_feature_valid',keep),
                                  ('M0_return_labeled',srcindex.isin(bindex[b.label_available.to_numpy()]))]:
                oldmiss=src[n].isna();newmiss=corrected[n].isna()
                rows.append(dict(characteristic=n,denominator=scope,denominator_rows=int(select.sum()),
                    old_missing=int((oldmiss&select).sum()),new_missing=int((newmiss&select).sum()),
                    newly_missing=int((~oldmiss&newmiss&select).sum()),
                    old_missing_rate=float(oldmiss[select].mean()),new_missing_rate=float(newmiss[select].mean())))
    ni=new.set_index(KEY).reindex(bindex)
    p['accounting_date']=ni.datadate.to_numpy();p['accounting_available_at']=ni.avail.to_numpy()
    p['accounting_matched']=ni.datadate.notna().to_numpy();p['accounting_stale']=ni.report_stale.to_numpy()
    p['formation_active_gvkey']=ni.active_gvkey.to_numpy();p['financial_statement_gvkey']=ni.report_gvkey.to_numpy()
    p['financial_statement_qualified']=ni.qualified_report.to_numpy()
    p['identity_eligibility_excluded']=~ni.qualified_report.to_numpy()
    assert p[N[:3]].equals(b[N[:3]])
    protected=['execution_date','realization_date','raw_stock_return','matched_rf_return','excess_return','label_available','deployment_sample','constant']
    assert p[protected].equals(b[protected]) and len(p)==len(b)
    assert not p.duplicated(KEY).any() and np.isfinite(p[N].to_numpy()).all()
    fp=p.rename(columns={'t':'formation_date'})
    parq(out/'M1_current_gvkey_panel.parquet',fp)
    csv(out/'fundamental_characteristic_missingness_impact.csv',pd.DataFrame(rows))
    csv(out/'monthly_market_median_donors.csv',pd.concat(medians,ignore_index=True))
    csv(out/'affected_transformation_parameters.csv',pd.DataFrame(parameters))
    csv(out/'original_cache_calibration.csv',pd.DataFrame(calibration))
    feature_changes=[];changed_rows=np.zeros(len(b),bool);meaningful_rows=np.zeros(len(b),bool)
    for n in N:
        delta=(p[n]-b[n]).abs();changed_rows|=delta.gt(0).to_numpy();meaningful_rows|=delta.gt(2e-5).to_numpy()
        feature_changes.append(dict(characteristic=n,exact_changed_rows=int(delta.gt(0).sum()),
            changed_above_2e_5=int(delta.gt(2e-5).sum()),max_abs_standardized_delta=float(delta.max())))
    csv(out/'M1_vs_M0_characteristic_comparison.csv',pd.DataFrame(feature_changes))
    keyimpact=b[KEY].copy();keyimpact['any_characteristic_value_changed']=changed_rows
    keyimpact['any_delta_above_2e_5']=meaningful_rows
    keyimpact['direct_source_fields_invalidated']=compare.set_index(KEY).reindex(bindex).effective_fields_changed.to_numpy()
    keyimpact['label_available']=b.label_available
    parq(out/'M1_changed_stock_month_keys.parquet',keyimpact)
    monthly=p.groupby('t').agg(rows=('permno','size'),labeled_rows=('label_available','sum')).reset_index()
    csv(out/'M1_monthly_sample_sizes.csv',monthly)
    summary=dict(universe_rows=len(src),M1_rows=len(p),M1_labeled_rows=int(p.label_available.sum()),
        direct_raw_fields_invalidated_universe=int(changed.sum()),direct_raw_fields_invalidated_M1=int(keyimpact.direct_source_fields_invalidated.sum()),
        sample_keys_identical_M0=True,prices_exactly_identical=True,returns_RF_labels_exactly_identical=True,
        changed_month_feature_pairs=len(affected_pairs),changed_months=len(set(t for t,n in affected_pairs)),
        any_changed_standardized_rows=int(changed_rows.sum()),any_changed_above_2e_5=int(meaningful_rows.sum()),
        old_cache_reconstruction_error_max=max(x['old_cache_reconstruction_max_abs_error'] for x in calibration),
        M1_sha256=sha(out/'M1_current_gvkey_panel.parquet'),
        calculation_policy='Only feature-month pairs with proven finite-to-missing raw change are re-transformed; other values copied exactly from M0. Cache float32 reconstruction rounding is separately calibrated, not counted as a raw repair.',
        imputation='Original fundamental market-month median over full formation universe, prior to price-complete sample selection; never filter by forward label',
        current_ME_reads_required=0,no_new_IPCA_or_bootstrap=True)
    js(out/'M1_repair_summary.json',summary)
    mark('02_M1_repair',dict(status='PREPARED; independent validation pending',summary=summary))
    print(json.dumps(summary,ensure_ascii=False),flush=True)

def validate():
    out=D/'03_validation';aud=D/'01_identity_audit';rep=D/'02_M1_repair'
    for stage in [aud,rep]:
        mf=json.loads((stage/'manifest.json').read_text())
        for x in mf['outputs']:assert sha(R/x['path'])==x['sha256'],x['path']
    src=pd.read_parquet(O/'pre_imputation_characteristics.parquet')
    cor=pd.read_parquet(rep/'M1_corrected_pre_imputation_characteristics.parquet')
    new=pd.read_parquet(aud/'new_effective_accounting_inputs.parquet')
    old=pd.read_parquet(aud/'original_effective_accounting_inputs.parquet')
    comp=pd.read_parquet(aud/'stock_month_matching_comparison.parquet')
    p=load_panel(rep/'M1_current_gvkey_panel.parquet')
    b=load_panel(R/'results/independent_ipca_alpha/phase2/l18_panel.parquet')
    assert p[KEY].equals(b[KEY]) and cor[KEY].equals(src[KEY])
    checks=[]
    def check(name,value,details=''):
        checks.append(dict(check=name,status='PASS' if value else 'FAIL',details=details))
    con=duckdb.connect();con.execute("SET memory_limit='2GB'");con.execute('SET threads=2')
    # Independent SQL reconstruction uses raw annual IDs and interval arithmetic,
    # not the repair stage's merge_asof results or selected report cache.
    annual=pd.read_parquet(DATA/'Compustat/clean/comp_funda.parquet',columns=['gvkey','datadate'])
    links=pd.read_parquet(DATA/'Compustat/link.parquet')
    con.register('u',src[KEY]);con.register('lk',links);con.register('fa',annual)
    expected=con.execute('''WITH identity AS (
      SELECT u.t,u.permno,count(DISTINCT l.gvkey) k,
        CASE WHEN count(DISTINCT l.gvkey)=1 THEN min(l.gvkey) ELSE NULL END gvkey
      FROM u LEFT JOIN lk l ON u.permno=l.permno AND u.t BETWEEN l.linkdt AND l.linkenddt GROUP BY u.t,u.permno),
      reports0 AS (SELECT DISTINCT a.gvkey,l.permno,a.datadate,a.datadate+INTERVAL '6 MONTHS' avail
        FROM fa a JOIN lk l ON a.gvkey=l.gvkey AND a.datadate BETWEEN l.linkdt AND l.linkenddt),
      reports AS (SELECT * FROM reports0 QUALIFY row_number() OVER(PARTITION BY gvkey,permno,avail ORDER BY datadate DESC)=1)
      SELECT i.t,i.permno,i.k,i.gvkey active_gvkey,r.gvkey report_gvkey,r.datadate,r.avail
      FROM identity i ASOF LEFT JOIN reports r ON i.permno=r.permno AND i.gvkey=r.gvkey AND i.t>=r.avail''').fetchdf()
    expected=src[KEY].merge(expected,on=KEY,validate='one_to_one')
    def same(a,b):return (a.eq(b)|(a.isna()&b.isna())).all()
    check('independent_SQL_active_identity',same(expected.active_gvkey,new.active_gvkey) and same(expected.k,new.active_gvkey_count))
    check('independent_SQL_latest_eligible_report',all(same(expected[f],new[f]) for f in ['report_gvkey','datadate','avail']))
    sem=json.loads((aud/'link_semantics_verification.json').read_text())
    existing_age=sem['existing_max_report_age_days']
    eligible=expected.datadate.notna()&((expected.t-expected.datadate).dt.days<=existing_age)&expected.k.eq(1)
    check('independent_SQL_qualified_report',same(eligible,new.qualified_report))
    check('no_future_report',not (new.avail>new.t).any())
    check('no_wrong_company_report',new.loc[new.datadate.notna(),'report_gvkey'].eq(new.loc[new.datadate.notna(),'active_gvkey']).all())
    check('unqualified_raw_fields_remain_NaN',new.loc[~eligible,FIELDS].isna().all().all())
    check('no_ambiguous_arbitrary_choice',new.loc[new.active_gvkey_count.ne(1),FIELDS].isna().all().all())
    check('original_sample_and_labels',p[KEY+['execution_date','realization_date','raw_stock_return','matched_rf_return','excess_return','label_available','deployment_sample','constant']].equals(b[KEY+['execution_date','realization_date','raw_stock_return','matched_rf_return','excess_return','label_available','deployment_sample','constant']]))
    check('original_price_characteristics_exact',p[N[:3]].equals(b[N[:3]]))
    check('finite_inputs_no_duplicate_keys',np.isfinite(p[N].to_numpy()).all() and not p.duplicated(KEY).any())
    exposure=pd.read_csv(O/'02_root_cause/link_identity_CUSIP_corroboration.csv',parse_dates=['t'])
    exidx=pd.MultiIndex.from_frame(exposure[KEY]);actualidx=pd.MultiIndex.from_frame(comp.loc[comp.old_report_identity_mismatch,KEY])
    check('true_historical_identity_error_corroborated',exposure.unique_other_company_supported.all() and len(exidx)==len(actualidx) and actualidx.isin(exidx).all(),
          'Latest Link and independent dated CUSIP evidence identify the same 2463 stock-months; no-active cases treated separately by explicit missing-report rule.')
    changed=comp.effective_fields_changed
    check('raw_correction_only_approved_eligibility_cases',cor.loc[changed,FUND].isna().all().all() and cor.loc[~changed,N].equals(src.loc[~changed,N]))
    check('no_stock_month_removed',len(p)==len(b) and int(p.label_available.sum())==int(b.label_available.sum()))
    # Recompute median/winsor/zscore in SQL with double-precision reductions.
    # Expected differences from production float32 are bounded explicitly.
    con.register('corrected',cor[KEY+N]);con.register('retained',p[KEY])
    metrics=[]
    aligned=p.set_index(KEY)
    for n in FUND:
        expected_z=con.execute(f'''WITH filled AS (
          SELECT t,permno,coalesce("{n}",median("{n}") OVER(PARTITION BY t)) x FROM corrected),
          complete AS (SELECT f.* FROM filled f JOIN retained r USING(t,permno)),
          bounds AS (SELECT *,quantile_cont(x,0.01) OVER(PARTITION BY t) lo,quantile_cont(x,0.99) OVER(PARTITION BY t) hi FROM complete),
          clipped AS (SELECT t,permno,least(greatest(x,lo),hi) w FROM bounds),
          standardized AS (SELECT t,permno,CASE WHEN stddev_pop(w) OVER(PARTITION BY t)>0
             THEN (w-avg(w) OVER(PARTITION BY t))/stddev_pop(w) OVER(PARTITION BY t) ELSE 0 END z FROM clipped)
          SELECT * FROM standardized''').fetchdf().set_index(KEY).reindex(aligned.index)
        err=float(np.max(np.abs(expected_z.z.to_numpy()-aligned[n].to_numpy())))
        metrics.append(dict(characteristic=n,max_abs_difference_independent_SQL=err,tolerance=2e-5,status='PASS' if err<2e-5 else 'FAIL'))
    check('independent_SQL_imputation_and_transform',all(x['status']=='PASS' for x in metrics),
          'Donor universe includes all original formation rows, before price eligibility; no forward labels referenced. SQL double vs production float32 tolerance 2e-5.')
    csv(out/'independent_transformation_checks.csv',pd.DataFrame(metrics))
    before=json.loads((O/'phase2_5_step0_inventory.json').read_text())
    check('seven_original_panel_hashes_unchanged',all(sha(x['path'])==x['sha256'] for x in before['panels']))
    frozen_base=R/'results/independent_ipca_alpha/l18_alpha_test'
    frozen=json.loads((R/'results/independent_ipca_alpha/phase3a_inference_validation/M0_frozen_inventory.json').read_text())
    check('47_frozen_M0_estimation_bootstrap_files_unchanged',all(sha(frozen_base/n)==x['sha256'] for n,x in frozen.items()))
    production=json.loads((frozen_base/'reproducibility_manifest.json').read_text())['production_hashes']
    check('production_code_hashes_unchanged',all(sha(R/n)==h for n,h in production.items()))
    check('original_549day_age_rule_preserved',existing_age==549,'Verified current production constant, not a newly introduced restriction.')
    csv(out/'validation_checks.csv',pd.DataFrame(checks))
    status='PASS' if all(x['status']=='PASS' for x in checks) else 'FAIL'
    js(out/'quality_gate_summary.json',dict(status=status,scope='Formation-time identity audit and M1 repair only; not whole Phase2.5 acceptance',
        checks=checks,limitations=['Link Table is locally constructed, includes static-header recovery, and is not official CCM.',
         'No new CRSP scan or full raw-file rehash; latest annual and link hashes matched original manifests.',
         'Compustat restatement and historical adjusted-price version limitations persist.',
         'Broader Phase2.5 trace/price/return-event audit is outside this narrowed authorization.'],
        no_estimation_or_bootstrap=True))
    mark('03_validation',dict(status=status,check_count=len(checks)))
    print('Independent validation',status,':',len(checks),'checks;',metrics,flush=True)
    assert status=='PASS', 'Review saved failure evidence; do not approve M1'

def report():
    out=D/'04_report';aud=D/'01_identity_audit';rep=D/'02_M1_repair';val=D/'03_validation'
    quality=json.loads((val/'quality_gate_summary.json').read_text())
    assert quality['status']=='PASS'
    for stage in [aud,rep,val]:
        mf=json.loads((stage/'manifest.json').read_text())
        for item in mf['outputs']:assert sha(R/item['path'])==item['sha256'],item['path']
    sem=json.loads((aud/'link_semantics_verification.json').read_text())
    for item in sem['inputs'].values():assert sha(item['path'])==item['current_sha256']
    assert sha(sem['builder_path'])==sem['builder_sha256']
    corroboration=json.loads((O/'02_root_cause/link_identity_CUSIP_summary.json').read_text())
    assert sha(corroboration['source_path'])==corroboration['source_sha256']
    stats=pd.read_csv(aud/'current_gvkey_eligibility_summary.csv')
    impact=pd.read_csv(rep/'fundamental_characteristic_missingness_impact.csv')
    summ=json.loads((rep/'M1_repair_summary.json').read_text())
    sql=pd.read_csv(val/'independent_transformation_checks.csv')
    comp=pd.read_parquet(aud/'stock_month_matching_comparison.parquet')
    keys=pd.read_parquet(rep/'M1_changed_stock_month_keys.parquet')
    src=pd.read_parquet(O/'pre_imputation_characteristics.parquet')
    b=load_panel(R/'results/independent_ipca_alpha/phase2/l18_panel.parquet')
    sx=src.set_index(KEY).reindex(pd.MultiIndex.from_frame(b[KEY]))
    frames=[]
    for dim,groups in [('year',b.t.dt.year.to_numpy()),('industry',sx.industry.fillna(-1).to_numpy()),
        ('size_decile',np.ceil(src.groupby('t').market_cap_millions.rank(method='first',pct=True)*10).set_axis(pd.MultiIndex.from_frame(src[KEY])).reindex(pd.MultiIndex.from_frame(b[KEY])).to_numpy())]:
        f=pd.DataFrame({'group':groups,'direct_source_invalidated':keys.direct_source_fields_invalidated.to_numpy(),
                        'transformed_values_changed':keys.any_characteristic_value_changed.to_numpy()})
        z=f.groupby('group',dropna=False).agg(M0_rows=('group','size'),M1_rows=('group','size'),direct_source_invalidated=('direct_source_invalidated','sum'),transformed_values_changed=('transformed_values_changed','sum')).reset_index()
        z['dimension']=dim;frames.append(z)
    csv(out/'M1_sample_composition_comparison.csv',pd.concat(frames,ignore_index=True))
    direct=comp.effective_fields_changed
    categories=[]
    for name,flag in [('unique_active_wrong_company',comp.old_report_identity_mismatch),('no_active_company',comp.no_active_gvkey),('ambiguous_company',comp.ambiguous_identity)]:
        categories.append(dict(reason=name,source_fields_invalidated_universe=int((direct&flag).sum()),
            source_fields_invalidated_M1=int((direct&flag&comp.in_M0_feature_sample).sum())))
    csv(out/'M1_direct_repair_reason_counts.csv',pd.DataFrame(categories))
    gates=pd.DataFrame([
        dict(check='Latest link semantics / linktype / linkprim',status='PASS',evidence='Located current builder, checked closed intervals and zero overlaps; preserved LC/LU and P/C consumption'),
        dict(check='All-universe before/after matching',status='PASS',evidence='845691 keys; cached original selection reproduced; independent SQL reconstruction agrees'),
        dict(check='Historical identity correction evidence',status='PASS',evidence='2463 wrong-company keys corroborated by dated CUSIP; no guessed company choice'),
        dict(check='Financial statement temporal eligibility',status='PASS',evidence='No future availability; original +6 calendar months and existing 549-day stale rule retained'),
        dict(check='No eligible / no active / ambiguous handling',status='PASS',evidence='Raw accounting fields remain NaN; zero ambiguous keys; no stock-month deletion'),
        dict(check='M1 definitions / imputation / transformation',status='PASS',evidence='Original 18 definitions and market-month median; independent SQL maximum error '+str(sql.max_abs_difference_independent_SQL.max())),
        dict(check='M0 / existing estimates / production preservation',status='PASS',evidence='Seven original panels, 47 baseline output hashes and seven production hashes verified'),
        dict(check='Link source limitations',status='WARNING',evidence='Locally generated link, including header fallback; not official CCM; exact generating execution hash absent in footer'),
        dict(check='Broader Phase 2.5 acceptance',status='WARNING',evidence='Nine-stage trace, price/return-event audit and other robustness updates remain outside this authorization')])
    csv(out/'PASS_WARNING_FAIL_report.csv',gates)
    # Preserve the previous authority, then record the now-explicit approval.
    sp=C/'PHASE2_5_SPEC.md';oldspec=sp.read_text(encoding='utf-8')
    if '版本：1.2；' in oldspec:
        save(C/'PHASE2_5_SPEC_v1.2.md',sp.read_bytes())
        addition='''
## 2026-12-04 明确批准：Formation-time Current GVKEY Eligibility Constraint

本轮仅公司身份审计、财报资格验证与必要M1修复；不继续M2/M3/M4/M5构建，也不估计IPCA/Bootstrap。以最新版Link Table在形成日闭区间有效的唯一GVKEY为身份；不是数据库末日GVKEY。查明最新版构建源码中LC/LU为本地ticker匹配标记、P/C为公司内主副证券，保留原L18对这些类别的接受范围，不把它们冒称官方CCM代码。

财报必须同一形成时GVKEY且avail<=形成日；保留原report-date链接、排序、固定6个月可用滞后和原有其他有效性规则。549日陈旧规则已从当前生产源码核实为原有规则，未新增。没有active身份或没有合格报告则原始字段NaN，不用predecessor回填，不删股票月，不任意零填；M1继续原内部计算约定与市场当月基本面中位数插补。多公司歧义不猜测，标记并留缺失。身份语义/证据不足时停止对应修复。

本轮独立修复文件及验收结果见 results/independent_ipca_alpha/phase2_5_missing_data/formation_current_gvkey_20261204/。旧M1_panel.parquet保留为修复前快照，当前修复M1路径由本目录CURRENT_M1.json给出；该索引不授权估计。其它旧稳健面板未更新，不能自动当成以新M1为基准的最终稳健规格。
'''
        newtext=oldspec.replace('版本：1.2；','版本：1.3；',1)
        anchor='## 最终执行规范与版本差异'
        newtext=newtext.replace(anchor,addition+'\n'+anchor,1)
        sp.write_text(newtext,encoding='utf-8')
    else:
        assert '版本：1.3；' in oldspec
    fixed=impact[impact.denominator=='universe'][['characteristic','old_missing','new_missing','newly_missing']]
    feat=impact[impact.denominator=='M0_feature_valid'][['characteristic','newly_missing']].rename(columns={'newly_missing':'newly_missing_M1_keys'})
    chart=fixed.merge(feat,on='characteristic',validate='one_to_one')
    csv(out/'fundamental_missingness_before_after.csv',chart)
    def md_table(frame):
        cols=list(frame.columns)
        return '| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+'\n'.join('| '+' | '.join(str(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None))+'\n'
    summarytable=stats[['denominator','denominator_rows','old_report_identity_mismatch','old_report_link_expired','no_active_gvkey','ambiguous_identity','lost_qualified_report']]
    report_text='''# 公司身份约束与M1修复报告

日期：2026-12-04（Asia/Shanghai）。本轮明确授权范围为公司身份审计、财报资格约束验证及必要M1修复，现已完成并停止。**本轮修复验收PASS；整体Phase2.5尚未最终验收，不授权进入估计。**

## 1. 最新Link Table的实际语义

已完整检查最新数据随附 `Code/_compustat/02_build_link.py`，未执行它。60987行链接、区间和分类统计与实际表及构建报告相符。linkdt/linkenddt是闭区间身份有效期：CRSP历史证券属性区间、Compustat财报存续期前后366天、历史CUSIP生效期取交集；表头CUSIP回退仅用于已由历史证据确认的公司。旧AGENT.md及data_loader注释所称“首末匹配报告日”不适用于最新版表。

本地生成的LC表示ticker一致、LU表示不一致，不能按官方CCM代码解释；P表示按PRIHISTUSA及证券属性确定的公司主证券，C为其它映射证券。原L18接受LC/LU及P/C，本次保持这一接受范围，不新增P-only或LC-only筛选。最新版构建器已按证据强度消解公司身份，同等强度指向不同公司则留空。实际链接中PERMNO区间重叠为0，本研究形成日active GVKEY歧义也为0。

构建源码的精确历史执行hash未嵌入表footer，故生成执行溯源保留WARNING；本轮源码、Link、年报、历史CUSIP当前hash均核验并记录。它是本地构建链接，非官方CCM表。

## 2. 原匹配与新匹配：全部股票月逐键核验

先从最新版年报与Link独立复现原as-of选择，与已保存缓存的GVKEY、报告日、avail逐键完全一致，再应用新约束。新匹配要求报告GVKEY等于形成日唯一active GVKEY，avail不晚于形成日，且保留原report-date链接筛选、排序、固定6个月滞后与原有效性规则。

当前生产源码已有年报549日陈旧限制，本次原样继承，未新增年龄限制。源码实际年报可用日为报告日加6个日历月后按日规范化；未依据注释擅自增加月末snap。选择后陈旧报告原始字段仍为NaN；没有唯一active身份或没有合格报告同样保留NaN，不使用predecessor替代，不删股票月。

'''+md_table(summarytable)+'''
这些分类存在重叠，不能简单相加。13,146条原报告link已到期并不等于13,146条错误：同一GVKEY可能跨链接分段仍有效；本次未机械剔除它们。2,463条不同公司身份由历史CUSIP独立佐证，其中1,916条进入原M0有效且有标签样本；并非全部具有有效财务输入。

实际失去有效财务输入为2,202条universe记录，其中2,176条为唯一active公司与旧公司不同，26条为形成时无active公司；M1保留样本中的对应数量为1,678和24，共1,702条，均有收益标签。陈旧/原本缺失的记录不会重复计入新增有效字段损失。没有任意选取歧义身份。

全部845,691条逐键结果在 `01_identity_audit/stock_month_matching_comparison.parquet`；例外、转换及改派CSV分别保存。新旧原始有效会计字段和新增缺失flag均提供，允许按键回溯。

## 3. 每项基本面新增缺失

下表前3个计数字段使用原始universe分母845,691；最后一列使用原M0/M1特征有效样本784,100。这里报告插补前缺失，不把中位数插补后的有限值称为真实观测。

'''+md_table(chart)+'''
详细表另列783,228条有标签样本分母。行业、形成月市值十分位、年份影响见gvkey_transition_sample_impact.csv；修复前后样本构成数量相同，直接字段变化与截面变换传播另列M1_sample_composition_comparison.csv。

没有新的有效财报改派需要重新计算BM/EP分母：所有有效输入变化均为失去合格财报，因此对应15项原始基本面缺失。未从价格信号倒推市值、未使用代理分母，也未扫描CRSP。原始字段没有被写成零；M1原公式中的既定内部约定和后续逐月中位数规则保持原样。

## 4. M1修复及与M0的差异

- M1仍为784,100条股票月、783,228条有标签、292个月、18特征加constant共19 instruments。缺失收益872条保持原样。
- 全部股票月键、size/mom/rev、收益/RF/持有时钟/标签与M0精确一致。
- 基本面中位数donor仍取完整形成日原universe，先插补，再按原价格完整性保留样本；未用未来收益可用性筛选donor。
- 只有原始有限值确实变成缺失的特征—月份组合重新执行原1/99 winsorize和总体标准差z-score；其它值从M0精确保留。
- 2,202条原始输入变化覆盖255个月、3,796个特征—月份组合。截面中位数和变换参数会影响同月其他股票，因此682,065条保留股票月至少一个标准化值改变；这不代表682,065条公司身份错误。
- 缓存对原M0变换的重构舍入误差上界为1.2775985709367887e-06，已单独校准，不作为原始数据修复。独立SQL以双精度另算中位数、分位数和z-score，对修复M1的最大误差为'''+str(sql.max_abs_difference_independent_SQL.max())+'''，小于事先设定的2e-5数值容差。

修复M1文件：`02_M1_repair/M1_current_gvkey_panel.parquet`。

SHA256：`'''+summ['M1_sha256']+'''`。

旧M1_panel.parquet、旧稳健候选、M0及原估计/Bootstrap全部保留。CURRENT_M1.json明确指向新修复文件，不修改生产配置。新M1数值已不同于M0，不能把M0估计或p值当成新M1结果；本轮没有任何新估计。

新增字段 financial_statement_qualified 表示完整身份/可用日/陈旧规则下合格；identity_eligibility_excluded为其反值，包括原本无财报或陈旧的记录，不能把该列总数当作新增修复数。新增直接修复数量应使用M1_changed_stock_month_keys.parquet中的direct_source_fields_invalidated。

## 5. PASS / WARNING / FAIL

18项独立检查全部PASS，包括独立SQL重建全部形成时身份与最新财报选择、原样本/标签/价格、缺失字段安全处理、15项特征变换、M0冻结47个结果、7份原面板及7份生产文件hash保护。具体见03_validation/validation_checks.csv。

'''+md_table(gates[['check','status']])+'''
本轮没有FAIL。WARNING包括本地链接及表头回退的固有限制、无法仅凭footer认证构建执行版本、Compustat RESTATED非严格as-reported PIT、原历史复权价版本限制。未为本轮身份修复重新扫描/重哈希整份CRSP。

## 6. 停止点和下一步

已完成本轮授权的逐键身份审计、财报资格约束和必要M1修复。不会自动更新M2–M5，也不会执行IPCA、Bootstrap、L36或组合优化。其它旧稳健规格仍基于修复前原始输入；后续若更新应以新M1为基准另行准备，不能混用旧候选冒称与修复M1公平比较。

整体Phase2.5仍有完整阶段追溯、价格/收益事件专项等未完成事项；本轮PASS不是整体研究最终PASS。等待用户批准下一步范围，任何新模型估计仍需明确批准。
'''
    save(out/'company_identity_M1_report_cn.md',report_text)
    checkpoint='''# Phase 2.5 checkpoint — 已批准公司身份约束修复完成

2026-12-04 Asia/Shanghai；当前任务COMPLETE；等待下一步明确批准。

本轮范围：公司身份审计、财报资格验证、必要M1修复；不继续其它规格或估计。最新规格PHASE2_5_SPEC.md v1.3记录用户批准。

产物目录：results/independent_ipca_alpha/phase2_5_missing_data/formation_current_gvkey_20261204/。
01_identity_audit提供845691条全部股票月逐键比较和6项必需CSV；02_M1_repair提供修复面板、修复前原始字段/插补统计和变换参数；03_validation独立SQL等18项检查PASS；04_report含中文报告和PASS/WARNING/FAIL表。

核实60987条最新版Link为闭区间身份有效期；本地LC/LU为ticker匹配标签，P/C为公司内主副证券，原接受范围未变。原有年报+6mo及549日陈旧限制均保留，未新增年龄门槛。全universe身份歧义0。

2463条不同公司身份；5286条无active身份；13146条原报告link到期，以上可重叠。实际失去合格报告2202条universe，其中1702条属于M1有效且有标签样本。全部股票月保留，按原M1基本面市场月中位数插补。价格、收益、RF、标签不变。

新M1仍784100条特征、783228条有标签、292个月；255个月的3796个基本面特征—月组合重算，682065条股票月至少一个标准化值改变。当前文件路径和hash见CURRENT_M1.json；旧M1不覆盖。旧M0估计不能冒称新M1结果。

独立SQL最大变换误差小于2e-5；18项检查PASS。WARNING：本地Link来源和表头回退限制、RESTATED/PIT等；整体Phase2.5尚有其它专项未完成。未扫描CRSP、未新增估计/Bootstrap、未改原始数据/生产代码、未更新其它稳健面板。

下一动作：向用户提交报告并等待下一步范围批准。本轮不再询问已经明确批准的身份政策，不自动开始全量规格更新或估计。

恢复方式：先读本检查点与版本化run manifest；阶段audit/repair/validate/report已完成，不盲目重跑。每阶段 executed_code.py.txt 保存该次实际脚本，manifest记录hash；当前脚本在不同输出已存在时拒绝覆盖。
'''
    cp=C/'PHASE2_5_CHECKPOINT.md'
    backup=D/'00_authorization/previous_checkpoint.md'
    if not backup.exists():save(backup,cp.read_bytes())
    previous=backup.read_bytes()
    assert cp.read_bytes() in [previous,checkpoint.encode('utf-8')], 'Concurrent checkpoint change'
    save(D/'PHASE2_5_CHECKPOINT.md',checkpoint)
    cp.write_text(checkpoint,encoding='utf-8')
    current=dict(date='2026-12-04 Asia/Shanghai',status='IDENTITY REPAIR VALIDATED; NO ESTIMATION AUTHORIZATION',
        panel_path=str(rep/'M1_current_gvkey_panel.parquet'),sha256=summ['M1_sha256'],rows=784100,labeled_rows=783228,
        replaces_for_future_research='Old phase2_5_missing_data/M1_panel.parquet remains immutable pre-repair snapshot',
        report_path=str(out/'company_identity_M1_report_cn.md'),phase2_5_overall_acceptance=False)
    js(C/'CURRENT_M1.json',current)
    js(O/'LATEST_COMPANY_IDENTITY_AUDIT.json',dict(report=current['report_path'],current_M1=current,run_directory=str(D)))
    save(D/'00_authorization/approved_constraint.md','''# Formation-time Current GVKEY Eligibility Constraint — 用户明确批准

2026-12-04。本轮用户批准形成时当前GVKEY约束，并再次限定仅公司身份审计、财报资格验证及必要M1修复。先核实最新版Link语义、linktype/linkprim；无唯一active GVKEY不猜测，无合格财报保留原始字段NaN、不用predecessor回填、不删股票月；M1原定义、内部约定、插补、标准化不变。原有规则保留，不新增最大财报年龄。必须全部股票月逐键比较和输出6项指定审计表。M0、生产、原始数据保护；IPCA/Bootstrap/L36/优化禁止。完成后报告并等待批准。
''')
    mark('04_report',dict(status='PASS WITH DISCLOSED WARNINGS',scope='Authorized identity audit and M1 repair complete; stop'))
    allfiles=[dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(D.rglob('*')) if p.is_file() and p.name!='reproducibility_manifest.json']
    js(D/'reproducibility_manifest.json',dict(date='2026-12-04 Asia/Shanghai',status='COMPLETE FOR AUTHORIZED NARROW SCOPE',
        outputs=allfiles,inputs=sem['inputs'],link_builder=dict(path=sem['builder_path'],sha256=sem['builder_sha256']),
        historical_CUSIP=dict(path=corroboration['source_path'],sha256=corroboration['source_sha256']),
        current_code=dict(path=str(Path(__file__).relative_to(R)),sha256=sha(__file__)),
        authoritative_spec=dict(path=str(sp.relative_to(R)),sha256=sha(sp)),
        active_checkpoint=dict(path=str(cp.relative_to(R)),sha256=sha(cp)),
        M1_panel=current,no_estimation=True,no_bootstrap=True,no_CRSP_scan=True,
        limitations=quality['limitations']))
    print('Authorized identity audit and M1 repair complete. Report and checkpoint saved; no further execution.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['audit','repair','validate','report']);a=p.parse_args()
    {'audit':audit,'repair':repair,'validate':validate,'report':report}[a.stage]()
