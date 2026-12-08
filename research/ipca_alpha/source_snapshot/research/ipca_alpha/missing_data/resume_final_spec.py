"""Final specification resume. Local cached evidence only; no CRSP or model fitting.

Run one explicitly selected stage. Existing outputs are immutable; changed output
bytes are rejected rather than silently overwritten.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import io
import json
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

R = Path(__file__).resolve().parents[3]
O = R / 'results/independent_ipca_alpha/phase2_5_missing_data'
C = Path(__file__).parent
P2 = R / 'results/independent_ipca_alpha/phase2'
N = 'size mom rev bm gp ag accr lev ep roe roa cfo_at ato pm capx_at issuance accr_bs rd_at'.split()
KEY = ['t', 'permno']
EXPECTED = 'e2812b3e2caf56dbb9455df66740bc686a49f6e1fddef61bfb30a66fd68f5591'
ATTACHMENT = Path(r'C:\Users\Han\.codex\attachments\cda81e6f-f999-427d-ba2d-d384dd156bd3\已粘贴的文本.txt')

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()

def save(path, data):
    path = Path(path)
    if isinstance(data, str): data = data.encode('utf-8')
    if path.exists():
        if path.read_bytes() != data: raise RuntimeError('Refuse overwrite: '+str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_bytes(data)
    temp.replace(path)

def js(p, obj): save(p, json.dumps(obj, ensure_ascii=False, indent=2, default=str))
def csv(p, df): save(p, df.to_csv(index=False))
def parq(p, df):
    b=io.BytesIO(); df.to_parquet(b,index=False,compression='zstd');save(p,b.getvalue())
def panel(path):
    df=pd.read_parquet(path)
    if 'formation_date' in df: df=df.drop(columns='t',errors='ignore').rename(columns={'formation_date':'t'})
    return df

def inventory():
    d = O/'00_inventory'
    save(C/'PHASE2_5_FINAL_EXECUTION_SPEC_v1.0.md', ATTACHMENT.read_bytes())
    save(C/'PHASE2_5_SPEC_v1.1.md', (C/'PHASE2_5_SPEC.md').read_bytes())
    save(C/'PHASE2_5_CHECKPOINT_step0.md', (C/'PHASE2_5_CHECKPOINT.md').read_bytes())
    prior = json.loads((O/'phase2_5_step0_inventory.json').read_text(encoding='utf-8'))
    expected = {str(Path(x['path'])):x['sha256'] for x in prior['panels']}
    frozen_dir = R/'results/independent_ipca_alpha/l18_alpha_test'
    frozen = json.loads((R/'results/independent_ipca_alpha/phase3a_inference_validation/M0_frozen_inventory.json').read_text())
    for name,rec in frozen.items(): expected[str(frozen_dir/name)]=rec['sha256']
    data_manifest=P2/'data_version_manifest.json'
    inputs=json.loads(data_manifest.read_text())
    raw=[]
    for item in inputs:
        p=Path(item['path']);raw.append(dict(dataset=item['dataset'],path=str(p),expected_sha256=item['sha256'],
            exists=p.exists(),size_matches=p.exists() and p.stat().st_size==item['bytes'],
            current_sha256=None,verification='STAT ONLY; no fresh raw-data scan'))
    code={str(p.relative_to(R)):sha(p) for p in C.glob('*.py')}
    rows=[]
    for directory in (C,O,R/'results/independent_ipca_alpha/phase3a_inference_validation',frozen_dir):
        for p in sorted(directory.rglob('*')):
            if not p.is_file() or '__pycache__' in p.parts or 'mplconfig' in p.parts or '00_inventory' in p.parts:continue
            digest=sha(p);expect=expected.get(str(p))
            isstale=p.name=='variant_sample_composition.csv'
            status='STALE' if isstale else ('PASS' if expect==digest else 'PARTIAL' if expect is None else 'FAIL')
            rows.append(dict(file_path=str(p.relative_to(R)),bytes=p.stat().st_size,
                modification_utc=datetime.fromtimestamp(p.stat().st_mtime,timezone.utc).isoformat(),
                sha256=digest,expected_sha256=expect,verification_status=status,
                reusable='NO: stale aggregation' if isstale else 'YES: identity verified' if expect==digest else 'CONDITIONAL: content/lineage verification required',
                source_code_version='current code hashes in manifest; creation-time source version not attested',
                input_data_version='Phase 2 data_version_manifest.json reference; current raw hash not rescanned'))
    df=pd.DataFrame(rows)
    csv(d/'execution_inventory.csv',df)
    js(d/'existing_artifacts_manifest.json',dict(created='2026-12-04 Asia/Shanghai',spec_sha256=sha(ATTACHMENT),
        code_hashes=code,input_manifest_sha256=sha(data_manifest),raw_stat_checks=raw,artifacts=rows,
        provenance_limit='A current hash establishes inventory identity, not historic input/code provenance or a fresh raw-data reproduction.'))
    completed=pd.DataFrame([
        dict(task='baseline_and_panel_identity',status='PASS',reuse='existing panels, estimates, bootstrap; no rebuild'),
        dict(task='cached_raw_characteristics_and_mask',status='PARTIAL',reuse='reuse after Step 1 content/key checks'),
        dict(task='M0_inference_reproduction_records',status='PASS',reuse='saved numerical validation; not refit'),
        dict(task='residual_diagnostics',status='PARTIAL',reuse='existing descriptive diagnostics; no new bootstrap')])
    pending=pd.DataFrame([
        dict(task='Step1_stage_masks_and_three_denominators',status='PARTIAL',next_action='cache-only key and missingness reconciliation'),
        dict(task='Step2_lineage_and_link_impact',status='PARTIAL',next_action='cached key joins plus selected latest annual accounting columns'),
        dict(task='M3_sample_composition',status='STALE',next_action='replace obsolete aggregation in new directories only'),
        dict(task='old_M3_direct_resume',status='FAIL',next_action='do not run; isolated new entrypoint'),
        dict(task='M3_fixed_M1_transform_diagnostics',status='NOT STARTED',next_action='new keyed subset diagnostics; no fit'),
        dict(task='M5_invalid_AT_handling',status='PARTIAL',next_action='quantify old artificial median fills with invalid AT before any panel change'),
        dict(task='final_quality_gates',status='NOT STARTED',next_action='evidence-based PASS/WARNING/FAIL; never invent unavailable evidence')])
    csv(d/'completed_tasks_register.csv',completed);csv(d/'pending_tasks_register.csv',pending)
    save(d/'phase2_5_resume_plan.md',
        '# 最终规范恢复计划\n\n2026-12-04；最终规范全文保存在研究目录 PHASE2_5_FINAL_EXECUTION_SPEC_v1.0.md。\n\n'
        '旧盘点已完成；本次补全逐文件哈希、输入版本参考、时间和可复用性。未重扫CRSP。\n\n'
        '依次执行缓存缺失率/股票月键审计、字段与linking归因，再决定证实错误修正和面板准备。'
        '旧成果全部保留；相同大文件使用路径引用。M5无效分母规则和M3双变换是最终规范新增要求，旧面板仅作候选。'
        '最终规范要求逐阶段值与M01–M10；证据不足者标M10，不用旧PASS替代验证。'
        '旧M3入口禁止调用。每步单独运行并保存证据；不运行任何新估计或Bootstrap。\n')
    print('Inventory saved:',len(df),'artifacts;',df.verification_status.value_counts().to_dict(),flush=True)

def audit():
    d=O/'01_missingness_audit'
    src=pd.read_parquet(O/'pre_imputation_characteristics.parquet')
    m0=panel(P2/'l18_panel.parquet')
    assert sha(P2/'l18_panel.parquet')==EXPECTED
    assert not src.duplicated(KEY).any() and not m0.duplicated(KEY).any()
    si=pd.MultiIndex.from_frame(src[KEY]);bi=pd.MultiIndex.from_frame(m0[KEY])
    retained=si.isin(bi);labidx=bi[m0.label_available.to_numpy()];labeled=si.isin(labidx)
    missing=~np.isfinite(src[N].to_numpy())
    excluded=~retained;mom=missing[:,N.index('mom')]
    mom_keys_equal=bool(np.array_equal(excluded,mom))
    stages=[];rates=[]
    for scope,select in [('original_universe',np.ones(len(src),bool)),('feature_valid',retained),('return_labeled',labeled)]:
        for j,n in enumerate(N):
            internal=missing[:,j];before=internal.copy()
            if n=='rd_at':before|=~src.xrd_reported.to_numpy()
            if n=='bm':
                # BM raw-source absence is separately audited at source-field level;
                # do not conflate a valid SEQ fallback with artificial zero filling.
                pass
            median=internal if n in N[3:] else np.zeros(len(src),bool)
            rates.append(dict(denominator=scope,denominator_rows=int(select.sum()),characteristic=n,
                before_feature_imputation_missing=int((internal&select).sum()),
                before_feature_imputation_rate=float(internal[select].mean()),
                missing_before_XRD_zero_fill=int((before&select).sum()),
                missing_before_XRD_zero_fill_rate=float(before[select].mean()),
                XRD_artificial_zero_rows=int((~src.xrd_reported.to_numpy()&~internal&select).sum()) if n=='rd_at' else 0))
            for stage,flag in [('after_internal_fills_missing',internal),('before_XRD_zero_fill_missing',before),
                               ('feature_median_required',median),('excluded_stock_month',excluded)]:
                stages.append(dict(denominator=scope,denominator_rows=int(select.sum()),characteristic=n,
                    stage=stage,count=int((flag&select).sum()),rate=float(flag[select].mean())))
    csv(d/'raw_characteristic_missingness.csv',pd.DataFrame(rates))
    csv(d/'missingness_by_processing_stage.csv',pd.DataFrame(stages))
    # Avoid duplicate large mask: validated immutable reference and enriched small flags.
    oldmask=pd.read_parquet(O/'pre_imputation_missingness_mask.parquet')
    assert np.array_equal(oldmask[N].to_numpy(),missing)
    assert pd.MultiIndex.from_frame(oldmask[KEY]).equals(si)
    js(d/'missingness_mask_reference.json',dict(path=str(O/'pre_imputation_missingness_mask.parquet'),sha256=sha(O/'pre_imputation_missingness_mask.parquet'),
        rows=len(src),keys_verified=True,mask_values_verified=True,reason='reuse unchanged existing mask; no duplicate large asset'))
    corr=pd.DataFrame(missing,columns=N).corr().rename_axis('characteristic').reset_index()
    csv(d/'missingness_correlation_matrix.csv',corr)
    counts=pd.Series(missing.sum(axis=1)).value_counts().sort_index().rename_axis('missing_characteristics').reset_index(name='stock_months')
    csv(d/'missing_characteristics_distribution.csv',counts)
    groups={'month':src.t.dt.strftime('%Y-%m'),'year':src.t.dt.year,'industry':src.industry.fillna(-1),
        'size_decile':np.ceil(src.groupby('t').market_cap_millions.rank(method='first',pct=True)*10).fillna(-1).astype(int),
        'listing_age':pd.cut(src.listing_age_years,[-np.inf,1,3,10,np.inf],labels=['under1','1to3','3to10','10plus']).astype(str)}
    for dim,group in groups.items():
        flags=pd.DataFrame(missing,columns=N);flags['group']=group.to_numpy()
        count=flags.groupby('group',dropna=False)[N].sum();den=flags.groupby('group',dropna=False).size()
        rows=[]
        for g in count.index:
            for n in N:rows.append(dict(group=g,characteristic=n,missing=int(count.loc[g,n]),denominator=int(den[g]),rate=float(count.loc[g,n]/den[g])))
        csv(d/f'missingness_by_{dim}.csv',pd.DataFrame(rows))
    js(d/'step1_key_reconciliation.json',dict(universe_rows=len(src),feature_valid_rows=len(m0),return_labeled_rows=int(m0.label_available.sum()),
        missing_labels=int((~m0.label_available).sum()),formation_months=src.t.nunique(),start=src.t.min(),end=src.t.max(),last_realization=m0.realization_date.max(),
        excluded_keys=int(excluded.sum()),missing_momentum_keys=int(mom.sum()),exact_momentum_exclusion_key_equality=mom_keys_equal,
        price_complete_equals_M0_keys=bool(np.array_equal(retained,~missing[:,:3].any(axis=1))),
        raw_cache_sha256=sha(O/'pre_imputation_characteristics.parquet'),
        incomplete_requirements=['raw source values and all stage values not present in old cache; Step 2 required',
                                 'exchange not stored in existing cache; no fresh CRSP scan performed']))
    assert mom_keys_equal and retained.sum()==len(m0)
    print('Step1 cache checks PASS:',len(src),'universe;',int(excluded.sum()),'excluded keys exactly equal missing mom keys',flush=True)

def rootcause():
    d=O/'02_root_cause'
    src=pd.read_parquet(O/'pre_imputation_characteristics.parquet')
    comp=pd.read_parquet(O/'accounting_component_disclosure.parquet')
    assert src[KEY].equals(comp[KEY])
    records=json.loads((P2/'data_version_manifest.json').read_text())
    rec=next(x for x in records if x['dataset']=='annual');ap=Path(rec['path'])
    assert sha(ap)==rec['sha256'], 'Latest annual source changed: invalidate only dependent caches'
    fields='gvkey datadate fyear fyr ceq seq txditc pstk pstkrv pstkl at sale cogs ni ib oancf lt capx xrd act che lct dlc txp dp csho ajex'.split()
    fa=pd.read_parquet(ap,columns=fields).sort_values(['gvkey','datadate'])
    fa['gvkey']=fa.gvkey.astype(str)
    assert not fa.duplicated(['gvkey','datadate']).any()
    # Source values stay float64 in the saved raw-source table; effective inputs
    # use the production loader's float32 values, before monthly stale masking.
    effective=fa.copy()
    for col in effective.select_dtypes(include=['float64']).columns:effective[col]=effective[col].astype('float32')
    for col in 'at ceq act che lct dlc txp'.split():effective[col+'_lag']=effective.groupby('gvkey')[col].shift()
    effective['shares']=effective.csho*effective.ajex
    effective['shares_lag']=effective.groupby('gvkey').shares.shift()
    effective['prev_datadate']=effective.groupby('gvkey').datadate.shift()
    effective['prev_fyear']=effective.groupby('gvkey').fyear.shift()
    join=comp[KEY+['gvkey','datadate','avail']].merge(effective,on=['gvkey','datadate'],how='left',validate='many_to_one')
    assert join[KEY].equals(src[KEY])
    stale=(join.t-join.datadate).dt.days.gt(549)
    masked=[x for x in effective if x not in ['gvkey','datadate','prev_datadate']]
    join.loc[stale,masked]=np.nan
    parq(d/'accounting_source_values.parquet',comp[KEY+['gvkey','datadate']].merge(fa,on=['gvkey','datadate'],how='left',validate='many_to_one'))
    parq(d/'effective_accounting_inputs.parquet',join)
    old=[panel(O/'M1_panel.parquet'),panel(P2/'l18_panel.parquet')]
    si=pd.MultiIndex.from_frame(src[KEY]);bi=pd.MultiIndex.from_frame(old[1][KEY])
    feature=si.isin(bi);labeled=si.isin(bi[old[1].label_available.to_numpy()])
    ex=pd.read_csv(O/'formation_link_identity_exceptions.csv',dtype={'report_gvkey':str,'active_gvkeys':str},parse_dates=['t'])
    identity=ex[ex.different_company_active].copy()
    ei=pd.MultiIndex.from_frame(identity[KEY]);identity['in_M0_feature_sample']=ei.isin(bi)
    identity['in_M0_labeled_sample']=ei.isin(bi[old[1].label_available.to_numpy()])
    csv(d/'link_identity_impact_keys.csv',identity)
    impact=dict(universe_identity_exceptions=len(identity),feature_sample=int(identity.in_M0_feature_sample.sum()),
        labeled_sample=int(identity.in_M0_labeled_sample.sum()),
        assessment='Unresolved identity flag; report-link intervals are report-date matching windows, not certified ownership validity. No automatic correction.',
        annual_sha256=rec['sha256'],source='latest annual source + verified cached key tables; no CRSP scan')
    js(d/'link_identity_impact_summary.json',impact)
    no_report=join.datadate.isna();missing=src[N].isna()
    req={
      'bm':['ceq','seq','txditc','pstk'],'gp':['sale','cogs','at'],'ag':['at','at_lag'],
      'accr':['ni','oancf','at'],'lev':['lt','at'],'ep':['ib'],'roe':['ib','ceq_lag'],
      'roa':['ib','at_lag'],'cfo_at':['oancf','at'],'ato':['sale','at'],'pm':['ib','sale'],
      'capx_at':['capx','at'],'issuance':['shares','shares_lag'],
      'accr_bs':['act','act_lag','che','che_lag','lct','lct_lag','dlc','dlc_lag','txp','txp_lag','dp','at_lag'],
      'rd_at':['xrd','at']}
    denom={'gp':'at','ag':'at_lag','accr':'at','lev':'at','roe':'ceq_lag','roa':'at_lag',
        'cfo_at':'at','ato':'at','pm':'sale','capx_at':'at','issuance':'shares_lag','accr_bs':'at_lag','rd_at':'at'}
    flags=src[KEY].copy();attribution=[];overlap=[];fielddiag=[]
    for n in N:
        miss=missing[n].to_numpy();reasons={f'M{i:02d}':np.zeros(len(src),bool) for i in range(1,11)}
        if n in req:
            required=req[n]
            source_missing=join[required].isna().any(axis=1)
            if n=='bm':source_missing=join.ceq.isna()&join.seq.isna() # internal zeros audited separately
            if n=='rd_at':source_missing=join['at'].isna() # original xrd zero-fill is not feature-missing
            reasons['M02']=(source_missing&~no_report&~stale).to_numpy()&miss
            reasons['M05']=(join.prev_datadate.isna()&~no_report).to_numpy()&miss if any(x.endswith('_lag') for x in required) else reasons['M05']
            reasons['M06']=stale.to_numpy()&miss
            if n in denom:
                v=join[denom[n]];reasons['M07']=(v.eq(0)|np.isinf(v)).to_numpy()&miss
                reasons['M08']=v.lt(0).to_numpy()&miss
            if n=='bm':
                be=join.ceq.fillna(join.seq)+join.txditc.fillna(0)-join.pstk.fillna(0)
                reasons['M08']=be.le(0).to_numpy()&miss
            for f in required:
                fielddiag.append(dict(characteristic=n,field=f,missing_among_characteristic_missing=int((join[f].isna()&missing[n]).sum()),
                    missing_with_report_and_not_stale=int((join[f].isna()&missing[n]&~no_report&~stale).sum()),
                    observed_zero=int(join[f].eq(0).sum()),negative=int(join[f].lt(0).sum())))
        # Identity exceptions may be an exposure, not a proven cause. Preserve separately.
        if n in req:
            reasons['M03']=si.isin(ei)&miss
        covered=np.logical_or.reduce(list(reasons.values()))
        reasons['M10']=miss&~covered
        priority=['M06','M05','M07','M08','M02','M10','M03','M01','M04','M09']
        # M03 is an unresolved exposure; primary reason is M10 when this is the
        # only flag, rather than asserting causality from link-window dates.
        reasons['M10'] |= miss&reasons['M03']&~np.logical_or.reduce([reasons[x] for x in ['M06','M05','M07','M08','M02']])
        primary=np.full(len(src),'OBSERVED',dtype=object);remaining=miss.copy()
        for code in priority:
            use=remaining&reasons[code];primary[use]=code;remaining[use]=False
        assert not remaining.any()
        flags[n+'_primary_reason']=primary
        bits=np.zeros(len(src),np.uint16)
        for i,(code,flag) in enumerate(reasons.items()):bits|=flag.astype(np.uint16)<<i
        flags[n+'_reason_bits']=bits
        for scope,s in [('original_universe',np.ones(len(src),bool)),('feature_valid',feature),('return_labeled',labeled)]:
            for code,flag in reasons.items():
                attribution.append(dict(characteristic=n,denominator=scope,denominator_rows=int(s.sum()),reason=code,
                    overlapping_count=int((flag&s).sum()),primary_count=int(((primary==code)&s).sum()),
                    correctability='unresolved' if code in ['M03','M09','M10'] else 'not_proven_correctable'))
        nflags=np.column_stack(list(reasons.values())).sum(axis=1)
        overlap.append(dict(characteristic=n,missing=int(miss.sum()),primary_total=int((primary!='OBSERVED').sum()),
            multiple_reason_flags=int((nflags>1).sum()),unresolved_primary_M10=int((primary=='M10').sum())))
    parq(d/'missingness_reason_flags.parquet',flags)
    csv(d/'missingness_reason_attribution.csv',pd.DataFrame(attribution));csv(d/'missingness_overlap.csv',pd.DataFrame(overlap))
    fd=pd.DataFrame(fielddiag);csv(d/'all_fundamental_field_diagnostics.csv',fd)
    csv(d/'accr_bs_field_diagnostics.csv',fd[fd.characteristic=='accr_bs'])
    csv(d/'roe_diagnostics.csv',fd[fd.characteristic=='roe'])
    bm=[]
    for n in ['txditc','pstk','pstkrv','pstkl','xrd']:
        for scope,s in [('original_universe',np.ones(len(src),bool)),('feature_valid',feature),('return_labeled',labeled)]:
            bm.append(dict(field=n,denominator=scope,denominator_rows=int(s.sum()),missing=int((join[n].isna()&s).sum()),
                observed_zero=int((join[n].eq(0)&s).sum()),used_by_original_BM=n in ['txditc','pstk'],
                note='PSTKRV/PSTKL not used; genuine SEQ fallback is observed data, not artificial zero'))
    csv(d/'bm_txditc_pstk_diagnostics.csv',pd.DataFrame(bm))
    invalid_at=join['at'].isna()|join['at'].le(0)
    js(d/'M5_final_spec_difference.json',dict(invalid_AT_universe=int(invalid_at.sum()),invalid_AT_M1_rows=int((invalid_at&feature).sum()),
        rule='Final Part 6 M5 prohibits median manufacturing when AT missing/nonpositive; old M5 filled all feature missingness',
        old_M5_is_final_compliant=not bool((invalid_at&feature).any()),
        disposition='Preserve old M5 unchanged; final-compliant version must be separately named if constructed'))
    rd=[]
    for scope,s in [('original_universe',np.ones(len(src),bool)),('feature_valid',feature),('return_labeled',labeled)]:
        rd.append(dict(denominator=scope,denominator_rows=int(s.sum()),xrd_raw_missing=int((join.xrd.isna()&s).sum()),
            observed_xrd_zero=int((join.xrd.eq(0)&s).sum()),invalid_or_missing_AT=int((invalid_at&s).sum()),
            artificial_zero_valid_AT=int((join.xrd.isna()&~invalid_at&s).sum()),
            rd_missing_after_internal_fill=int((missing.rd_at&s).sum())))
    csv(d/'rd_at_zero_fill_audit.csv',pd.DataFrame(rd))
    # Extend systematic diagnostics with contemporaneous observed profit status.
    prof=np.where(join.ib.isna(),'unknown',np.where(join.ib.lt(0),'loss','nonnegative'))
    z=missing.copy();z['group']=prof
    csv(O/'01_missingness_audit/missingness_by_profitability.csv',z.groupby('group')[N].agg(['size','sum','mean']).stack(0,future_stack=True).reset_index())
    js(d/'step2_limits.json',dict(reason_bit_mapping={f'M{i:02d}':i-1 for i in range(1,11)},
        primary_priority=['M06','M05','M07','M08','M02','M10','M03','M01','M04','M09'],
        limits=['No row-level original price history cache: price primary reasons remain M10; existing aggregate warmup counts retained, not reverse-engineered into individual flags',
                'M03 means link exposure, not confirmed causal link error; M10 remains primary when identity flag alone',
                'Exchange unavailable in existing cache; no inferred current exchange used',
                'Raw-versus-clean accounting field loss not verified; no legacy input allowed',
                '872 missing returns retain existing no-observed-days evidence; event-level delisting/suspension attribution unverified'],
        formula_note='ROE uses IB / CEQ_lag, not NI; NI required for accr. CEQ zero and negative reported separately in field diagnostics.'))
    print('Step2 cached link impact:',impact,'M5 invalid AT retained:',int((invalid_at&feature).sum()),flush=True)

def panels():
    """Only missing diagnostics and final-M5 delta; never rebuild verified panels."""
    d=O/'04_panels'
    src=pd.read_parquet(O/'pre_imputation_characteristics.parquet').set_index(KEY)
    effective=pd.read_parquet(O/'02_root_cause/effective_accounting_inputs.parquet').set_index(KEY)
    comp=pd.read_parquet(O/'accounting_component_disclosure.parquet').set_index(KEY)
    m0=panel(P2/'l18_panel.parquet').set_index(KEY)
    m1=panel(O/'M1_panel.parquet').set_index(KEY)
    assert m1.index.equals(m0.index)
    assert m1[N].equals(m0[N])
    catalogs=[];summaries=[];quality=[];composition=[];common=[]
    def add(name,p,path,variant='original'):
        names=[n for n in N if n in p]
        assert not p.index.duplicated().any() and p.index.isin(m0.index).all()
        assert np.isfinite(p[names].to_numpy()).all()
        q=m0.reindex(p.index)
        labelcols=['execution_date','realization_date','raw_stock_return','matched_rf_return','excess_return','label_available']
        assert p[labelcols].equals(q[labelcols])
        assert np.allclose(p.constant,1)
        summaries.append(dict(model=name,transformation=variant,stock_months=len(p),labeled_rows=int(p.label_available.sum()),
            months=p.index.get_level_values('t').nunique(),characteristics=len(names),instruments=len(names)+1,
            retention_vs_M0=len(p)/len(m0),retention_vs_universe=len(p)/len(src),path=str(path),sha256=sha(path)))
        quality.append(dict(model=name,duplicate_keys=0,nonfinite_inputs=0,labels_and_RF_exactly_preserved=True,
            exact_excess_equals_stock_minus_RF=bool(np.allclose(p.loc[p.label_available,'excess_return'],
                p.loc[p.label_available,'raw_stock_return']-p.loc[p.label_available,'matched_rf_return'],atol=1e-14,rtol=0))))
        catalogs.append(dict(model=name,path=str(path),sha256=sha(path),transformation=variant))
        sx=src.reindex(p.index)
        for dim,g in [('month',pd.Series(p.index.get_level_values('t').strftime('%Y-%m'),index=p.index)),
                      ('industry',sx.industry.fillna(-1)),
                      ('size_decile',np.ceil(sx.groupby(level='t').market_cap_millions.rank(method='first',pct=True)*10)),
                      ('listing_age',pd.cut(sx.listing_age_years,[-np.inf,1,3,10,np.inf],labels=['under1','1to3','3to10','10plus']).astype(str))]:
            # Decile composition must use original universe ranks, not within-model ranks.
            if dim=='size_decile':g=np.ceil(src.groupby(level='t').market_cap_millions.rank(method='first',pct=True)*10).reindex(p.index)
            for key,count in g.value_counts(dropna=False).sort_index().items():
                composition.append(dict(model=name,dimension=dim,group=str(key),rows=int(count),fraction=count/len(p)))
        for n in names:
            delta=(p[n]-m1[n].reindex(p.index)).abs()
            common.append(dict(model=name,characteristic=n,common_keys=len(p),changed_values_exact=int((delta>0).sum()),max_abs_delta=float(delta.max())))
    add('M0',m0,P2/'l18_panel.parquet')
    for name in ['M1','M2','M4']:
        p=m1 if name=='M1' else panel(O/f'{name}_panel.parquet').set_index(KEY)
        if name=='M4':assert p[N[:16]+['rd_at']].equals(m1[N[:16]+['rd_at']])
        add(name,p,O/f'{name}_panel.parquet')
    for name,file in [('M3-A','M3_panel.parquet'),('M3-B','M3_B_panel.parquet')]:
        p=panel(O/file).set_index(KEY);raw=src.reindex(p.index)
        assert raw[N].notna().all().all() and raw.xrd_reported.all()
        if name=='M3-A':assert not comp.reindex(p.index)[['BE_txditc_zero_assumed','BE_pstk_zero_assumed']].any().any()
        add(name,p,O/file,'restandardized_complete_case')
        fixed=m1.reindex(p.index).copy();dest=d/f'{name.replace("-", "_")}_fixed_M1_transform.parquet'
        parq(dest,fixed.reset_index().rename(columns={'t':'formation_date'}))
        add(name+'_fixed_M1',fixed,dest,'fixed_M1_transformation')
    # Final M5: observed-only donor universe; invalid denominator can never be imputed.
    rawrd=src.rd_at.where(src.xrd_reported)
    validAT=effective['at'].gt(0)&np.isfinite(effective['at'])
    assert (rawrd.notna()&~validAT).sum()==0
    donors=rawrd.groupby(level='t').median()
    filled=rawrd.fillna(pd.Series(src.index.get_level_values('t').map(donors),index=src.index)).where(validAT)
    keep=m1.index[filled.reindex(m1.index).notna()]
    p=m1.reindex(keep).copy();rd=filled.reindex(keep)
    z=np.empty(len(p));params=[]
    for t,positions in pd.Series(np.arange(len(p)),index=p.index).groupby(level='t',sort=False):
        pos=positions.to_numpy();x=rd.iloc[pos].to_numpy();lo,hi=np.nanpercentile(x,[1,99]);w=np.clip(x,lo,hi);mu=w.mean();sd=w.std()
        z[pos]=(w-mu)/sd if sd>0 else 0
        params.append(dict(t=t,characteristic='rd_at',donor_median=float(donors[t]),winsor_low=lo,winsor_high=hi,mean=mu,sd=sd,n=len(pos)))
    p['rd_at']=z;p['rd_at_source_missing']=~src.xrd_reported.reindex(keep)|src.rd_at.reindex(keep).isna()
    p['xrd_reported']=src.xrd_reported.reindex(keep);p['xrd_reported_zero']=src.xrd_reported_zero.reindex(keep)
    dest=d/'M5_final_spec_panel.parquet';parq(dest,p.reset_index().rename(columns={'t':'formation_date'}))
    assert p[[n for n in N if n!='rd_at']].equals(m1.reindex(keep)[[n for n in N if n!='rd_at']])
    add('M5_final_spec',p,dest,'rd_only_restandardized_valid_AT')
    csv(d/'M5_rd_transform_parameters.csv',pd.DataFrame(params))
    csv(d/'m0_m5_sample_summary.csv',pd.DataFrame(summaries));csv(d/'panel_integrity_checks.csv',pd.DataFrame(quality))
    csv(d/'sample_composition.csv',pd.DataFrame(composition));csv(d/'m0_m5_common_sample_comparison.csv',pd.DataFrame(common))
    js(d/'panel_catalog.json',dict(status='CANDIDATES ONLY: unresolved linking and incomplete root attribution block final acceptance',panels=catalogs,
        old_M5_preserved=str(O/'M5_panel.parquet'),do_not_fit=True))
    js(d/'robustness_model_config.json',dict(execution_authorized=False,phase='PREPARATION ONLY',primary=dict(panel='M1',K=5,instruments=19),
        secondary=dict(panel='M1',K=6,instruments=19),M4_instruments=18,
        future_robustness=['M2','M3-A','M3-B','M4','M5_final_spec'],
        M1_exact_M0_values_and_keys=True,reuse_existing_M0_inference='CONDITIONAL: only after data quality and configuration acceptance; no new fits',
        future_null_DGP='unrestricted B_U/F_U with Alpha removed; entire monthly residual vectors',restricted_fit_DGP='separate unapproved sensitivity'))
    print('Panel diagnostics prepared; M5 final rows',len(p),'no full verified-panel rebuild or estimation',flush=True)

def supplemental():
    d=O/'02_root_cause'
    src=pd.read_parquet(O/'pre_imputation_characteristics.parquet')
    rawroot=Path(r'E:\Alpha lab data\Data\Data\Compustat\raw')
    fields='act che lct dlc txp dp at'.split()
    rawpath=rawroot/'comp_funda.parquet'
    rf=pd.read_parquet(rawpath,columns=['gvkey','datadate']+fields)
    cleanpath=Path(r'E:\Alpha lab data\Data\Data\Compustat\clean\comp_funda.parquet')
    cf=pd.read_parquet(cleanpath,columns=['gvkey','datadate']+fields)
    rv=rf.set_index(['gvkey','datadate'])[fields].notna().groupby(level=[0,1]).any()
    cv=cf.set_index(['gvkey','datadate'])[fields]
    ev=rv.reindex(cv.index).fillna(False)
    rows=[]
    for f in fields:
        rows.append(dict(field=f,clean_missing=int(cv[f].isna().sum()),raw_nonmissing_clean_missing=int((cv[f].isna()&ev[f]).sum()),
            raw_column_exists=f in rf,clean_column_exists=f in cf,
            note='Any nonmissing raw duplicate is evidence to inspect, not automatically the correct accounting version'))
    csv(d/'accr_bs_raw_clean_field_loss.csv',pd.DataFrame(rows))
    sp=rawroot/'crsp_secinfo.parquet'
    sec=pd.read_parquet(sp,columns=['permno','secinfostartdt','secinfoenddt','securitybegdt','securityenddt','primaryexch','tradingstatusflg','cusip'])
    sec=sec.sort_values(['secinfostartdt','permno'])
    # Do not choose an arbitrary history row if effective intervals overlap.
    intervals=sec.sort_values(['permno','secinfostartdt']).copy()
    prev=intervals.groupby('permno').secinfoenddt.shift()
    overlapping=(intervals.secinfostartdt<=prev).fillna(False)
    badids=set(intervals.loc[overlapping,'permno'])
    joined=pd.merge_asof(src[KEY].sort_values(['t','permno']),sec,left_on='t',right_on='secinfostartdt',by='permno',direction='backward')
    good=joined.secinfostartdt.notna()&(joined.secinfoenddt.isna()|joined.t.le(joined.secinfoenddt))&~joined.permno.isin(badids)
    joined.loc[~good,['primaryexch','tradingstatusflg']]=None
    joined=src[KEY].merge(joined,on=KEY,how='left',validate='one_to_one')
    parq(d/'contemporaneous_security_classification.parquet',joined)
    rows=[]
    missing=src[N].isna()
    for dim in ['primaryexch','tradingstatusflg']:
        group=joined[dim].fillna('UNKNOWN')
        for g,idx in group.groupby(group,sort=True).groups.items():
            for n in N:rows.append(dict(dimension=dim,group=g,characteristic=n,denominator=len(idx),missing=int(missing.loc[idx,n].sum()),rate=float(missing.loc[idx,n].mean())))
    out=pd.DataFrame(rows)
    csv(O/'01_missingness_audit/missingness_by_exchange.csv',out[out.dimension=='primaryexch'])
    csv(O/'01_missingness_audit/missingness_by_trading_status.csv',out[out.dimension=='tradingstatusflg'])
    labels=pd.read_csv(O/'missing_return_labels_872.csv',parse_dates=['formation_date','execution_date','realization_date'])
    last=sec.groupby('permno').agg(security_end=('securityenddt','max'),last_secinfo_end=('secinfoenddt','max'))
    labels=labels.merge(last,on='permno',how='left',validate='many_to_one')
    labels['security_ended_by_execution']=labels.security_end.notna()&labels.security_end.le(labels.execution_date)
    labels['security_ended_inside_holding_interval']=labels.security_end.gt(labels.execution_date)&labels.security_end.le(labels.realization_date)
    labels['reason']='UNRESOLVED: no observed nonmissing returns in cached interval check; no event-level delisting evidence'
    labels.loc[labels.security_ended_by_execution,'reason']='Security end date on/before execution; not proof of delisting payout treatment'
    labels.loc[labels.security_ended_inside_holding_interval,'reason']='Security end date inside interval; delisting-return handling still unverified'
    csv(d/'missing_return_diagnostics.csv',labels)
    csv(d/'momentum_history_diagnostics.csv',pd.read_csv(O/'roe_momentum_warmup_audit.csv'))
    js(d/'supplemental_provenance.json',dict(raw_annual=dict(path=str(rawpath),sha256=sha(rawpath)),
        security_history=dict(path=str(sp),sha256=sha(sp)),security_interval_overlap_permnos=len(badids),
        classified_rows=int(good.sum()),unknown_rows=int((~good).sum()),
        limitations='Historical security records supplement exchange diagnostics only; no daily-price/return scan, no feature or sample change. Raw-clean comparison uses latest files in authoritative root, never legacy.'))
    print('Supplemental latest-source diagnostics saved; raw-clean field-loss:',sum(x['raw_nonmissing_clean_missing'] for x in rows) if rows and 'raw_nonmissing_clean_missing' in rows[0] else 'see CSV',flush=True)

def link_corrob():
    d=O/'02_root_cause'
    ex=pd.read_csv(d/'link_identity_impact_keys.csv',dtype={'report_gvkey':str,'active_gvkeys':str},parse_dates=['t'])
    sec=pd.read_parquet(d/'contemporaneous_security_classification.parquet',columns=KEY+['cusip'])
    p=Path(r'E:\Alpha lab data\Data\Data\Compustat\raw\comp_sec_idhist.parquet')
    hist=pd.read_parquet(p);hist['gvkey']=hist.gvkey.astype(str);hist['cusip8']=hist.cusip.astype('string').str[:8]
    # Preserve the documented open-ended 2900 date via microsecond precision;
    # do not coerce it to missing in a nanosecond Timestamp conversion.
    hist['effdate']=hist.effdate.astype('datetime64[us]')
    hist['thrudate']=hist.thrudate.astype('datetime64[us]')
    ex=ex.merge(sec,on=KEY,how='left',validate='one_to_one');ex['cusip8']=ex.cusip.astype('string').str[:8]
    joined=ex.merge(hist.drop(columns='cusip'),on='cusip8',how='left',suffixes=('','_history'))
    target=joined.t.astype('datetime64[us]')
    valid=joined.effdate.le(target)&(joined.thrudate.isna()|joined.thrudate.ge(target))
    active=joined[valid].groupby(KEY).gvkey.agg(lambda x:','.join(sorted(set(x))))
    ex['independent_active_gvkeys']=pd.MultiIndex.from_frame(ex[KEY]).map(active)
    ex['report_company_supported_by_current_CUSIP']=ex.apply(lambda x: isinstance(x.independent_active_gvkeys,str) and x.report_gvkey in x.independent_active_gvkeys.split(','),axis=1)
    ex['unique_other_company_supported']=ex.independent_active_gvkeys.notna()&~ex.independent_active_gvkeys.str.contains(',',na=False)&~ex.report_company_supported_by_current_CUSIP
    ex['interpretation']='Formation identity risk; corporate-accounting continuity and publication timing need adjudication before changing adapter'
    csv(d/'link_identity_CUSIP_corroboration.csv',ex)
    js(d/'link_identity_CUSIP_summary.json',dict(rows=len(ex),M0_feature_rows=int(ex.in_M0_feature_sample.sum()),
        unique_other_company_supported=int(ex.unique_other_company_supported.sum()),
        unique_other_company_in_M0=int((ex.unique_other_company_supported&ex.in_M0_feature_sample).sum()),
        report_company_still_supported=int(ex.report_company_supported_by_current_CUSIP.sum()),
        source_path=str(p),source_sha256=sha(p),
        conclusion='Independent historical CUSIP evidence corroborates entity transitions; it does not alone choose treatment of predecessor financials. Do not silently impose a new active-link-at-formation screen.'))
    print('Historical CUSIP corroboration:',int(ex.unique_other_company_supported.sum()),'unique other company;',int((ex.unique_other_company_supported&ex.in_M0_feature_sample).sum()),'in M0',flush=True)

def finish():
    """Publish an honest acceptance report at the material-methodology stop gate."""
    import os
    os.environ['MPLCONFIGDIR']=str(O/'05_quality_gate/mplconfig')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9})
    q=O/'05_quality_gate';d=O/'03_remediation';a=O/'01_missingness_audit';rc=O/'02_root_cause';pdout=O/'04_panels'
    q.mkdir(exist_ok=True)
    src=pd.read_parquet(O/'pre_imputation_characteristics.parquet').set_index(KEY)
    summary=pd.read_csv(pdout/'m0_m5_sample_summary.csv')
    impact=json.loads((rc/'link_identity_CUSIP_summary.json').read_text())
    # Every old artifact's size/mtime must remain unchanged; hashes for frozen M0
    # and the seven original panel assets are independently recomputed again.
    before=json.loads((O/'phase2_5_step0_inventory.json').read_text())
    changes=[]
    for row in before['inventory']:
        p=R/row['path']
        if p.name in ['PHASE2_5_SPEC.md','PHASE2_5_CHECKPOINT.md']:continue
        if not p.exists() or p.stat().st_size!=row['bytes'] or p.stat().st_mtime_ns!=row['modified_ns']:changes.append(str(p))
    assert not changes,changes
    for row in before['panels']:assert sha(row['path'])==row['sha256']
    base=R/'results/independent_ipca_alpha/l18_alpha_test'
    frozen=json.loads((R/'results/independent_ipca_alpha/phase3a_inference_validation/M0_frozen_inventory.json').read_text())
    assert all(sha(base/n)==v['sha256'] for n,v in frozen.items())
    bm=json.loads((base/'reproducibility_manifest.json').read_text())
    assert all(sha(R/p)==h for p,h in bm['production_hashes'].items())
    remediation=pd.DataFrame([
      dict(id='R01',problem='Fiscal-year gaps',original_behavior='shift previous available annual report',root_cause='170 historical gaps; 25 universe rows',
        affected_keys_reference='annual_gap_evidence.csv + pre_imputation_characteristics.confirmed_fiscal_gap',evidence='M1_correction_impact.csv: zero newly missing effective cells',
        proposed_correction='Only if an effective lag-dependent value is proven wrong',implemented='No effective value correction; preserved M0 values',before_rows=784100,after_rows=784100,temporal_impact='No additional continuity sample screen',status='NO EFFECTIVE CHANGE'),
      dict(id='R02',problem='Formation-time company identity transition',original_behavior='Latest available report attached by historical report-date link; no explicit formation company check',
        root_cause='Report GVKEY differs from formation-date CUSIP-supported GVKEY',affected_keys_reference='02_root_cause/link_identity_CUSIP_corroboration.csv',
        evidence='2463 universe; 1916 M0 feature and labeled rows; all supported by independent historical CUSIP',
        proposed_correction='Resolve predecessor accounting policy; if approved, use only formation-company eligible reports with original release lag and stale rule, retaining original universe and imputation',
        implemented='NOT IMPLEMENTED: material eligibility-policy decision',before_rows=1916,after_rows=None,temporal_impact='Never use a not-yet-available successor report',status='BLOCKED METHODOLOGY REVIEW'),
      dict(id='R03',problem='Old M5 filled invalid denominator',original_behavior='Median filled rd_at even if AT invalid/missing',root_cause='Old generic fundamental imputation',
        affected_keys_reference='02_root_cause/M5_final_spec_difference.json; effective_accounting_inputs.parquet',
        evidence='6720 M1 keys lack positive valid AT',proposed_correction='Final-spec M5 only; exclude invalid AT and median-fill undisclosed XRD only with valid AT',
        implemented='Separate 04_panels/M5_final_spec_panel.parquet; old M5 preserved',before_rows=784100,after_rows=777380,
        temporal_impact='Observed-only formation-month donor; no forward-label eligibility',status='IMPLEMENTED SPECIFICATION ALIGNMENT, NOT M1 REPAIR')])
    csv(d/'remediation_register.csv',remediation)
    csv(d/'pre_post_remediation_comparison.csv',remediation[['id','before_rows','after_rows','implemented','status']])
    js(d/'link_correction_proposal.json',dict(status='UNAPPROVED MATERIAL POLICY; NO M1 CHANGE',
        affected_M0_keys=1916,key_evidence=str(rc/'link_identity_CUSIP_corroboration.csv'),
        exact_proposed_algorithm=[
          'Determine the contemporaneous reporting-company GVKEY from dated historical CUSIP evidence, not current company metadata.',
          'For each affected formation key, retain only that company annual reports satisfying original report-link and availability <= formation constraints and original 549-day age limit.',
          'If no eligible report exists, preserve missing fundamentals; use original market-month imputation in M1; do not carry a different company report or fill raw fields with zero.',
          'Retain original stock universe, price signals, returns and RF. Recalculate only affected fundamental cells and affected monthly transformations into separately named candidate outputs.',
          'Before executing, adjudicate predecessor continuity using issuer history; reject this rule if it misclassifies legitimate predecessor accounting.'],
        not_yet_known='Corrected values, affected-month transformation changes, and exact final corrected panel hash; these are not claimed before implementation.',
        reason_to_stop='Final specification Part 5 requires approval for a material methodology change. Contemporaneous-company eligibility is not established by the original formula alone.'))
    imps=[]
    for row in summary.to_dict('records'):
        p=panel(row['path']).set_index(KEY);raw=src.reindex(p.index)
        for n in [x for x in N if x in p]:
            median=raw[n].isna() if n in N[3:] else pd.Series(False,index=raw.index)
            if row['model'].startswith('M3'):median[:]=False
            if row['model']=='M5_final_spec' and n=='rd_at':median=~raw.xrd_reported|raw.rd_at.isna()
            imps.append(dict(model=row['model'],characteristic=n,denominator_rows=len(p),
                raw_calculation_missing=int(raw[n].isna().sum()),median_imputed_rows=int(median.sum()),median_imputed_rate=float(median.mean()),
                internal_XRD_zero_fill_rows=int((~raw.xrd_reported&raw.rd_at.notna()).sum()) if n=='rd_at' and row['model'] not in ['M5_final_spec','M3-A','M3-B','M3-A_fixed_M1','M3-B_fixed_M1'] else 0,
                BM_TXDITC_PSTK_zero_fill='see source-field audit; not feature-median imputation' if n=='bm' else ''))
    csv(pdout/'m0_m5_missingness_comparison.csv',pd.DataFrame(imps))
    csv(pdout/'m3a_m3b_attribution.csv',pd.read_csv(O/'M3_exclusion_marginal_and_sole.csv'))
    def plot(name,fn):
        dest=q/name
        if dest.exists():return
        fig=fn();fig.tight_layout();fig.savefig(dest,dpi=130);plt.close(fig)
    def heat(df,title,xlabel):
        fig,ax=plt.subplots(figsize=(12,6));im=ax.imshow(df.to_numpy(),aspect='auto',cmap='magma',vmin=-1 if 'correlation' in title else 0,vmax=1)
        ax.set_yticks(range(len(df)));ax.set_yticklabels(df.index);step=max(1,len(df.columns)//10)
        ax.set_xticks(range(0,len(df.columns),step));ax.set_xticklabels([str(x) for x in df.columns[::step]],rotation=45,ha='right')
        ax.set_title(title);ax.set_xlabel(xlabel);fig.colorbar(im,ax=ax);return fig
    monthly=pd.read_csv(a/'missingness_by_month.csv').pivot(index='characteristic',columns='group',values='rate').reindex(N)
    plot('monthly_missingness_heatmap.png',lambda:heat(monthly,'Before feature median imputation (XRD already zero-filled)','Formation month'))
    corr=pd.read_csv(a/'missingness_correlation_matrix.csv').set_index('characteristic').reindex(index=N,columns=N)
    plot('missingness_correlation_heatmap.png',lambda:heat(corr,'Missingness correlation; not a test of MCAR/MAR/MNAR','Characteristic'))
    for dim in ['industry','size_decile','listing_age']:
        f=pd.read_csv(a/f'missingness_by_{dim}.csv').pivot(index='characteristic',columns='group',values='rate').reindex(N)
        plot(f'missingness_by_{dim}.png',lambda f=f,dim=dim:heat(f,'Before feature median imputation',dim))
    def waterfall():
        x=pd.read_csv(O/'accr_bs_root_causes.csv');x=x[x.exclusive_priority_rows>0]
        # Keep exact exclusive total while collecting small tail causes.
        vals=x.exclusive_priority_rows.to_list();labels=x.cause.to_list()
        fig,ax=plt.subplots(figsize=(12,6));remaining=sum(vals)
        assert remaining==237634
        for i,(label,n) in enumerate(zip(labels,vals)):
            ax.bar(i,n,bottom=remaining-n,color='#4477AA');ax.text(i,remaining,str(n),ha='center',va='bottom',fontsize=7);remaining-=n
        ax.set_xticks(range(len(labels)));ax.set_xticklabels(labels,rotation=70,ha='right');ax.set_ylabel('Remaining missing stock-months');ax.set_title('accr_bs field-level exclusive-priority waterfall; order matters');return fig
    plot('accr_bs_root_cause_waterfall.png',waterfall)
    def bmplot():
        x=pd.read_csv(rc/'bm_txditc_pstk_diagnostics.csv');x=x[(x.denominator=='original_universe')&x.field.isin(['txditc','pstk'])]
        fig,ax=plt.subplots(figsize=(7,4));i=np.arange(len(x));ax.bar(i-.18,x.missing,width=.36,label='Missing');ax.bar(i+.18,x.observed_zero,width=.36,label='Reported zero');ax.set_xticks(i);ax.set_xticklabels(x.field);ax.set_ylabel('Universe stock-months');ax.legend();return fig
    plot('BM_TXDITC_PSTK_comparison.png',bmplot)
    def rdplot():
        x=pd.read_csv(rc/'rd_at_zero_fill_audit.csv').iloc[0]
        fig,ax=plt.subplots(figsize=(8,4));labels=['Raw XRD missing','Reported XRD zero','Zero-filled, valid AT','rd_at still missing'];v=[x.xrd_raw_missing,x.observed_xrd_zero,x.artificial_zero_valid_AT,x.rd_missing_after_internal_fill]
        ax.barh(labels,v,color='#228833');ax.set_xlabel('Universe stock-months; categories overlap');return fig
    plot('RD_zero_fill_comparison.png',rdplot)
    def sampleplot():
        x=summary[~summary.model.str.contains('fixed_M1')]
        fig,ax=plt.subplots(figsize=(9,4));ax.bar(x.model,x.stock_months,color='#4477AA');ax.set_ylabel('Feature-valid stock-months');ax.tick_params(axis='x',rotation=30);return fig
    plot('M0_M5_sample_comparison.png',sampleplot)
    gates=pd.DataFrame([
      dict(gate='A Baseline Integrity',status='WARNING',evidence='47 frozen files, seven old panels and seven production hashes pass; no raw CRSP rehash under no-scan constraint'),
      dict(gate='B Missingness Reconciliation',status='WARNING',evidence='18-characteristic counts, three denominators, exact momentum keys, source/RD/BM/industry/decile/age/exchange checks saved; price causes and complete stage-value trace incomplete'),
      dict(gate='C Remediation',status='FAIL',evidence='1916 labeled observations have formation-company identity transitions; predecessor accounting policy unresolved; M1 unchanged'),
      dict(gate='D Panel Integrity',status='WARNING',evidence='Candidate finite inputs, no duplicate keys, labels/RF preserved; fixed-M1 M3 and final-M5 prepared; final acceptance conditional on Gate C and transformation/source-stage verification'),
      dict(gate='E Reproducibility',status='WARNING',evidence='Current source/input/output hashes and cache-only stage commands recorded; no complete cold-start reproduction; old builders not safely resumable')])
    csv(q/'quality_gate_summary.csv',gates)
    coverage=[]
    for n in N:
        coverage.append(dict(characteristic=n,universe_rows=len(src),missing_after_internal_fill=int(src[n].isna().sum()),
            rate_after_internal_fill=float(src[n].isna().mean())))
    rates=pd.DataFrame(coverage)
    summarymd=summary[['model','stock_months','labeled_rows','characteristics','retention_vs_M0']].to_csv(index=False)
    report='''# Phase 2.5 中文审计报告：方法门停止版

日期：2026-12-04（Asia/Shanghai）。**尚未完成最终验收；M1不建议进入Phase 3。**

## 一、结论与停止原因

现有缓存和面板真实可读，M0冻结资产保持不变。原始universe845,691、特征有效784,100、有标签783,228、缺失标签872、292形成月均得到缓存/实际面板交叉核验。61,591个剔除股票月键与Momentum缺失键精确相同，不只是数量相同。

主要阻塞是形成时公司身份：2,463条universe记录的财报GVKEY与形成日历史CUSIP对应GVKEY不同，其中1,916条为M0有标签样本。独立comp_sec_idhist与CRSP历史证券CUSIP交叉核验支持全部这些转换；尚不能据此自动判定前身财报经济上完全不可用。原研究连接按财报日期匹配后继续as-of携带，是否新增“形成时当前公司”资格约束是需核对的方法问题。

已在03_remediation/link_correction_proposal.json列出可审阅方案：按历史形成时公司身份选择符合原发布滞后和549日有效期的财报；没有有效当前公司财报则保留基本面缺失并使用M1原插补，不携带另一公司报告，不变股票宇宙与价格/收益/RF。该方案未实施，也未宣称已有修正后的计量结果。按最终规范Part 5重大方法变更停止条件，等待核对后再决定M1修正。

## 二、已完成的缺失数据核验

以原始universe为主分母，同时独立输出特征有效、有标签样本分母。15项基本面与3项价格均核对；价格不插补。原缺失mask逐键逐值匹配重用，未重复复制大文件。表见01_missingness_audit。

accr_bs缺失237,634（28.0994%）；roe89,093（10.5349%）；bm73,747；capx_at68,698；accr66,233；cfo_at66,208；mom61,591。研发特征47,721（5.6428%）是XRD内部零填之后的缺失，不能称为原始未披露率。before-XRD-zero-fill缺失与字段原始XRD缺失必须按表中不同口径解读。

M01–M10多重原因位图和互斥主因已保存。M03只记录身份风险暴露，不把它单独视为已证实的缺失原因；只有身份标记而无其他原因者仍以M10为主因。价格逐键历史来源尚未补齐，使用M10，不把旧汇总原因强行分配给具体股票月。高合法缺失不等于错误，也不据此声称MCAR/MAR/MNAR。

分月、年、历史行业、形成月市值十分位、上市年龄、利润状态、历史交易所和交易状态汇总已保存；历史证券区间匹配覆盖全部845,691行，无重叠区间证券。没有用当前公司行业替代历史行业，没有按未来收益选择插补或样本。

## 三、专项发现

accr_bs使用当前/前期ACT、CHE、LCT、DLC、TXP、DP及前期AT；字段诊断与优先级排他waterfall保留各项重叠含义。对最新raw与clean年报按(gvkey,datadate)核验7个关键字段，未发现raw非缺失而clean缺失的对应键；这不是对所有清洗版本选择的全面认证。

BM确切公式为CEQ.fillna(SEQ)+TXDITC.fillna(0)-PSTK.fillna(0)，非正BE设缺失；PSTKRV/PSTKL未参与原公式。真实零与人工零分开，SEQ有效观测回退不属于人工零。ROE实际为IB/正的滞后CEQ，并非NI/BE；不能因规范列举NI就改变生产定义。IB、CEQ缺失/零/负值单独报告。

连续财年已有170条历史gap、25条当前universe涉及记录，现有有效特征新增缺失影响为零；因此未为了覆盖率增加连续财年过滤。暖机/年度分块旧证据可复用，但未重新读取日行情做重叠窗口复现。

872条收益缺失沿用已验证interval计数，并补历史security end日期证据；证券终止日期不证明退市收益已正确入账。停牌、日收益缺失、退出时钟、退市收益事件的逐项归因仍未完成；不填零、不擅自追加退市收益。

## 四、M0–M5候选结果与差异

下面为实际文件核验结果；未接受最终数据质量验收的候选不能直接用于正式估计。

```csv
'''+summarymd+'''```

M1目前与M0的股票月键和18项标准化值精确相同；没有把小幅缓存重构舍入差异当成数据修复。M2沿用原研发内部零填，行业月donor规则不与M5混合。M4与M1同键且保留17项值。M3-A/B已有重新标准化版本，本轮另存fixed-M1版本；两者不能混称一种变换。

M3-A相对B额外剔除23,218条，属于TXDITC人工零填的独立影响；PSTK独立额外影响0。完整边际、单独和交叉排除表见m3a_m3b_attribution.csv及原交叉键表，不能相加边际数量。行业、市值、年龄、时间构成现已在04_panels/sample_composition.csv刷新，原旧表保留。

旧M5对无效AT也执行rd_at中位数插补，与最终规范新增限制不一致。本轮旧M5不动，另存M5_final_spec：排除6,720条无有效正AT的M1键，保留777,380条特征样本、776,522条有标签样本；仅rd_at改动，其它17项取相同键M1值。研发donor只用真实披露XRD且AT有效的当月观测，真零保留。该变化是M5实验定义对齐，不是偷偷修改M1。

## 五、质量门与尚未完成的交付

Gate A WARNING：M0、估计/Bootstrap、生产代码身份PASS；没有重扫CRSP作当前原始全文件哈希认证。最新clean年报hash与Phase2一致，新读取raw年报/证券历史/CUSIP历史hash已记录。

Gate B WARNING：计数、三分母、mask、字段及系统性诊断存在；逐原始价格输入、完整九阶段值账本、全部股票月的详细暖机/暂停原因未完成。已有列不能冒充全部阶段原始值。

Gate C FAIL：1,916条有标签样本的公司转换处理未核定，禁止M1最终接受及进入Phase3。

Gate D WARNING：候选重复键0、非有限模型输入0、公共键收益/RF/标签与M0精确一致；新增fixed-M1及M5最终口径文件通过这些检查。完整变换重构及闭环归因仍未完成，不把结构检查当成最终PASS。

Gate E WARNING：逐文件hash、脚本、输入版本、当前manifest可检查；旧脚本并非完整幂等可续跑，原始数据冷启动复现未做。新恢复入口对已有不同内容拒绝覆盖。

尚缺完整逐阶段数值账本、原始价格及日收益事件级诊断、关联状态全universe汇总、未决身份案例最终政策与必要修正、最终修正后面板验收。最终规范所要求的这些交付不是本报告的已完成项；pending_tasks_current.csv逐项记录。未为凑齐文件名创建空数据或伪PASS。

## 六、PIT与推断边界

Compustat为RESTATED，固定发布滞后不能消除修订型前视；历史调整价的版本风险保留。没有as-reported版本，不声称严格PIT。没有连接WRDS、使用legacy、构造L36或修改生产策略/原始数据。

原M0经验p=0，修正p=0.000999000999，95%精确Monte Carlo区间[0,0.003682083897]；这是保留的旧独立月推断，不是本轮新Bootstrap。原M0和未来block设计均用unrestricted B_U/F_U去alpha；restricted-fit DGP是另一未批准设计。未新增任何Bootstrap实现或执行。

## 七、下一步与审批范围

先核对link_correction_proposal.json中的前身财报政策及形成时公司资格方案，再决定是否修正独立研究适配器；现阶段不改变M1。剩余数值追溯和定向日行情诊断只应读取所需字段/区间，不能未经计划全量扫描CRSP。M0–M5所有原文件仍可复用为冻结候选，变更另存并记录影响。Phase3估计与所有Bootstrap继续禁止；本报告不请求直接批准估计。
'''
    save(O/'phase2_5_final_report_cn.md',report)
    pending=pd.DataFrame([
        dict(task='Formation-company/predecessor accounting policy',status='BLOCKED',next_action='Review concrete proposal before M1 research-adapter changes'),
        dict(task='Per-observation complete nine-stage value ledger',status='PARTIAL',next_action='Use saved accounting source/effective fields, raw cache and transforms; no invented raw-price inputs'),
        dict(task='Price warmup and return-event attribution',status='PARTIAL',next_action='Plan bounded rowgroup reads only; do not rescan entire CRSP'),
        dict(task='Match-status systematic missingness',status='PARTIAL',next_action='Reconcile cached report/current-link statuses across universe'),
        dict(task='Final transformation and donor verification',status='PARTIAL',next_action='Independently validate cached candidate values, donor thresholds, and processing stages'),
        dict(task='Final acceptance',status='FAIL',next_action='Close material identity issue and pending audit before Phase3')])
    csv(O/'00_inventory/pending_tasks_current.csv',pending)
    completed=pd.DataFrame([
        dict(task='Inventory with real artifact hashes',status='PASS'),dict(task='Raw mask and three-denominator counts',status='PASS'),
        dict(task='Momentum excluded-key equality',status='PASS'),dict(task='Latest accounting field diagnostics',status='PASS'),
        dict(task='Independent historical CUSIP corroboration',status='PASS'),dict(task='Exchange and other cache diagnostics',status='PASS'),
        dict(task='M3 fixed-M1 diagnostic assets',status='PASS'),dict(task='Final-spec M5 denominator alignment',status='PASS'),
        dict(task='Original files and frozen inference preservation',status='PASS')])
    csv(O/'00_inventory/completed_tasks_current.csv',completed)
    checkpoint='''# PHASE2_5_CHECKPOINT — 最终规范恢复

2026-12-04 Asia/Shanghai；状态：METHOD POLICY GATE / NOT READY FOR PHASE 3。

最终规格v1.2，原文PHASE2_5_FINAL_EXECUTION_SPEC_v1.0.md；旧规格v1.1、旧Step0检查点已归档。完整报告：results/independent_ipca_alpha/phase2_5_missing_data/phase2_5_final_report_cn.md。

已保存：00_inventory逐文件清单；01三分母/mask核验与系统诊断；02最新年报字段、raw-clean、证券历史及CUSIP证据；03修复登记和未实施的link政策提案；04既有面板引用、新M3固定M1变换和M5_final_spec候选；05质量门及9张实际数据图。

Step0已扩充；Step1/2完成缓存可核验部分但非全部原始输入/九阶段追溯；Step3因重大公司转换政策未决而未闭环。04中的新增文件只是可独立准备的候选诊断，不代表已跳过Step3完成正式验收。最终质量Gate A WARNING/B WARNING/C FAIL/D WARNING/E WARNING。

最重要未决项：2463条形成时公司身份转换，1916条进入M0有标签样本；历史CUSIP独立支持全部转换。原连接仅约束报告日期，新形成时公司资格及前身财报处理需方法核对；不得静默加入筛选。具体提案03_remediation/link_correction_proposal.json，未改变M1。

旧M5保留；新M5_final_spec777380条特征/776522条有标签；M3-A314105/313867；M3-B337323/337071；M0/M1/M2/M4仍784100/783228。原7份面板hash、47份M0冻结文件和7份生产代码再次通过核验。未重扫CRSP，无新增IPCA/Bootstrap，无生产/原始数据修改。

确切下一动作：阅读公司转换提案及02_root_cause/link_identity_CUSIP_corroboration.csv，请用户核定前身财报政策；批准具体处理后仅在独立研究代码修正相关键及相关月变换。另补完整九阶段账本与定向价格/收益诊断。不得把本轮候选资产作为最终PASS，也不自动进入Phase3。

可重播阶段命令：.venv_ipca\\Scripts\\python.exe research/ipca_alpha/missing_data/resume_final_spec.py [inventory|audit|rootcause|panels|supplemental|link_corrob|finish]。阶段输出不同则拒绝覆盖；不要盲目重跑inventory（它包含旧规格快照），先读manifest。旧M3构建器禁止直接续跑。

执行记录：audit首轮因M0同时含t/formation_date导致键维度重复，已修正读取适配后成功，未改输入；CUSIP首轮因date/Timestamp比较失败，改为微秒日期保留2900开放终点后成功。没有隐藏重试或将未运行算作PASS。
'''
    # Explicitly authorized checkpoint update; preserve previous bytes first.
    current=C/'PHASE2_5_CHECKPOINT.md'
    if current.read_bytes()!=(C/'PHASE2_5_CHECKPOINT_step0.md').read_bytes():
        if current.read_text(encoding='utf-8')!=checkpoint:raise RuntimeError('Checkpoint changed outside this run')
    current.write_text(checkpoint,encoding='utf-8')
    save(O/'PHASE2_5_CHECKPOINT.md',checkpoint)
    stage_status={'00_inventory':'PASS','01_missingness_audit':'PARTIAL','02_root_cause':'PARTIAL','03_remediation':'BLOCKED METHODOLOGY','04_panels':'CANDIDATES; FINAL ACCEPTANCE PENDING','05_quality_gate':'FAIL: NOT READY FOR PHASE3'}
    for folder,status in stage_status.items():
        files=[dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted((O/folder).rglob('*')) if p.is_file() and p.name!='stage_manifest.json' and 'mplconfig' not in p.parts]
        js(O/folder/'stage_manifest.json',dict(date='2026-12-04',status=status,code_path=str(Path(__file__).relative_to(R)),code_sha256=sha(__file__),outputs=files))
    files=[dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(O.rglob('*')) if p.is_file() and p.name!='reproducibility_manifest.json' and 'mplconfig' not in p.parts]
    js(O/'reproducibility_manifest.json',dict(date='2026-12-04',status='INCOMPLETE; MATERIAL POLICY GATE',outputs=files,
        code_hashes={str(p.relative_to(R)):sha(p) for p in C.glob('*.py')},
        baseline_sha256=EXPECTED,frozen_M0_files_verified=len(frozen),old_panels_unchanged=True,production_unchanged=True,
        raw_data_hash_limit='Latest annual hash matches Phase2; supplemental sources hashed; CRSP and other unchanged raw references not freshly rehashed.',
        no_new_estimation=True,no_new_bootstrap=True,stage_status=stage_status))
    print('Report, plots, registers, stage manifests and checkpoint saved. STOP at material-methodology gate; no Phase3.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['inventory','audit','rootcause','panels','supplemental','link_corrob','finish']);a=p.parse_args()
    {'inventory':inventory,'audit':audit,'rootcause':rootcause,'panels':panels,'supplemental':supplemental,'link_corrob':link_corrob,'finish':finish}[a.step]()
