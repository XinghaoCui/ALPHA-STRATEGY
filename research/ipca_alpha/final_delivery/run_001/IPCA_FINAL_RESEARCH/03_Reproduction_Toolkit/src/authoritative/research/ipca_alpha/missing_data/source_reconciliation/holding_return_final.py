"""Read-only sources, versioned holding integrity audit. Never estimates models."""
import sys,json,hashlib,subprocess,io
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as ds
sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'results/independent_ipca_alpha/phase2_5_missing_data'
OLD=BASE/'source_reconciliation_20261204'
OUT=BASE/'holding_return_final_validation_20261204'
DATA=Path(r'E:\Alpha lab data\Data\Data')
PANEL=BASE/'formation_current_gvkey_20261204/02_M1_repair/M1_current_gvkey_panel.parquet'
ARCH=Path(r'E:\Alpha lab data\Data\crsp_daily_raw.rar')
OUT.mkdir(parents=True,exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def js(p,x):
 Path(p).parent.mkdir(parents=True,exist_ok=True)
 Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def dates(f):
 for c in f.columns:
  if pd.api.types.is_datetime64_any_dtype(f[c]):f[c]=f[c].dt.as_unit('ns')
 return f
def panel():
 assert sha(PANEL)=='bf198bdb246b8a612fb1955889f7f606e6b52f20f64954376ad2926da4c04302'
 f=dates(pd.read_parquet(PANEL,columns=['permno','formation_date','execution_date','realization_date','raw_stock_return','label_available']))
 return f[f.label_available].reset_index(drop=True)
def archive35():
 keys=dates(pd.read_parquet(OLD/'positive_label_boundary_gaps.parquet'))
 meta=json.loads((ROOT/'research/ipca_alpha/phase2_5c/archive_metadata.json').read_text(encoding='utf-8'))
 record=next(x for x in meta if x['path']==str(ARCH))
 assert ARCH.stat().st_size==record['bytes'] and ARCH.stat().st_mtime_ns==record['mtime_ns']
 months=sorted({str(m) for r in keys.itertuples() for m in pd.period_range(r.execution_date,r.realization_date,freq='M')})
 frames=[]; inventory=[]
 for m in months:
  member=m+'.parquet'
  proc=subprocess.run([r'C:\Program Files\WinRAR\UnRAR.exe','p','-inul','-cfg-','-p-',str(ARCH),member],capture_output=True,check=True)
  tab=pq.read_table(pa.BufferReader(proc.stdout));f=dates(tab.to_pandas())
  selected=keys[(keys.execution_date.dt.to_period('M')<=pd.Period(m))&(keys.realization_date.dt.to_period('M')>=pd.Period(m))]
  mask=np.zeros(len(f),bool)
  for r in selected.itertuples():mask|=(f.permno.eq(r.permno)&f.date.between(r.execution_date,r.realization_date)).to_numpy()
  frames.append(f[mask]);inventory.append(dict(member=member,decoded_rows=len(f),selected_rows=int(mask.sum()),uncompressed_sha256=hashlib.sha256(proc.stdout).hexdigest()))
  print('archive',m,len(f),int(mask.sum()),flush=True)
 target=ROOT/'research_data/ipca_alpha/supplements/20261204_holding_local'
 target.mkdir(parents=True,exist_ok=True)
 pd.concat(frames,ignore_index=True).to_parquet(target/'raw_35_windows.parquet',index=False)
 js(target/'source_manifest.json',dict(source=str(ARCH),source_sha256=sha(ARCH),source_stat=record,members=inventory,policy='UnRAR p to RAM only; no disk archive extraction; subset only. Original upstream eligibility-filtered archive, not unfiltered WRDS.'))
def screen():
 f=panel();f['year']=f.execution_date.dt.year
 cal=pd.DatetimeIndex(pd.read_parquet(DATA/'CRSP/ff_factors_daily.parquet',columns=['date']).date).sort_values().unique()
 source=ds.dataset(DATA/'CRSP/crsp_clean_daily.parquet',format='parquet')
 parts=[]
 for year,g in f.groupby('year'):
  dest=OUT/f'screen_cache/{year}.parquet';dest.parent.mkdir(exist_ok=True)
  if dest.exists():
   m=json.loads(dest.with_suffix('.json').read_text());source_stat=(DATA/'CRSP/crsp_clean_daily.parquet').stat()
   assert m['sha256']==sha(dest) and m['panel_sha256']==sha(PANEL)
   assert m['source_bytes']==source_stat.st_size and m['source_mtime_ns']==source_stat.st_mtime_ns
   parts.append(pd.read_parquet(dest));print('reuse',year,flush=True);continue
  lo=g.execution_date.min();hi=g.realization_date.max()
  daily=dates(source.to_table(columns=['permno','date','exchcd','prc','adjclose','delret'],filter=(ds.field('date')>=lo)&(ds.field('date')<=hi)&ds.field('permno').isin(g.permno.unique().tolist())).to_pandas())
  daily=daily[daily.exchcd.isin([1,2,3])].sort_values(['permno','date'])
  groups={int(k):v for k,v in daily.groupby('permno',sort=False)};rows=[]
  for permno,q in g.groupby('permno',sort=False):
   d=groups.get(int(permno),daily.iloc[:0]);pos=cal.get_indexer(d.date);assert (pos>=0).all()
   a=cal.get_indexer(q.execution_date);b=cal.get_indexer(q.realization_date);assert ((a>=0)&(b>=0)).all()
   left=np.searchsorted(pos,a,side='right');right=np.searchsorted(pos,b,side='right');n=right-left
   e=np.searchsorted(pos,a);x=np.searchsorted(pos,b)
   def present(idx,target):
    ans=np.zeros(len(idx),bool);ok=idx<len(pos);ans[ok]=pos[idx[ok]]==target[ok];return ans
   ep=present(e,a);xp=present(x,b)
   first=np.full(len(q),-1);last=first.copy();ok=n>0;first[ok]=pos[left[ok]];last[ok]=pos[right[ok]-1]
   terminal=d.delret.notna().to_numpy();cum=np.r_[0,np.cumsum(terminal)];nt=cum[right]-cum[left]
   z=q.copy();z['entry_present']=ep;z['exit_present']=xp;z['expected_sessions']=b-a;z['observed_sessions']=n
   z['missing_sessions']=b-a-n;z['internal_gap_sessions']=np.where(ok,last-first+1-n,0)
   z['terminal_components']=nt;z['first_observed_return_date']=[cal[v] if v>=0 else pd.NaT for v in first]
   z['last_observed_return_date']=[cal[v] if v>=0 else pd.NaT for v in last]
   for col in ['prc','adjclose']:
    valid=np.zeros(len(q),bool);valid[ep]=np.isfinite(d[col].to_numpy()[e[ep]])&(d[col].to_numpy()[e[ep]]>0)
    z['entry_'+col+'_valid']=valid
   z['structural_flag']=(~ep)|(~xp)|(z.missing_sessions>0)
   rows.append(z)
  result=pd.concat(rows,ignore_index=True);result.to_parquet(dest,index=False);parts.append(result)
  js(dest.with_suffix('.json'),dict(year=int(year),rows=len(result),sha256=sha(dest),source_bytes=(DATA/'CRSP/crsp_clean_daily.parquet').stat().st_size,source_mtime_ns=(DATA/'CRSP/crsp_clean_daily.parquet').stat().st_mtime_ns,panel_sha256=sha(PANEL),scope='clean source structure only; exchange 1/2/3 matches original pivot; (entry,exit] returns'))
  print('screen',year,len(result),'flagged',int(result.structural_flag.sum()),flush=True)
 allf=pd.concat(parts,ignore_index=True);assert len(allf)==783228 and not allf.duplicated(['permno','formation_date']).any()
 allf.to_parquet(OUT/'full_panel_holding_boundary_screen.parquet',index=False)
 allf.to_csv(OUT/'full_panel_holding_boundary_screen.csv',index=False)
def classify(reuse_screen=False):
 f=dates(pd.read_parquet(OUT/'full_panel_holding_boundary_screen.parquet'))
 old=dates(pd.read_parquet(OLD/'positive_label_boundary_gaps.parquet'))
 history=dates(pd.read_parquet(DATA/'Compustat/raw/crsp_secinfo.parquet'))
 hg={int(k):g.sort_values('secinfostartdt') for k,g in history.groupby('permno')}
 attrs=['tradingstatusflg','primaryexch','conditionaltype','sharetype','securitytype','securitysubtype','usincflg','issuertype']
 def at(p,t):
  g=hg.get(int(p))
  if g is None:return {}
  q=g[(g.secinfostartdt<=t)&(g.secinfoenddt.isna()|(g.secinfoenddt>=t))]
  return q.iloc[0][attrs].to_dict() if len(q)==1 else {}
 def exclusions(a):
  allowed={'tradingstatusflg':['A'],'primaryexch':['N','A','Q'],'conditionaltype':['RW'],'sharetype':['NS'],'securitytype':['EQTY'],'securitysubtype':['COM'],'usincflg':['Y'],'issuertype':['ACOR','CORP']}
  return '|'.join(k+'='+str(a[k]) for k,v in allowed.items() if k in a and a[k] not in v)
 f['previous35']=pd.MultiIndex.from_frame(f[['permno','formation_date']]).isin(pd.MultiIndex.from_frame(old[['permno','t']]))
 if not reuse_screen:
  f['economic_class']='STRUCTURE_COMPLETE_ONLY';f['exit_history_exclusions']='';f['entry_history_exclusions']=''
 f['classification_scope']='clean structure; not raw certification'
 f['entry_execution_price_unverified']=~f.entry_prc_valid
 for i,r in (f.iloc[:0] if reuse_screen else f[f.structural_flag]).iterrows():
  a=at(r.permno,r.realization_date);e=at(r.permno,r.execution_date);reason=exclusions(a)
  f.at[i,'exit_history_exclusions']=reason;f.at[i,'entry_history_exclusions']=exclusions(e)
  # Terminal vectors are already composed in clean; source-event timing was audited previously, not repeated.
  if not r.entry_present:cl='D'
  elif r.terminal_components>0:cl='A_CANDIDATE'
  elif reason and a.get('tradingstatusflg')=='A':cl='C'
  elif a.get('tradingstatusflg')=='H':cl='B_CANDIDATE'
  else:cl='G'
  f.at[i,'economic_class']=cl
 events=dates(pd.read_parquet(OLD/'delisting_event_reconciliation.parquet'))
 evmap=events.set_index('permno').source_event_date
 f['known_source_event_date']=f.permno.map(evmap)
 f['known_source_event_inside']=(f.known_source_event_date>f.execution_date)&(f.known_source_event_date<=f.realization_date)
 verified_events=events[events.comparison_status.eq('COMPARABLE')].set_index('permno').source_event_date
 tdate=f.permno.map(verified_events)
 # Exact terminal attachment already independently verified by the prior audit. Require gap-free observed path to that date.
 calendar=pd.DatetimeIndex(pd.read_parquet(DATA/'CRSP/ff_factors_daily.parquet',columns=['date']).date)
 expected_to_event=calendar.get_indexer(tdate)-calendar.get_indexer(f.execution_date)
 terminal_ok=f.entry_present&f.terminal_components.gt(0)&f.known_source_event_inside&f.last_observed_return_date.eq(tdate)&f.internal_gap_sessions.eq(0)&f.observed_sessions.eq(expected_to_event)
 f.loc[terminal_ok,'economic_class']='A'
 raw=dates(pd.read_parquet(ROOT/'research_data/ipca_alpha/supplements/20261204_holding_local/raw_35_windows.parquet'))
 cal=pd.DatetimeIndex(pd.read_parquet(DATA/'CRSP/ff_factors_daily.parquet',columns=['date']).date)
 details=[];rawdetails=[]
 full_hist=dates(pd.concat([pd.read_parquet(OLD/'local_cache'/n) for n in ['no_event_full_history.parquet','unmatched_event_full_history.parquet']],ignore_index=True))
 for r in old.itertuples():
  q=raw[(raw.permno==r.permno)&raw.date.between(r.execution_date,r.realization_date)].sort_values('date')
  z=f[(f.permno==r.permno)&f.formation_date.eq(r.t)].iloc[0].to_dict()
  expected=cal[(cal>=r.execution_date)&(cal<=r.realization_date)]
  absent=expected.difference(pd.DatetimeIndex(q.date))
  null=q[q.ret.isna()];a=at(r.permno,r.realization_date)
  if not z['entry_present']:cl='D';reason='Original archive entry row has NULL price/return; execution unverified. Do not substitute adjacent price.'
  elif z['internal_gap_sessions']>0 and len(null):cl='E';reason='Original raw return/price NULL; later finite daily return exists but cumulative coverage of missing session is not established.'
  elif a.get('tradingstatusflg')=='A' and exclusions(a):cl='C';reason='Post-formation security eligibility changed; archive uses same upstream pool filter. Held return not recovered from filtered archive.'
  elif a.get('tradingstatusflg')=='H':cl='B';reason='Security history H at exit; suspension candidate. Planned exit execution/return coverage not certified.'
  else:cl='G';reason='Security history X/NT or missing evidence; no source event within holding. Do not invent liquidation/cash rule.'
  z.update(economic_class=cl,reason=reason,confirmed_calculation_error=False,corrected_return=np.nan,source_raw_rows=len(q),source_raw_null_return_rows=len(null),source_raw_absent_dates='|'.join(str(d.date()) for d in absent),source_raw_null_dates='|'.join(str(d.date()) for d in null.date),source_event_inside=bool(r.source_event_inside),status='UNRESOLVED_VALUE_OR_METHOD',raw_version='2026-11-26 manifest; exact selected member hashes recorded')
  # Reuse prior clean cache to compare all available same-window raw returns/prices.
  frames=[]
  for year in range(r.execution_date.year,r.realization_date.year+1):
   p=OLD/f'local_cache/targeted_{year}.parquet'
   if p.exists():frames.append(pd.read_parquet(p,filters=[('permno','==',r.permno),('date','>=',r.execution_date),('date','<=',r.realization_date)]))
  frames.append(full_hist[(full_hist.permno==r.permno)&full_hist.date.between(r.execution_date,r.realization_date)])
  clean=dates(pd.concat(frames,ignore_index=True)).drop_duplicates(['permno','date'])
  clean=clean[clean.exchcd.isin([1,2,3])]
  assert len(clean[clean.date.gt(r.execution_date)])==z['observed_sessions'],(r.permno,'cache is not complete for this exact window')
  overlap=q.merge(clean,on=['permno','date'],suffixes=('_raw','_clean'))
  z['raw_clean_overlap_rows']=len(overlap);z['raw_clean_return_revisions']=int((~np.isclose(overlap.ret_raw,overlap.ret_clean,rtol=0,atol=1e-12,equal_nan=True)).sum())
  z['finite_raw_omitted_from_clean']=int((q.ret.notna()&q.delflg.ne('Y')&~q.date.isin(clean.date)).sum())
  if z['raw_clean_return_revisions'] or z['finite_raw_omitted_from_clean']:z['economic_class']='G';z['reason']+=' Version/downstream discrepancy requires review.'
  details.append(z)
  for day in absent:
   rawdetails.append(dict(permno=r.permno,formation_date=r.t,date=day,source_observation='ABSENT_UPSTREAM_FILTERED_ARCHIVE',**at(r.permno,day)))
  for row in null.itertuples():rawdetails.append(dict(permno=r.permno,formation_date=r.t,date=row.date,source_observation='PRESENT_NULL_RETURN_AND_PRICE',**at(r.permno,row.date)))
 audit=pd.DataFrame(details);audit.to_csv(OUT/'holding_return_final_audit.csv',index=False)
 mapping=audit.set_index(['permno','formation_date']).economic_class
 for i,r in f[f.previous35].iterrows():f.at[i,'economic_class']=mapping.loc[(r.permno,r.formation_date)]
 f.to_parquet(OUT/'full_panel_holding_boundary_screen.parquet',index=False)
 f.to_csv(OUT/'full_panel_holding_boundary_screen.csv',index=False)
 pd.DataFrame(rawdetails).to_csv(OUT/'holding35_missing_day_attribution.csv',index=False)
 un=events[events.comparison_status.ne('COMPARABLE')]
 assert len(un)==13
 un.to_csv(OUT/'remaining13_event_status.csv',index=False)
 summary=f.groupby(['structural_flag','previous35','economic_class'],dropna=False).size().rename('stock_months').reset_index()
 summary.to_csv(OUT/'screen_reason_summary.csv',index=False)
 f.groupby(['year','structural_flag','economic_class']).size().rename('stock_months').reset_index().to_csv(OUT/'screen_year_summary.csv',index=False)
 js(OUT/'holding_screen_summary.json',dict(rows=len(f),flagged=int(f.structural_flag.sum()),beyond35=int((f.structural_flag&~f.previous35).sum()),missing_entry=int((~f.entry_present).sum()),missing_exit=int((~f.exit_present).sum()),internal_gap=int((f.internal_gap_sessions>0).sum()),terminal_component_flagged=int((f.structural_flag&f.terminal_components.gt(0)).sum()),original35_classes=audit.economic_class.value_counts().to_dict(),raw_clean_revisions=int(audit.raw_clean_return_revisions.sum()),finite_raw_omissions=int(audit.finite_raw_omitted_from_clean.sum()),known_source_event_coverage='914 targeted events only; not all securities'))
 print(summary.to_string(index=False));print(audit[['permno','formation_date','economic_class','raw_clean_return_revisions','finite_raw_omitted_from_clean']].to_string(index=False))
def report():
 summary=json.loads((OUT/'holding_screen_summary.json').read_text())
 f=pd.read_parquet(OUT/'full_panel_holding_boundary_screen.parquet');audit=pd.read_csv(OUT/'holding_return_final_audit.csv')
 summary.update(nonterminal_flags=int((f.structural_flag&f.terminal_components.eq(0)).sum()),nonterminal_flags_beyond35=int((f.structural_flag&~f.previous35&f.terminal_components.eq(0)).sum()),verified_prior_event_terminal_flags=int((f.structural_flag&f.economic_class.eq('A')).sum()),other_terminal_candidates=int((f.structural_flag&f.economic_class.eq('A_CANDIDATE')).sum()),entry_raw_price_unverified=int(f.entry_execution_price_unverified.sum()),entry_adjclose_missing=int((~f.entry_adjclose_valid).sum()))
 js(OUT/'holding_screen_summary.json',summary)
 assert len(audit)==35 and f.previous35.sum()==35 and f[f.previous35].structural_flag.all()
 assert f.missing_sessions.ge(0).all() and f.internal_gap_sessions.ge(0).all()
 # Independent targeted-cache comparison of the new vectorized screen against its earlier 35-key evidence.
 previous=pd.read_parquet(OLD/'positive_label_boundary_gaps.parquet')
 check=f.merge(previous,left_on=['permno','formation_date'],right_on=['permno','t'])
 assert check.entry_present.eq(check.entry_observation_present).all()
 assert check.exit_present.eq(check.planned_exit_observation_present).all()
 assert check.observed_sessions.eq(check.observed_rows).all()
 assert check.expected_sessions_x.eq(check.expected_sessions_y).all()
 prior=json.loads((OLD/'reproducibility_manifest.json').read_text(encoding='utf-8'))
 integrity=[]
 for r in prior['files']:
  p=ROOT/r['path'];actual=sha(p);assert actual==r['sha256'],str(p)
  integrity.append(dict(path=str(p),sha256=actual,kind='prior_audit_output'))
 for p,h in prior['production_hashes_verified'].items():
  assert sha(ROOT/p)==h,p
  integrity.append(dict(path=str(ROOT/p),sha256=h,kind='production_code'))
 frozen=json.loads((ROOT/'results/independent_ipca_alpha/phase3a_inference_validation/M0_frozen_inventory.json').read_text())
 for name,r in frozen.items():
  p=ROOT/'results/independent_ipca_alpha/l18_alpha_test'/name;assert sha(p)==r['sha256'],str(p)
  integrity.append(dict(path=str(p),sha256=r['sha256'],kind='M0_estimates_bootstrap'))
 # Read paths and hashes from the existing accepted handoff without rebuilding or rewriting any panel.
 for line in (OLD/'PHASE3_HANDOFF.md').read_text(encoding='utf-8').splitlines():
  if line.startswith('| M'):
   cols=[v.strip() for v in line.split('|')[1:-1]];p=Path(cols[1]);h=cols[2];assert sha(p)==h,str(p)
   integrity.append(dict(path=str(p),sha256=h,kind='frozen_panel',model=cols[0]))
 js(OUT/'preservation_verification.json',dict(verified=integrity,prior_audit_files=len(prior['files']),frozen_estimate_files=len(frozen),screen35_checks='entry/exit/counts agree for all35; no 997 return/Momentum/event recalculation',all_preserved=True))
 # Same exact 35 windows remain a bounded first batch; new risks do not automatically expand downloads.
 request=json.loads((OLD/'remaining_source_data_request.json').read_text(encoding='utf-8'))
 keys=pd.read_csv(OLD/'holding_return_followup_request_keys.csv')
 keys.to_csv(OUT/'holding_return_followup_request_keys.csv',index=False)
 sql=(OLD/'holding_window_followup.sql').read_text(encoding='utf-8')
 import re
 parsed=re.findall(r"\((\d+), DATE '([0-9-]+)', DATE '([0-9-]+)'\)",sql)
 assert set(parsed)=={(str(r.permno),r.execution_date,r.realization_date) for r in keys.itertuples()}
 assert 'WHERE' not in sql.upper() and 'LEFT JOIN crsp.stksecurityinfohist' in sql
 (OUT/'holding_window_followup.sql').write_text(sql,encoding='utf-8')
 rq=request['required_requests'][0]
 rq.update(exact_identifier_windows_file=str(OUT/'holding_return_followup_request_keys.csv'),prepared_SQL=str(OUT/'holding_window_followup.sql'),reason='All35 still lack either unfiltered held history, executable entry evidence or missing-day return coverage. Existing filtered raw RAR inspected first. No expansion beyond these35 windows.',execution_status='NOT EXECUTED',join_audit='permno/date window only, dated LEFT JOIN status; no post-formation pool predicate. Preserve NULLs/Y and overlapping history records for explicit reconciliation.')
 request.update(new_screen_flags=summary['flagged'],new_screen_flags_beyond35=summary['beyond35'],automatic_scope_expansion=False,supplement_destination=str(ROOT/'research_data/ipca_alpha/supplements/20261204_holding_wrds_v1'),archival_requirements=['Original CSV and SQL','actual query timestamp/timezone','source/table/version metadata','SHA256 per file','no replacement of prior data'],further_conditional_evidence='For3 source NULL cases, first inspect returned same-window records. Only if still unresolved request exact security/day return-span definition or same-version cumulative price adjustment evidence; no adjacent-price replacement.')
 js(OUT/'remaining_source_data_request.json',request)
 rows=[]
 for r in audit.itertuples():rows.append(dict(permno=r.permno,formation_date=r.formation_date,economic_class=r.economic_class,status='EVIDENCE_REQUIRED',confirmed_calculation_error=False,current_value_changed=False,corrected_value_available=False,action='35-window unfiltered source query; execution/coverage adjudication',feature_donors_frozen=True))
 pd.DataFrame(rows).to_csv(OUT/'remediation_register.csv',index=False)
 gates=[]
 for r in pd.read_csv(OLD/'final_gate_status.csv').itertuples():
  letter=r.gate[0];status='FAIL' if letter=='D' else ('PASS' if letter in ['A','C'] else 'WARNING')
  explanation={'A':'M0/production/all panels and prior audit output hashes verified; source scope/version limitations remain disclosed.','B':'Prior attribution reused. New clean structure screen covers all783228 labels; only35 windows decoded from raw RAR. Not full raw certification.','C':'Approved identity repair retained; no verified new numeric label replacement, no features/donors/panels rebuilt.','D':'Material holding-return uncertainty remains: post-formation eligibility truncation and unverified entry/missing-day coverage. FAIL is acceptance blocked, not a claim that every flagged label is wrong.','E':'Versioned code, yearly caches, source/member/output hashes and deterministic checks recorded; no cold-start raw/model certification.'}[letter]
  gates.append(dict(gate=r.gate,status=status,evidence=explanation,previous_status=r.status))
 quality=dict(date='2026-12-04 Asia/Shanghai',gates=gates,Gate_D='FAIL',operational_state='BLOCKED_PENDING_TARGETED_SOURCE_AND_ECONOMIC_ADJUDICATION',phase3_ready=False,execute=False,confirmed_F_errors_among35=int(audit.confirmed_calculation_error.sum()),numeric_errors_not_identifiable=True,M1_changed=False,M2_M5_changed=False,**summary)
 js(OUT/'final_quality_gate_summary.json',quality)
 config=json.loads((OLD/'phase3_execution_config.json').read_text(encoding='utf-8'))
 config.update(gate_D_status_file=str(OUT/'final_quality_gate_summary.json'),status='BLOCKED; HOLDING INTEGRITY UNRESOLVED',execute=False,explicit_user_execution_approval=False,read_only_preflight_command=None,read_only_preflight_note='Read this version final_quality_gate_summary.json and hash panel; old preflight points to prior source audit. No M1 estimator runner executed.',label_only_remediation='Freeze all formation features, donors and cross-sectional transforms. Synchronize only returns/label eligibility/common estimation keys on shared keys; new version candidate only.')
 js(OUT/'phase3_execution_config.json',config)
 un=pd.read_csv(OUT/'remaining13_event_status.csv')
 def table(frame):
  return '| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(str(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None))
 group=pd.read_csv(OUT/'screen_reason_summary.csv')
 cc=audit.economic_class.value_counts().to_dict()
 txt=f'''# Phase2.5 最终持有收益验收（2026-12-04）

Gate D未通过（FAIL，验收阻断）；没有启动Phase3。35条中确认F类计算错误0条，**并非证明35条均正确**。本地证据尚不能提供可认证的替代标签。保留M1和M2–M5，不改变原始经济收益定义。

## 1. 35条逐键结论

经济分类数量：{json.dumps(cc,ensure_ascii=False)}。A正常退市且终止收益纳入；B暂停候选/可能跨缺口覆盖；C形成后资格变化导致上游筛除；D入场不能验证；E源收益缺失且尚无覆盖证据；F已证实计算错误；G证据不足。B不等于确认后续收益已经覆盖；C不等于已确定收益差额。

32缺退出日、1缺入场日、2内部缺口的结构分组保持。原始日频RAR的54个月份在内存解码、仅35窗口证券行另存独立补件缓存，未解压覆盖生产文件。原始归档已按股票池筛选，不能当作未筛选DSF。

12248的2016-07-14、21325的2024-11-19原始价格和收益为NULL；13036的2017-05-01入场日同为NULL。两条内部缺口后虽有有限收益，未获得其覆盖前序缺失时段的证明，不能直接判错或视为零；13036不能用邻日价格替代。35窗口原始/clean重叠收益差异{summary['raw_clean_revisions']}条，有限原始收益却不在clean的记录{summary['finite_raw_omissions']}条。详见holding_return_final_audit.csv与逐日归因。

## 2. 全部M1标签结构筛查

783228条有效标签全部覆盖；按执行年、证券分组，以日历索引比较(entry,exit]。有结构标记{summary['flagged']}条，占{100*summary['flagged']/783228:.4f}%；35条之外新增{summary['beyond35']}条。缺入场记录{summary['missing_entry']}、缺计划退出记录{summary['missing_exit']}、内部缺口{summary['internal_gap']}，这些计数相互重叠，不能相加。带终止收益分量的结构标记{summary['terminal_component_flagged']}条。所有键、可观察日期范围、缺口数量、已知事件、价格可用性均在full_panel_holding_boundary_screen.csv。

{table(group)}

STRUCTURE_COMPLETE_ONLY仅表示clean记录结构连续，不是成交认证或全量原始源认证。A要求入场存在、从入场至原审计已验证终止事件无缺口，且clean已纳入终止分量；仅验证原有终止收益口径，未新增退市后资金再投资规则。A_CANDIDATE尚不能排除其他缺口；B_CANDIDATE仅证券历史H提示；G含场外/非活跃/未知属性，不臆断清算。914个已知事件只覆盖此前定向证券，空事件字段不证明没有退市。入场raw价格缺失另列，adjclose缺失本身不等于不能成交。

**发现更广泛的结构性截断风险**：持有期间继续套用股票池筛选可能遗漏仍属于既有持仓的观察值；不能把全部结构标记称为计算错误。按年分布见screen_year_summary.csv。先保留原35个窗口作为最小定向验证批次，不自动下载全部新增标记。

## 3. 914中其余13个事件

复用既有901事件/997区间/Momentum结果，没有重跑。13个在正式事件前365天无合格clean交易日，其最后合格记录更早；正式事件不在对应此前审计持有窗口。不是13条已确认漏损失，也不是版本修订。逐件状态：

{table(un[['permno','source_event_date','last_eligible_trade_any_prior_date','all_history_days_event_after_last_eligible','comparison_status']])}

## 4. 最小补件和修复边界

remaining_source_data_request.json、holding_return_followup_request_keys.csv和holding_window_followup.sql保留原35精确窗口（34证券）；SQL已核验所有VALUES键/日期，DSF按PERMNO与日期连接，证券历史按有效区间LEFT JOIN，**没有形成后股票池WHERE筛除**。这是准备好的查询，未连接或执行WRDS。用户/组员执行后将CSV、SQL、实际查询时间、源版本与SHA256保存到research_data/ipca_alpha/supplements/20261204_holding_wrds_v1独立目录，不覆盖旧补件。若源NULL仍存在，再对这些准确键核验收益跨期语义/同版本复权证据，不扩成无界下载。

退市后资金、无法建仓、无法退出、内部缺失分别处理；不新增现金再投资、强制清算、延期执行或邻价替代。若确认同一定义下数值错误，另存逐键修复候选；本轮没有可验证正确替代值，因此不制作虚构候选。

## 5. 面板和质量门

M1 SHA256保持bf198bdb246b8a612fb1955889f7f606e6b52f20f64954376ad2926da4c04302，784100特征股票月/783228标签。M0及原IPCA/1000 Bootstrap永久冻结。M2–M5本轮无需同步；后续若仅标签修复，只同步公共键收益、标签资格、共同估计样本和版本清单，**保持全部形成特征、插补donor和横截面变换不变**。这条规则取代旧交接中可能暗示标签变化需重算基本面标准化的表述。

{table(pd.DataFrame(gates)[['gate','status','evidence']])}

Gate D的FAIL来自尚未解决的持仓收益/执行重大不确定性，而非缺失率高或孤立交易日缺失。已有901事件同日附着和终止收益合成正确的结论保留；合法缺失并非自动错误；新标记不能自动当合法终止。正式M1数值是否需要改变尚待补件，本轮正式M1不变。Phase3尚不具备执行条件，execute=false，且仍需用户独立批准。

## 6. 版本和认证限制

RESTATED Compustat不是原生完整历史PIT；本地Link/证券历史/事件补件仅代表其各自下载版本；历史复权可能修订。原始RAR manifest更新时间2026-11-26，事件补件2026-12-04；所选日收益重叠一致不能证明未覆盖字段或日期没有修订。未证明DelistingDt等于实际付款/可投资现金到达日。clean源记录筛查不等同于全部784100股票月原始数据冷启动认证。来源、筛选、脚本、逐年缓存与保存哈希见reproducibility_manifest.json。无生产/原始数据修改，无IPCA、正式Bootstrap、L36或组合优化。
'''
 # Derive member count from actual saved provenance, avoiding a hardcoded inventory claim.
 local_manifest=json.loads((ROOT/'research_data/ipca_alpha/supplements/20261204_holding_local/source_manifest.json').read_text(encoding='utf-8'))
 txt=txt.replace('54个月份',str(len(local_manifest['members']))+'个月份')
 txt=txt.replace('**发现更广泛的结构性截断风险**',f"上述标记中，无终止分量的{summary['nonterminal_flags']}条，较原35条新增{summary['nonterminal_flags_beyond35']}条；有终止分量的3369条中，643条可结合既有事件认证为原口径正常终止，2726条仅为尚未逐事件源认证的终止候选，不自动认定错误。入场raw价格无法验证4条；另有2910条adjclose缺失，单独披露而不据此认定全部无法建仓。\n\n**发现更广泛的结构性截断风险**")
 (OUT/'final_data_acceptance_report_cn.md').write_text(txt,encoding='utf-8')
 handoff=f'''# Phase3交接：Holding-return validation尚未通过

2026-12-04 Asia/Shanghai。当前权威验收：{OUT/'final_quality_gate_summary.json'}。
Gate D=FAIL（验收阻断），phase3_ready=false，execute=false。已完成783228有效标签结构筛查及35窗口本地原始归档检查，不重复901事件、997区间或Momentum审计。完整结论：{OUT/'final_data_acceptance_report_cn.md'}。

M1={PANEL}，SHA256=bf198bdb246b8a612fb1955889f7f606e6b52f20f64954376ad2926da4c04302，784100/783228。所有原面板及M0估计/Bootstrap保持原哈希，详见preservation_verification.json。旧源交接仍作为历史版本保留，不是当前验收指令。

下一步由用户/组员执行remaining_source_data_request.json所列35窗口SQL，按独立版本归档；本任务没有连接WRDS。先解决C类筛除机制与D/E/B/G的执行/跨期收益语义，再决定是否存在可认证的标签修复。新增全样本风险暂不自动扩大下载。

若仅标签变化，冻结全部形成期特征、插补donor与标准化，仅同步各规格公共键的收益、标签资格、共同估计样本及版本清单，另存candidate；原M1不覆盖。只有形成期输入/样本变化才重算受影响横截面。若需经济收益定义变化须独立方法审批。

现有M0参数和p值只能作历史基准，不能作为M1结果；M1拟合与其残差诊断仍未执行。K5主、K6稳健；原M0 null-imposed unrestricted参数去alpha DGP与冻结结果不变，restricted-fit DGP仍未批准。原估计脚本硬编码M0，不能直接运行M1。待数据门通过、runner审查及用户批准后才考虑Phase3，不执行任何估计/正式Bootstrap。
'''
 (OUT/'PHASE3_HANDOFF.md').write_text(handoff,encoding='utf-8')
 cp=ROOT/'research/ipca_alpha/missing_data/PHASE2_5_CHECKPOINT.md'
 context=OUT/'context';context.mkdir(exist_ok=True)
 if not (context/'previous_checkpoint.md').exists():(context/'previous_checkpoint.md').write_bytes(cp.read_bytes())
 checkpoint=f'# Phase2.5 Holding validation checkpoint\n\n2026-12-04 Asia/Shanghai。审计完成；Gate D=FAIL，等待35定向补件及方法核验。\n\n当前结果：{OUT}\n当前M1不变；全部783228标签结构筛查完成；35原始归档窗口检查完成。\n复用既有退市/Momentum结果，不重建任何面板。无WRDS/IPCA/正式Bootstrap。\n后续读取本版本PHASE3_HANDOFF.md和remaining_source_data_request.json；仅标签修复冻结形成特征与donor。\n'
 cp.write_text(checkpoint,encoding='utf-8');(OUT/'PHASE2_5_CHECKPOINT.md').write_text(checkpoint,encoding='utf-8')
 (OUT/'executed_code.py.txt').write_bytes(Path(__file__).read_bytes())
 files=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='reproducibility_manifest.json']
 sources=[dict(path=str(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,sha256=sha(p)) for p in [DATA/'Compustat/raw/crsp_secinfo.parquet',DATA/'CRSP/ff_factors_daily.parquet',ROOT/'research_data/ipca_alpha/supplements/20261204_holding_local/raw_35_windows.parquet',ROOT/'research_data/ipca_alpha/supplements/20261204_holding_local/source_manifest.json']]
 js(OUT/'reproducibility_manifest.json',dict(date='2026-12-04 Asia/Shanghai',files=files,sources=sources,code_sha256=sha(__file__),prior_manifest_sha256=sha(OLD/'reproducibility_manifest.json'),clean_daily_identity='size/mtime/schema and prior provenance; no new full 3.2GB raw certification hash',raw_archive_sha256=local_manifest['source_sha256'],all_panels_preserved=True,source_reads=f"{len(local_manifest['members'])} selected raw archive members in RAM and column-pruned yearly clean daily ranges; no model estimation",full_raw_cold_start_certification=False,no_WRDS_connection=True,no_estimation=True,no_formal_bootstrap=True,phase3_ready=False))
 print('REPORT COMPLETE',OUT,flush=True)
if __name__=='__main__':
 {'archive35':archive35,'screen':screen,'classify':classify,'audit35':lambda:classify(True),'report':report}[sys.argv[1]]()
