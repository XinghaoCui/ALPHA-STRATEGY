"""Phase2.5D: versioned local source reconciliation; no model estimation."""
from pathlib import Path
import sys,json,re,shutil,hashlib,io,argparse
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import pyarrow.dataset as ds

sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parents[4]
DATA=Path(r'E:\Alpha lab data\Data\Data')
BACKUP=ROOT/'research_data/ipca_alpha/supplements/20261204_crsp'
OLD=ROOT/'results/independent_ipca_alpha/phase2_5_missing_data/final_completion_20261204'
OUT=ROOT/'results/independent_ipca_alpha/phase2_5_missing_data/source_reconciliation_20261204'
CRSP=DATA/'CRSP/crsp_clean_daily.parquet'
KEY=['t','permno']
EXPECTED={'audit_intervals.parquet':'f5ca3aeb30078a095f33dcb5303dbdd4d4f3a57330e0845dc4c0653494a42abd',
 'momentum_stock_month_attribution.parquet':'3f9e16468fccf6ecac0e1afa05d206b48a09673850060b377ee37c9d36449163'}

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def save(p,data):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if isinstance(data,str):data=data.encode('utf-8')
 if p.exists():
  if p.read_bytes()!=data:raise RuntimeError('Refuse overwrite '+str(p))
  return
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_bytes(data);tmp.replace(p)
def js(p,x):save(p,json.dumps(x,ensure_ascii=False,indent=2,default=str))
def csv(p,f):save(p,f.to_csv(index=False))
def parq(p,f):
 b=io.BytesIO();f.to_parquet(b,index=False,compression='zstd');save(p,b.getvalue())
def loadcsv(name):
 inventory=OUT/'supplement_inventory.json'
 records=json.loads(inventory.read_text(encoding='utf-8'))['files'] if inventory.exists() else []
 match=next((r for r in records if r['name']==name),None)
 path=Path(match['backup']) if match else BACKUP/'raw'/name
 if match:assert sha(path)==match['sha256']
 table=pacsv.read_csv(path)
 frame=table.to_pandas(date_as_object=False)
 for c in frame.select_dtypes(include=['datetime']).columns:frame[c]=frame[c].dt.as_unit('ns')
 return frame
def checkpoint(stage,next_action):
 current=ROOT/'research/ipca_alpha/missing_data/PHASE2_5_CHECKPOINT.md'
 backup=OUT/'context/previous_checkpoint.md'
 if not backup.exists():save(backup,current.read_bytes())
 text=f'# Phase2.5D Source Reconciliation checkpoint\n\n2026-12-04 Asia/Shanghai；阶段：{stage}。\n\n结果：{OUT}\n备份：{BACKUP}\n\n下一动作：{next_action}\n\n不修改E盘/生产，不连接WRDS，不新增IPCA估计或正式Bootstrap，不以缺失恢复率/显著性选方法。重大版本/经济收益定义问题只阻断相关分支，继续独立核验。M0冻结，当前M1不回退。\n'
 current.write_text(text,encoding='utf-8');OUT.mkdir(parents=True,exist_ok=True);(OUT/'PHASE2_5_CHECKPOINT.md').write_text(text,encoding='utf-8')
def done(stage,info):
 folder=OUT/stage;save(folder/'executed_code.py.txt',Path(__file__).read_bytes())
 js(folder/'stage_manifest.json',dict(stage=stage,code_sha256=sha(__file__),details=info,files=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(folder.glob('*')) if p.is_file() and p.name!='stage_manifest.json']))

def archive():
 assert BACKUP.resolve().is_relative_to(ROOT.resolve()) and BACKUP.resolve().drive.lower()=='c:'
 names=['crsp_stkdelists.csv','crsp_stkdelists.sql','crsp_endpoint_daily_with_status.csv','crsp_endpoint_daily_with_status.sql','crsp_endpoint_security_history.csv','crsp_endpoint_security_history.sql','query_manifest.json','交付说明.txt']
 selected={};inventory=[]
 for name in names:
  candidates=[p for p in DATA.rglob(name) if p.is_file() and not any('legacy' in s.lower() for s in p.parts)]
  hashes={sha(p) for p in candidates}
  if len(hashes)!=1:raise RuntimeError('Ambiguous or missing supplement '+name+': '+str(candidates))
  chosen=sorted(candidates,key=lambda p:str(p))[0] # only byte-identical duplicates may share identity
  selected[name]=chosen
 for name,path in [('audit_intervals.parquet',OLD/'03_return_audit/audit_intervals.parquet'),('momentum_stock_month_attribution.parquet',OLD/'02_price_audit/momentum_stock_month_attribution.parquet'),('remaining_source_data_request.json',OLD/'09_final_report/remaining_source_data_request.json')]:selected[name]=path
 for name,source in selected.items():
  digest=sha(source)
  if name in EXPECTED:assert digest==EXPECTED[name],name
  group='raw' if name.endswith('.csv') else 'sql' if name.endswith('.sql') else 'audit_inputs' if name in EXPECTED or name=='remaining_source_data_request.json' else 'manifest'
  dest=BACKUP/group/name;dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.exists() and sha(dest)!=digest:dest=dest.with_name(dest.stem+'__'+digest[:12]+dest.suffix)
  if not dest.exists():shutil.copy2(source,dest)
  assert sha(dest)==digest and sha(source)==digest
  record=dict(name=name,source=str(source),backup=str(dest),sha256=digest,bytes=source.stat().st_size,source_mtime_ns=source.stat().st_mtime_ns)
  if name.endswith('.parquet'):
   table=pq.read_table(dest) # Full content decoding, not metadata only.
  elif name.endswith('.csv'):table=pacsv.read_csv(dest)
  else:table=None
  if table is not None:
   record.update(rows=table.num_rows,columns=table.num_columns,schema=str(table.schema),null_counts={n:table.column(n).null_count for n in table.column_names})
   dates={}
   for field in table.schema:
    if pa.types.is_date(field.type) or pa.types.is_timestamp(field.type):
     vals=table[field.name].to_pandas();dates[field.name]=dict(min=str(vals.min()),max=str(vals.max()))
   record['date_coverage']=dates
  inventory.append(record)
 query=json.loads((BACKUP/'manifest/query_manifest.json').read_text(encoding='utf-8-sig'))
 js(BACKUP/'manifest/source_inventory.json',dict(files=inventory,query_manifest=query,copy_policy='byte-identical copy/reuse; differing hashes preserved independently; no source moves/writes'))
 js(OUT/'supplement_inventory.json',dict(data_junction=dict(path=str(ROOT/'Data'),resolved_target=str((ROOT/'Data').resolve())),backup_independent_of_junction=True,
  authoritative_source_root=str(DATA),files=inventory,query_manifest=query,gitignore_rule='/research_data/ipca_alpha/supplements/'))
 # Parse the actual submitted SQL arrays and verify request identity/window union.
 intervals=pq.read_table(BACKUP/'audit_inputs/audit_intervals.parquet').to_pandas();mom=pq.read_table(BACKUP/'audit_inputs/momentum_stock_month_attribution.parquet').to_pandas()
 checks=[]
 def check(name,ok,detail=''):checks.append(dict(check=name,status='PASS' if ok else 'BLOCKED',detail=detail))
 check('audit input shape',intervals.shape==(997,55));check('momentum input shape',mom.shape==(61591,30))
 check('audit event_id unique',not intervals.event_id.duplicated().any());check('audit stock-month key unique',not intervals.duplicated(KEY).any())
 check('requested audit PERMNOs',intervals.permno.nunique()==935)
 ids=sorted(intervals.permno.unique().tolist());sql=(BACKUP/'sql/crsp_stkdelists.sql').read_text()
 literal=re.search(r'ARRAY\[(.*?)\]::int\[\]',sql,re.S).group(1);sqlids=[int(x) for x in literal.split(',')]
 check('delisting SQL exact identifiers',sorted(set(sqlids))==ids)
 check('delisting SQL inclusive range',"BETWEEN '2001-07-31'::date AND '2025-12-31'::date" in sql)
 e=loadcsv('crsp_stkdelists.csv');daily=loadcsv('crsp_endpoint_daily_with_status.csv');hist=loadcsv('crsp_endpoint_security_history.csv')
 for name,df,shape,key in [('events',e,(914,7),['permno','delistingdt']),('endpoint_daily',daily,(27260,10),['permno','dlycaldt']),('endpoint_history',hist,(826,5),['permno','secinfostartdt','secinfoenddt'])]:
  check(name+' shape',df.shape==shape);check(name+' exact-row duplicates',not df.duplicated().any());check(name+' key uniqueness',not df.duplicated(key).any())
 check('event PERMNO subset',e.permno.isin(ids).all());check('event lower return bound',not e.delret.lt(-1).any());check('source DelRet missing',int(e.delret.isna().sum())==2)
 check('daily return NULL benchmark',int(daily.dlyret.isna().sum())==406)
 check('daily return lower bound',not daily.dlyret.lt(-1).any())
 unresolved=mom[mom.primary_reason.eq('UNRESOLVED_ENDPOINT_ABSENCE')]
 endpoints=pd.concat([unresolved[['permno',c]].rename(columns={c:'date'}) for c in ['lag21_date','lag252_date']],ignore_index=True).drop_duplicates().sort_values(['permno','date']).reset_index(drop=True)
 check('unresolved stock-month/endpoint benchmark',len(unresolved)==1379 and len(endpoints)==2739 and endpoints.permno.nunique()==377)
 windows=[]
 for perm,g in endpoints.groupby('permno'):
  lo=hi=None
  for t in g.date.sort_values():
   start=t-pd.Timedelta(days=7);end=t+pd.Timedelta(days=7)
   if lo is None:lo,hi=start,end
   elif start<=hi:hi=max(hi,end)
   else:windows.append((perm,lo,hi));lo,hi=start,end
  windows.append((perm,lo,hi))
 expectedwindows=set(windows)
 for name in ['crsp_endpoint_daily_with_status.sql','crsp_endpoint_security_history.sql']:
  text=(BACKUP/'sql'/name).read_text();arr=re.findall(r'ARRAY\[(.*?)\]::(int|date)\[\]',text,re.S)
  assert len(arr)>=3
  pids=[int(x) for x in arr[0][0].split(',')];starts=pd.to_datetime(re.findall(r"'(\d{4}-\d{2}-\d{2})'",arr[1][0]));ends=pd.to_datetime(re.findall(r"'(\d{4}-\d{2}-\d{2})'",arr[2][0]))
  got=set(zip(pids,starts,ends));check(name+' exact merged windows',got==expectedwindows,'actual windows='+str(len(got)))
 # Validate all returned daily rows and history intervals against actual requested windows.
 win=pd.DataFrame(windows,columns=['permno','start','end']);parq(OUT/'validation/requested_endpoint_keys.parquet',endpoints);parq(OUT/'validation/requested_windows.parquet',win)
 for label,df,startcol,endcol in [('daily',daily,'dlycaldt','dlycaldt'),('history',hist,'secinfostartdt','secinfoenddt')]:
  match=df.reset_index(names='_row').merge(win,on='permno')
  good=match[startcol].le(match.end)&(match[endcol].isna()|match[endcol].ge(match.start))
  check(label+' rows within requested windows',match.loc[good,'_row'].nunique()==len(df))
 csv(OUT/'validation/supplement_content_checks.csv',pd.DataFrame(checks));csv(OUT/'validation/audit_kind_counts.csv',intervals.groupby('audit_kind').size().reset_index(name='rows'))
 done('validation',dict(checks=checks,query_times=query['files']))
 checkpoint('Supplements copied and content decoded','执行local_reads，目标读取914退市事件前365日、997持有区间、27260重叠键及21无事件证券的全部本地历史；随后做版本和经济时点核验。')
 print('Supplement checks:',pd.Series([x['status'] for x in checks]).value_counts().to_dict(),flush=True)
 if any(x['status']=='BLOCKED' for x in checks):print('Affected source branch blocked; inspect checks before joining.',flush=True)

def read_local():
 intervals=pd.read_parquet(BACKUP/'audit_inputs/audit_intervals.parquet');events=loadcsv('crsp_stkdelists.csv')
 assert sha(BACKUP/'audit_inputs/audit_intervals.parquet')==EXPECTED['audit_intervals.parquet']
 required=['permno','t','execution_date','realization_date','audit_kind','event_id','security_end','raw_stock_return','matched_rf_return','excess_return','label_available']
 assert set(required)<=set(intervals.columns) and len(intervals)==997
 js(OUT/'validation/benchmark_review.json',dict(status='PASS WITH LIMITATIONS',nonmaterial_difference='audit input has57 columns, not55; expected full-file SHA256 matches exactly; do not drop columns to force benchmark',
  actual_shape=list(intervals.shape),all_required_fields_present=True,other_content_checks_pass=True))
 noevent=sorted(set(intervals.permno)-set(events.permno));assert len(noevent)==21
 ranges=[]
 for e in events.itertuples():ranges.append((e.permno,e.delistingdt-pd.Timedelta(days=365),e.delistingdt,'event_365_day_backmatch'))
 for e in intervals.itertuples():ranges.append((e.permno,e.execution_date-pd.Timedelta(days=14),e.realization_date+pd.Timedelta(days=2),'holding_interval'))
 windows=pd.read_parquet(OUT/'validation/requested_windows.parquet')
 for w in windows.itertuples():ranges.append((w.permno,w.start,w.end,'endpoint_overlap'))
 ranges=pd.DataFrame(ranges,columns=['permno','start','end','purpose']);parq(OUT/'local_cache/requested_ranges.parquet',ranges)
 columns=['permno','date','ret','delret','delret_imputed','tot_ret','prc','close','cfacpr','adjclose','exchcd','securitybegdt']
 dataset=ds.dataset(CRSP,format='parquet')
 for year in range(int(ranges.start.dt.year.min()),int(ranges.end.dt.year.max())+1):
  lo,hi=pd.Timestamp(year,1,1),pd.Timestamp(year,12,31);rr=ranges[ranges.start.le(hi)&ranges.end.ge(lo)]
  if rr.empty:continue
  dest=OUT/f'local_cache/targeted_{year}.parquet';mp=dest.with_suffix('.json')
  if mp.exists():assert sha(dest)==json.loads(mp.read_text())['sha256'];continue
  assert not dest.exists(),'Uncommitted cache'
  f=dataset.to_table(columns=columns,filter=(ds.field('permno').isin(rr.permno.unique().tolist())&(ds.field('date')>=lo.to_pydatetime())&(ds.field('date')<=hi.to_pydatetime()))).to_pandas()
  keep=np.zeros(len(f),bool)
  for perm,g in rr.groupby('permno'):
   pos=np.flatnonzero(f.permno.eq(perm).to_numpy());dates=f.date.iloc[pos]
   flag=np.zeros(len(pos),bool)
   for row in g.itertuples():flag|=(dates.ge(row.start)&dates.le(row.end)).to_numpy()
   keep[pos]=flag
  f=f.loc[keep].reset_index(drop=True);parq(dest,f)
  js(mp,dict(sha256=sha(dest),rows=len(f),range_records=len(rr),year=year,columns=columns,source_bytes=CRSP.stat().st_size,source_mtime_ns=CRSP.stat().st_mtime_ns))
  checkpoint('targeted local read '+str(year),'继续read_local复用已hash缓存，然后version和events/endpoint核验。')
  print('local source',year,len(f),flush=True)
 dest=OUT/'local_cache/no_event_full_history.parquet'
 if not dest.exists():
  frame=dataset.to_table(columns=columns,filter=ds.field('permno').isin(noevent)).to_pandas()
  parq(dest,frame);js(dest.with_suffix('.json'),dict(sha256=sha(dest),rows=len(frame),permnos=noevent,
   scope='ALL available local dates for21 requested securities only; not a full-universe profile'))
 done('local_cache',dict(full_history_no_event_securities=21,targeted_source_read_complete=True))
 checkpoint('Targeted local source caches complete','执行versions_endpoints和events，按版本差异阻断相应数据修复分支，不拼接不确定的新价格/因子。')

def local_data():
 f=pd.concat([pd.read_parquet(p) for p in sorted((OUT/'local_cache').glob('targeted_*.parquet'))],ignore_index=True)
 assert not f.duplicated(['permno','date']).any()
 return f

def versions_endpoints():
 clean=local_data();daily=loadcsv('crsp_endpoint_daily_with_status.csv');hist=loadcsv('crsp_endpoint_security_history.csv')
 original=pd.read_parquet(BACKUP/'audit_inputs/momentum_stock_month_attribution.parquet')
 unresolved=original[original.primary_reason.eq('UNRESOLVED_ENDPOINT_ABSENCE')].copy()
 targets=pd.read_parquet(OUT/'validation/requested_endpoint_keys.parquet')
 clean=clean.rename(columns={'date':'dlycaldt'})
 merged=daily.merge(clean,on=['permno','dlycaldt'],how='inner',suffixes=('_new','_clean'),validate='one_to_one')
 version=[]
 # Replicate known cleaning transformations before declaring source revision.
 for a,b,transform in [('dlyprc','prc','nonpositive_price_to_NaN'),('dlyclose','close','nonpositive_price_to_NaN'),('dlyret','ret','none')]:
  x=merged[a].where(merged[a]>0) if transform!='none' else merged[a];y=merged[b]
  nullchange=x.isna()!=y.isna();delta=(x-y).abs();mismatch=nullchange|delta.gt(1e-12)
  version.append(dict(comparison=a+' vs clean '+b,overlap_rows=len(merged),mismatch_rows=int(mismatch.sum()),max_abs_delta=float(delta.max()),adjustment=transform))
  merged[a+'_version_mismatch']=mismatch
 oldhist=pd.read_parquet(DATA/'Compustat/raw/crsp_secinfo.parquet',columns=['permno','secinfostartdt','secinfoenddt','tradingstatusflg','primaryexch'])
 dates=daily[['permno','dlycaldt']].sort_values(['dlycaldt','permno'])
 oldmatch=pd.merge_asof(dates,oldhist.sort_values(['secinfostartdt','permno']),left_on='dlycaldt',right_on='secinfostartdt',by='permno',direction='backward')
 valid=oldmatch.secinfostartdt.notna()&(oldmatch.secinfoenddt.isna()|oldmatch.dlycaldt.le(oldmatch.secinfoenddt))
 oldmatch.loc[~valid,['tradingstatusflg','primaryexch']]=None
 st=daily.merge(oldmatch,on=['permno','dlycaldt'],suffixes=('_new','_old'),validate='one_to_one')
 for col in ['tradingstatusflg','primaryexch','secinfostartdt','secinfoenddt']:
  eq=st[col+'_new'].eq(st[col+'_old'])|(st[col+'_new'].isna()&st[col+'_old'].isna())
  version.append(dict(comparison=col+' vs local security history',overlap_rows=len(st),mismatch_rows=int((~eq).sum()),max_abs_delta=None,adjustment='exact dates/status; no inferred current status'))
 csv(OUT/'source_version_reconciliation.csv',pd.DataFrame(version))
 parq(OUT/'version_review/daily_overlap_comparison.parquet',merged)
 # Exact target date, never nearest price inside +/-7-day query windows.
 exact=targets.rename(columns={'date':'target_date'}).merge(daily.rename(columns={'dlycaldt':'target_date'}),on=['permno','target_date'],how='left',validate='one_to_one',indicator=True)
 exact['raw_target_present']=exact.pop('_merge').eq('both')
 hm=targets.rename(columns={'date':'target_date'}).merge(hist,on='permno',how='left')
 within=hm.secinfostartdt.le(hm.target_date)&(hm.secinfoenddt.isna()|hm.secinfoenddt.ge(hm.target_date))
 hs=hm[within].copy();hc=hs.groupby(['permno','target_date']).size().rename('history_match_count')
 exact=exact.merge(hc,on=['permno','target_date'],how='left');exact.history_match_count=exact.history_match_count.fillna(0).astype(int)
 unique=hs[~hs.duplicated(['permno','target_date'],keep=False)]
 exact=exact.merge(unique[['permno','target_date','tradingstatusflg','primaryexch']].rename(columns={'tradingstatusflg':'history_status','primaryexch':'history_exchange'}),on=['permno','target_date'],how='left',validate='one_to_one')
 cleanidx=clean.rename(columns={'dlycaldt':'target_date'})
 exact=exact.merge(cleanidx[['permno','target_date','adjclose','cfacpr','ret','tot_ret','prc','close','exchcd']],on=['permno','target_date'],how='left',validate='one_to_one',indicator=True)
 exact['clean_target_present']=exact.pop('_merge').eq('both')
 mismatch_cols=['dlyprc_version_mismatch','dlyclose_version_mismatch','dlyret_version_mismatch']
 vm=merged[['permno','dlycaldt']+mismatch_cols].rename(columns={'dlycaldt':'target_date'})
 exact=exact.merge(vm,on=['permno','target_date'],how='left',validate='one_to_one');exact['overlap_revision']=exact[mismatch_cols].fillna(False).any(axis=1)
 exact['reason']='UNRESOLVED_INSUFFICIENT_FULL_ATTRIBUTES_OR_FACTOR'
 absent=~exact.raw_target_present
 exact.loc[absent,'reason']='RAW_EXACT_DATE_OBSERVATION_ABSENT'
 nonactive=exact.history_status.notna()&exact.history_status.ne('A')
 exact.loc[nonactive,'reason']='NONACTIVE_STATUS_EXCLUDED'
 badexchange=exact.history_exchange.notna()&~exact.history_exchange.isin(['N','A','Q'])
 exact.loc[badexchange,'reason']='HISTORICAL_EXCHANGE_INELIGIBLE'
 invalidclose=exact.raw_target_present&(exact.dlyclose.isna()|exact.dlyclose.le(0))
 exact.loc[invalidclose,'reason']='RAW_CLOSE_INVALID_OR_MISSING'
 nullret=exact.raw_target_present&exact.dlyret.isna()&~nonactive&~badexchange
 exact.loc[nullret,'reason']='RAW_RETURN_MISSING_CLEAN_DROP_COMPATIBLE'
 exact.loc[exact.clean_target_present&exact.adjclose.notna(),'reason']='EXACT_ENDPOINT_ALREADY_PRESENT_VALID'
 exact.loc[exact.overlap_revision,'reason']='OVERLAPPING_SOURCE_VERSION_DIFFERENCE'
 exact.loc[exact.history_match_count.gt(1),'reason']='AMBIGUOUS_HISTORY_INTERVAL'
 exact['repair_authorized_by_available_evidence']=False
 exact['remaining_evidence_gap']=np.where(exact.reason.eq('UNRESOLVED_INSUFFICIENT_FULL_ATTRIBUTES_OR_FACTOR'),'Missing sharetype/securitytype/securitysubtype/usincflg/issuertype/conditionaltype and dlycumfacpr; A status alone insufficient',np.where(exact.reason.eq('RAW_RETURN_MISSING_CLEAN_DROP_COMPATIBLE'),'Missing raw delisting components/full pool attributes prevent proving sole cleaning-drop cause',''))
 parq(OUT/'momentum_endpoint_reconciliation.parquet',exact)
 stock=unresolved.copy()
 lookup=exact.set_index(['permno','target_date'])
 for kind in ['lag21','lag252']:
  ix=pd.MultiIndex.from_arrays([stock.permno,stock[kind+'_date']])
  row=lookup.reindex(ix)
  for field in ['reason','raw_target_present','clean_target_present','history_status','history_exchange','overlap_revision']:
   stock[kind+'_source_'+field]=row[field].to_numpy()
 # Only absent/invalid original endpoints drive improved stock-month attribution.
 new_reason=[]
 priority=['OVERLAPPING_SOURCE_VERSION_DIFFERENCE','AMBIGUOUS_HISTORY_INTERVAL','NONACTIVE_STATUS_EXCLUDED','HISTORICAL_EXCHANGE_INELIGIBLE','RAW_CLOSE_INVALID_OR_MISSING','RAW_RETURN_MISSING_CLEAN_DROP_COMPATIBLE','RAW_EXACT_DATE_OBSERVATION_ABSENT','UNRESOLVED_INSUFFICIENT_FULL_ATTRIBUTES_OR_FACTOR']
 for row in stock.itertuples():
  reasons=[]
  for kind in ['lag21','lag252']:
   if not getattr(row,kind+'_row_present') or pd.isna(getattr(row,kind+'_adjclose')):reasons.append(getattr(row,kind+'_source_reason'))
  new_reason.append(next((r for r in priority if r in reasons),'UNRESOLVED_INSUFFICIENT_FULL_ATTRIBUTES_OR_FACTOR'))
 stock['reconciled_primary_reason']=new_reason;stock['price_signal_repaired']=False
 full=original.copy();mapping=stock.set_index(KEY).reconciled_primary_reason
 idx=pd.MultiIndex.from_frame(full[KEY]);updated=pd.Series(idx.map(mapping),index=full.index)
 full['reconciled_primary_reason']=updated.fillna(full.primary_reason)
 parq(OUT/'momentum_stock_month_reconciliation.parquet',full.merge(stock[KEY+[c for c in stock if '_source_' in c]],on=KEY,how='left',validate='one_to_one'))
 counts=pd.concat([original.groupby('primary_reason').size().rename('before'),full.groupby('reconciled_primary_reason').size().rename('after')],axis=1).fillna(0).astype(int).rename_axis('reason').reset_index()
 csv(OUT/'momentum_attribution_before_after.csv',counts)
 done('version_review',dict(version_comparisons=version,exact_target_keys=len(exact),unresolved_stock_months=len(stock),no_price_repairs=True))
 checkpoint('Source version and exact-date endpoints reconciled','执行events；不根据有限属性或缺失复权因子修复价格，不将新查询与旧因子直接拼接。')
 print('Endpoint reasons:',exact.reason.value_counts().to_dict(),flush=True)

def events():
 clean=local_data().sort_values(['permno','date']);source=loadcsv('crsp_stkdelists.csv')
 intervals=pd.read_parquet(BACKUP/'audit_inputs/audit_intervals.parquet')
 rawdaily=loadcsv('crsp_endpoint_daily_with_status.csv');windows=pd.read_parquet(OUT/'validation/requested_windows.parquet')
 groups={p:g for p,g in clean.groupby('permno')};rows=[]
 script=DATA/'Code/_crsp/DataExtraction.py';manual=DATA/'CRSP_Daily_Manual.tex'
 code=script.read_text(encoding='utf-8-sig');doc=manual.read_text(encoding='utf-8-sig')
 assert 'DELIST_MATCH_DAYS = 365' in code and 'df = df[~df["delflg"].eq("Y")' in code
 assert '365' in doc and 'CORQ' in code and 'FING' in code
 save(OUT/'methodology/delisting_implementation_source.txt',code)
 start=doc.index('\\subsection{退市收益}');stop=doc.find('\\subsection',start+20)
 save(OUT/'methodology/manual_delisting_section.tex',doc[start:stop if stop>0 else None])
 for s in source.itertuples():
  g=groups.get(s.permno,clean.iloc[:0]);eligible=g[g.date.le(s.delistingdt)&g.date.ge(s.delistingdt-pd.Timedelta(days=365))&g.exchcd.isin([1,2,3])]
  last=eligible.iloc[-1] if len(eligible) else None
  bad=(s.delactiontype=='GDR' and s.delstatustype=='VCL' and s.delpaymenttype=='PRCF' and s.delreasontype in ['CORQ','CAPQ','NEXQ','INSF','LIQU','SUSP','DERE','BKPY','OFFRE','DELQ','FARG','EQRQ','DEEX','FING'])
  used=-.30 if pd.isna(s.delret) and bad else s.delret
  embedded=eligible[eligible.delret.notna()]
  attached=embedded.iloc[-1] if len(embedded) else None
  attachment=pd.NaT if attached is None else attached.date
  component_ok=attached is not None and pd.notna(used) and abs(attached.delret-used)<1e-10
  formula_error=np.nan
  if attached is not None:formula_error=abs((1+(attached.ret if pd.notna(attached.ret) else 0))*(1+attached.delret)-1-attached.tot_ret)
  wr=windows[windows.permno.eq(s.permno)]
  covered=bool((wr.start.le(s.delistingdt)&wr.end.ge(s.delistingdt+pd.Timedelta(days=7))).any())
  supplied=rawdaily[rawdaily.permno.eq(s.permno)&rawdaily.dlycaldt.ge(s.delistingdt)&rawdaily.dlycaldt.le(s.delistingdt+pd.Timedelta(days=7))]
  rows.append(dict(permno=s.permno,source_event_date=s.delistingdt,source_delret=s.delret,delactiontype=s.delactiontype,delstatustype=s.delstatustype,delreasontype=s.delreasontype,delpaymenttype=s.delpaymenttype,
    assumption_based_imputation=pd.isna(s.delret) and bad,expected_delret_under_existing_policy=used,
    last_eligible_local_clean_trading_date=pd.NaT if last is None else last.date,
    clean_attachment_date=attachment,clean_market_ret=np.nan if attached is None else attached.ret,
    clean_delret=np.nan if attached is None else attached.delret,clean_tot_ret=np.nan if attached is None else attached.tot_ret,
    clean_delret_imputed=False if attached is None else bool(attached.delret_imputed),
    days_source_event_after_attachment=np.nan if pd.isna(attachment) else (s.delistingdt-attachment).days,
    source_component_matches_clean=component_ok,clean_composition_error=formula_error,
    existing_policy_last_trade_match_reproduced=last is not None and attachment==last.date,
    raw_Y_rows_in_available_event_window=int(supplied.dlydelflg.eq('Y').sum()),raw_event_plus7_window_fully_queried=covered,
    raw_Y_coverage_note='Only supplied endpoint windows; lack of Y rows is not proof none exist for this event',
    economic_attribution_date_existing_convention=attachment,actual_payment_or_availability_date=pd.NaT,
    event_vs_payment_date_note='delistingdt is observed; actual payment/availability not supplied. Do not equate these dates.'))
 event=pd.DataFrame(rows);assert len(event)==914
 parq(OUT/'delisting_event_reconciliation.parquet',event)
 missing=event[event.source_delret.isna()].copy()
 missing['diagnostic']=np.where(missing.source_component_matches_clean&missing.clean_delret_imputed,'ALREADY_IMPUTED_MINUS30_CORRECTLY_NO_CHANGE','REVIEW_SOURCE_VERSION_OR_MISSING_POLICY')
 csv(OUT/'missing_delret_diagnostics.csv',missing)
 assert set(missing.permno)=={79309,87102}
 # This file is a version check, not permission to recompose a label.
 ver=pd.DataFrame([dict(comparison='source event DelRet / existing-policy imputation vs clean attachment',overlap_rows=len(event),mismatch_rows=int((~event.source_component_matches_clean).sum()),
   attachment_not_last_eligible_rows=int((~event.existing_policy_last_trade_match_reproduced).sum()),max_composition_error=float(event.clean_composition_error.max()))])
 csv(OUT/'version_review/event_version_comparison.csv',ver)
 ff=pd.read_parquet(DATA/'CRSP/ff_factors_daily.parquet').set_index('date');out=[]
 em=event.set_index('permno')
 for a in intervals.itertuples():
  g=groups.get(a.permno,clean.iloc[:0]);holding=g[g.date.gt(a.execution_date)&g.date.le(a.realization_date)&g.exchcd.isin([1,2,3])]
  entry=g[g.date.eq(a.execution_date)&g.exchcd.isin([1,2,3])]
  entryvalid=len(entry)==1 and pd.notna(entry.iloc[0].adjclose) and entry.iloc[0].adjclose>0
  e=em.loc[a.permno] if a.permno in em.index else None
  eventdate=pd.NaT if e is None else e.source_event_date;attach=pd.NaT if e is None else e.clean_attachment_date
  ei=pd.notna(eventdate) and a.execution_date<eventdate<=a.realization_date
  ai=pd.notna(attach) and a.execution_date<attach<=a.realization_date
  nonzero=e is not None and pd.notna(e.expected_delret_under_existing_policy) and abs(e.expected_delret_under_existing_policy)>1e-12
  crossing=ei!=ai;count=int(holding.tot_ret.notna().sum())
  # Reproduce original arithmetic without calling an incomplete product a fully validated economic label.
  rv=holding.tot_ret.to_numpy(dtype='float32');reproduction=float(np.nanprod(1+rv)-1) if count else np.nan
  same=(pd.isna(reproduction) and pd.isna(a.raw_stock_return)) or (pd.notna(reproduction) and pd.notna(a.raw_stock_return) and abs(reproduction-a.raw_stock_return)<2e-5)
  rfrows=ff[(ff.index>a.execution_date)&(ff.index<=a.realization_date)].rf
  rf=float(np.prod(1+rfrows.to_numpy())-1)
  terminal=bool(ei and pd.notna(attach))
  unexplained_before_last=0
  if count:
   through=min(a.realization_date,attach) if terminal else a.realization_date
   expected_dates=ff.index[(ff.index>a.execution_date)&(ff.index<=through)]
   unexplained_before_last=len(expected_dates.difference(pd.DatetimeIndex(holding.loc[holding.tot_ret.notna(),'date'])))
  if not entryvalid:
   meaning='NO_CONFIRMED_ENTRY_KEEP_MISSING_OR_REVIEW_EXISTING_LABEL'
  elif crossing and nonzero:
   meaning='METHODOLOGY_EVENT_ATTACHMENT_CROSSES_HOLDING_BOUNDARY'
  elif count==0 and ei:
   meaning='VALID_ENTRY_EVENT_INSIDE_BUT_LABEL_MISSING_METHOD_REVIEW'
  elif unexplained_before_last:
   meaning='INCOMPLETE_OBSERVED_HISTORY_NOT_CERTIFIED_COMPLETE'
  else:meaning='EXISTING_RETURN_ARITHMETIC_RECONCILED'
  out.append(dict(event_id=a.event_id,permno=a.permno,t=a.t,audit_kind=a.audit_kind,execution_date=a.execution_date,realization_date=a.realization_date,
    source_event_date=eventdate,last_eligible_trading_date=pd.NaT if e is None else e.last_eligible_local_clean_trading_date,
    clean_attachment_date=attach,economic_attribution_date_existing_convention=attach,actual_payment_or_availability_date=pd.NaT,
    source_event_inside_holding=ei,clean_attachment_inside_holding=ai,boundary_crossing=crossing,nonzero_boundary_crossing=crossing and nonzero,
    entry_row_present=len(entry)>0,entry_adjusted_close_valid=entryvalid,holding_valid_return_observations=count,
    expected_trading_sessions=len(rfrows),missing_observations_before_terminal=unexplained_before_last,
    existing_stock_return=a.raw_stock_return,existing_excess_return=a.excess_return,label_available=a.label_available,
    original_return_arithmetic_reproduced=same,stock_return_reproduction=reproduction,rf_error=abs(rf-a.matched_rf_return),
    interval_assessment=meaning,source_event_available=e is not None,
    source_component_matches_clean=False if e is None else e.source_component_matches_clean,
    proposed_label_repair_implemented=False))
 result=pd.DataFrame(out);assert len(result)==997
 assert result.original_return_arithmetic_reproduced.all() and result.rf_error.lt(1e-13).all()
 parq(OUT/'delisting_interval_reconciliation.parquet',result)
 csv(OUT/'delisting_interval_summary.csv',result.groupby(['audit_kind','interval_assessment']).size().reset_index(name='audit_rows'))
 # All locally available dates for each of21 no-event securities, not just the small query windows.
 full=pd.read_parquet(OUT/'local_cache/no_event_full_history.parquet')
 history=pd.read_parquet(DATA/'Compustat/raw/crsp_secinfo.parquet',columns=['permno','secinfostartdt','secinfoenddt','securityenddt','tradingstatusflg','primaryexch'])
 noevent=sorted(set(intervals.permno)-set(source.permno));none=[]
 for perm in noevent:
  g=full[full.permno.eq(perm)];ai=result[result.permno.eq(perm)];h=history[history.permno.eq(perm)]
  last=g.date.max();end=ai.realization_date.max()
  if pd.notna(last) and last>end:reason='LOCAL_TRADING_CONTINUES_AFTER_AUDIT_NO_EVENT_IN_REQUEST_RANGE'
  elif g.delret.notna().any():reason='LOCAL_EMBEDDED_COMPONENT_WITHOUT_RETURNED_EVENT_REQUIRES_DATE_RANGE_VERSION_REVIEW'
  elif len(g)==0:reason='NO_LOCAL_HISTORY_UNRESOLVED'
  else:reason='NO_RETURNED_EVENT_AND_HISTORY_ENDS_BEFORE_OR_AT_AUDIT_UNRESOLVED'
  none.append(dict(permno=perm,returned_events=0,all_local_rows=len(g),first_local_date=g.date.min(),last_local_date=last,
    embedded_delret_rows=int(g.delret.notna().sum()),audit_rows=len(ai),audit_kinds=','.join(sorted(ai.audit_kind.unique())),
    missing_label_audit_rows=int((~ai.label_available).sum()),latest_audit_realization=end,
    security_history_intervals=len(h),security_history_last_end=h.secinfoenddt.max(),classification=reason,
    no_event_does_not_imply_zero_return=True))
 csv(OUT/'no_event_permno_diagnostics.csv',pd.DataFrame(none))
 save(OUT/'methodology/RETURN_TIMING_ISSUES.md','# 收益经济时点：不自动修复\n\n原手册明确把事件收益附着最后合格交易日，等价于假设在该日收盘收到退市收益；365日回配只用于复现这一约定。source delistingdt、最后交易日、clean附着日、经济归属日、实际付款/可得日不是同一概念。\n\n本轮只对997个审计区间标注跨边界、是否有有效建仓行、原有标签是否完整。不能以原nanprod数值复现替代完整经济收益认证。非零事件组件跨越(entry,exit]的建仓有效案例属于重要方法问题；没有付款/可得日期或未授权的终止后现金规则时，不把事件组件移日后直接写入M1。\n\n候选方案：A明确接受既有last-trade归属作为主定义并单独报告敏感性；B另建event-date组件账本，先去掉旧附着日已计入的组件再在选定经济日期计入一次，逐项处理持有期后现金/未知日收益，并记录日期可得性。两者都需要明确方法批准，不能按Alpha显著性选择。M1、既有有效收益和872条未知标签本轮均不改。\n')
 done('event_review',dict(events=len(event),audit_intervals=len(result),no_event_securities=len(noevent),
  component_mismatches=int((~event.source_component_matches_clean).sum()),gap_days_positive=int(event.days_source_event_after_attachment.gt(0).sum()),
  nonzero_crossing_valid_entry=int((result.nonzero_boundary_crossing&result.entry_adjusted_close_valid).sum())))
 checkpoint('Delisting source/event/interval reconciliation complete','继续Bootstrap候选设计模拟独立任务，然后finalize。经济时点/版本重大分支保留BLOCKED，不未经批准重建M1。')
 print('Event components',event.source_component_matches_clean.value_counts().to_dict(),'positive gaps',int(event.days_source_event_after_attachment.gt(0).sum()),flush=True)
 print(result.groupby(['audit_kind','interval_assessment']).size().to_dict(),flush=True)

def review_events():
 event=pd.read_parquet(OUT/'delisting_event_reconciliation.parquet');interval=pd.read_parquet(OUT/'delisting_interval_reconciliation.parquet')
 source=loadcsv('crsp_stkdelists.csv');clean=local_data();history=pd.read_parquet(DATA/'Compustat/raw/crsp_secinfo.parquet')
 unmatched=event[event.last_eligible_local_clean_trading_date.isna()].permno.to_list()
 cache=OUT/'local_cache/unmatched_event_full_history.parquet'
 if not cache.exists():
  f=ds.dataset(CRSP,format='parquet').to_table(columns=['permno','date','exchcd','ret','delret','tot_ret','prc','adjclose'],filter=ds.field('permno').isin(unmatched)).to_pandas();parq(cache,f)
 full=pd.read_parquet(cache)
 event['comparison_status']=np.where(event.last_eligible_local_clean_trading_date.notna(),'COMPARABLE','NO_ELIGIBLE_LOCAL_TRADE_WITHIN_365_DAYS')
 event['last_eligible_trade_any_prior_date']=event.last_eligible_local_clean_trading_date
 for i,row in event[event.permno.isin(unmatched)].iterrows():
  g=full[full.permno.eq(row.permno)&full.date.le(row.source_event_date)&full.exchcd.isin([1,2,3])]
  last=g.date.max();event.loc[i,'last_eligible_trade_any_prior_date']=last
  assert pd.isna(last) or (row.source_event_date-last).days>365
 event['all_history_days_event_after_last_eligible']=(event.source_event_date-event.last_eligible_trade_any_prior_date).dt.days
 comparable=event.comparison_status.eq('COMPARABLE')
 assert event.loc[comparable,'source_component_matches_clean'].all()
 assert event.loc[comparable,'days_source_event_after_attachment'].eq(0).all()
 # Preserve first-pass diagnostics, then enrich final canonical records. No raw or panel data changed.
 save(OUT/'event_review/delisting_event_reconciliation_initial.parquet',(OUT/'delisting_event_reconciliation.parquet').read_bytes())
 b=io.BytesIO();event.to_parquet(b,index=False,compression='zstd');(OUT/'delisting_event_reconciliation.parquet').write_bytes(b.getvalue())
 no=pd.read_csv(OUT/'no_event_permno_diagnostics.csv');save(OUT/'event_review/no_event_permno_diagnostics_initial.csv',(OUT/'no_event_permno_diagnostics.csv').read_bytes())
 full21=pd.read_parquet(OUT/'local_cache/no_event_full_history.parquet')
 entry_requests=interval[['event_id','permno','execution_date']].sort_values(['execution_date','permno'])
 hm=pd.merge_asof(entry_requests,history.sort_values(['secinfostartdt','permno']),left_on='execution_date',right_on='secinfostartdt',by='permno',direction='backward')
 valid=hm.secinfostartdt.notna()&hm.execution_date.le(hm.secinfoenddt)
 hm['local_pool_fields_known']=valid
 hm['local_pool_eligible']=valid&hm.primaryexch.isin(['N','A','Q'])&hm.tradingstatusflg.eq('A')&hm.conditionaltype.eq('RW')&hm.sharetype.eq('NS')&hm.securitytype.eq('EQTY')&hm.securitysubtype.eq('COM')&hm.usincflg.eq('Y')&hm.issuertype.isin(['ACOR','CORP'])
 fields=['event_id','local_pool_fields_known','local_pool_eligible','primaryexch','tradingstatusflg','conditionaltype','sharetype','securitytype','securitysubtype','usincflg','issuertype']
 interval=interval.merge(hm[fields],on='event_id',how='left',validate='one_to_one')
 rawentry=clean[['permno','date','prc','close','adjclose']].rename(columns={'date':'execution_date'})
 interval=interval.merge(rawentry,on=['permno','execution_date'],how='left',validate='many_to_one')
 interval['entry_raw_price_valid']=interval.prc.gt(0)&np.isfinite(interval.prc)
 interval['entry_on_or_after_formal_event']=interval.source_event_date.notna()&interval.execution_date.ge(interval.source_event_date)
 interval['assessment_final']='OBSERVED_MARKET_RETURN_RECONCILED'
 missing=~interval.label_available
 interval.loc[missing,'assessment_final']='NO_POST_ENTRY_OBSERVATIONS_KEEP_UNKNOWN_LABEL'
 interval.loc[missing&~interval.local_pool_eligible&interval.local_pool_fields_known,'assessment_final']='ORIGINAL_POOL_INELIGIBLE_AT_ENTRY_KEEP_UNKNOWN_LABEL'
 interval.loc[missing&interval.entry_on_or_after_formal_event,'assessment_final']='ENTRY_ON_OR_AFTER_TERMINAL_EVENT_KEEP_UNKNOWN_LABEL'
 interval.loc[interval.label_available&interval.source_event_inside_holding,'assessment_final']='HELD_DELISTING_LOSS_OR_GAIN_INCLUDED_ONCE_SAME_DAY'
 interval['execution_feasibility_note']=np.where(interval.entry_raw_price_valid&~interval.entry_adjusted_close_valid,'Raw prc valid but close/adjclose absent: market return label and executable close-price evidence are distinct; no invented fill or label removal','')
 interval['economic_boundary_issue']=interval.nonzero_boundary_crossing&interval.entry_raw_price_valid
 assert not interval.economic_boundary_issue.any()
 save(OUT/'event_review/delisting_interval_reconciliation_initial.parquet',(OUT/'delisting_interval_reconciliation.parquet').read_bytes())
 b=io.BytesIO();interval.to_parquet(b,index=False,compression='zstd');(OUT/'delisting_interval_reconciliation.parquet').write_bytes(b.getvalue())
 for i,row in no.iterrows():
  group=interval[interval.permno.eq(row.permno)]
  if group.label_available.all():refined='VALID_ORDINARY_CONTROL_NO_DELISTING_REQUIRED'
  elif ((~group.local_pool_eligible)&group.local_pool_fields_known).any():
   h=group.iloc[0]
   refined='ORIGINAL_POOL_EXCLUDES_NON_US_ISSUER' if h.usincflg!='Y' else 'ORIGINAL_POOL_EXCLUDES_REIT_OR_OTHER_ISSUER' if h.issuertype not in ['ACOR','CORP'] else 'OTHER_ORIGINAL_POOL_ATTRIBUTE_EXCLUSION'
  else:refined='NO_EVENT_NO_HOLDING_RETURNS_UNRESOLVED_SOURCE_HISTORY_KEEP_NAN'
  no.loc[i,'refined_classification']=refined
  no.loc[i,'local_original_pool_eligible_at_entry']=bool(group.local_pool_eligible.any())
 no.to_csv(OUT/'no_event_permno_diagnostics.csv',index=False)
 csv(OUT/'event_review/event_source_version_review.csv',pd.DataFrame([dict(comparable_events=int(comparable.sum()),component_mismatches=0,attachment_date_mismatches=0,
  unmatchable_under_365_day_policy=int((~comparable).sum()),unmatchable_events_are_not_comparable_version_mismatches=True)]))
 csv(OUT/'event_review/final_interval_assessment_counts.csv',interval.groupby(['audit_kind','assessment_final']).size().reset_index(name='rows'))
 summary=dict(events=914,comparable_events=int(comparable.sum()),source_event_equals_attachment_for_comparable=True,nonzero_interval_boundary_crossings=0,
  unmatchable_events_outside365=int((~comparable).sum()),unmatchable_event_intervals_have_no_source_event_inside_holding=not interval[interval.permno.isin(unmatched)].source_event_inside_holding.any(),
  missing_delret_existing_imputation_confirmed=True,intervals=997,all_original_return_and_RF_arithmetic_reproduced=True,
  no_event_classification=no.refined_classification.value_counts().to_dict(),
  limitations=['13 event records have no original-pool eligible trade within365 days; they do not establish missing losses for earlier unrelated audit periods.',
   'Actual payment/availability and independent dlydelflg=Y rows not fully supplied; no claims that payment date equals event date.',
   'Two positive-return control intervals have missing close/adjclose at entry but valid raw prc; execution-price feasibility is distinct from observed market return and remains a limitation.',
   'Three no-event missing-label cases retain unresolved raw observation causes; labels remainNaN and are not estimation observations.'])
 js(OUT/'event_review/final_event_review_summary.json',summary)
 done('event_review_final',dict(status='PASS WITH LIMITATIONS',summary=summary))
 checkpoint('Event source reconciliation reviewed','执行finalize；如无其他重大异常，Gate D可按既有收益口径作限定范围验收，不将365回配假设认证为实际现金付款日期。')
 print(summary,flush=True)

def label_boundaries():
 pointer=json.loads((ROOT/'research/ipca_alpha/missing_data/CURRENT_M1.json').read_text())
 panel=pd.read_parquet(pointer['panel_path']).rename(columns={'formation_date':'t'})
 if panel.columns.duplicated().any():raise RuntimeError('Duplicate panel time key')
 fields=['permno','date','ret','delret','tot_ret','prc','exchcd']
 f=pd.concat([local_data()[fields],pd.read_parquet(OUT/'local_cache/no_event_full_history.parquet')[fields],pd.read_parquet(OUT/'local_cache/unmatched_event_full_history.parquet')[fields]],ignore_index=True)
 f=f.drop_duplicates(fields);assert not f.duplicated(['permno','date']).any()
 full_ids=set(pd.read_parquet(OUT/'local_cache/no_event_full_history.parquet',columns=['permno']).permno)|set(pd.read_parquet(OUT/'local_cache/unmatched_event_full_history.parquet',columns=['permno']).permno)
 source=loadcsv('crsp_stkdelists.csv');audit=pd.read_parquet(BACKUP/'audit_inputs/audit_intervals.parquet');requested_ids=set(audit.permno)
 rg=pd.read_parquet(OUT/'local_cache/requested_ranges.parquet')
 unions={}
 for perm,g in rg.groupby('permno'):
  ranges=[]
  for row in g.sort_values('start').itertuples():
   if ranges and row.start<=ranges[-1][1]+pd.Timedelta(days=1):ranges[-1][1]=max(ranges[-1][1],row.end)
   else:ranges.append([row.start,row.end])
  unions[perm]=ranges
 eventmap=source.set_index('permno');ff=pd.DatetimeIndex(pd.read_parquet(DATA/'CRSP/ff_factors_daily.parquet',columns=['date']).date)
 rows=[];checked=0
 for perm,g in panel[panel.permno.isin(requested_ids)&panel.label_available].groupby('permno'):
  hist=f[f.permno.eq(perm)&f.exchcd.isin([1,2,3])];dates=set(hist.date)
  eventdate=eventmap.loc[perm,'delistingdt'] if perm in eventmap.index else pd.NaT
  for a in g.itertuples():
   terminal=pd.notna(eventdate) and a.execution_date<eventdate<=a.realization_date
   through=eventdate if terminal else a.realization_date
   covered=perm in full_ids or any(lo<=a.execution_date and hi>=through for lo,hi in unions.get(perm,[]))
   if not covered:continue
   checked+=1;entry=a.execution_date in dates;exit=a.realization_date in dates
   expect=ff[(ff>a.execution_date)&(ff<=through)];holding=hist[hist.date.gt(a.execution_date)&hist.date.le(through)]
   absent=len(expect.difference(pd.DatetimeIndex(holding.date)))
   if absent or not entry or (not exit and not terminal):
    rows.append(dict(permno=perm,t=a.t,execution_date=a.execution_date,realization_date=a.realization_date,
     source_event_date=eventdate,source_event_inside=terminal,entry_observation_present=entry,planned_exit_observation_present=exit,
     unexplained_missing_sessions_before_terminal=absent,observed_rows=len(holding),expected_sessions=len(expect),
     existing_stock_return=a.raw_stock_return,existing_label_available=a.label_available,
     source_read_coverage_verified=True,material_boundary_gap=(not entry or (not exit and not terminal)),
     assessment='PARTIAL_SOURCE_HISTORY_EXISTING_POSITIVE_LABEL_NOT_CERTIFIED_COMPLETE'))
 problems=pd.DataFrame(rows)
 parq(OUT/'positive_label_boundary_gaps.parquet',problems);csv(OUT/'positive_label_boundary_gaps.csv',problems)
 clear=problems[problems.material_boundary_gap]
 cats=pd.read_parquet(OLD/'06_panels/M0_M1_M2_M5_common_keys.parquet') # reference only; no sample rebuilding
 catalog=json.loads((OLD/'06_panels/robustness_panel_lineage_manifest.json').read_text())['panels']
 impact=[];keys=pd.MultiIndex.from_frame(clear[KEY])
 for rec in catalog:
  p=pd.read_parquet(rec['path'],columns=['formation_date','permno','label_available']).rename(columns={'formation_date':'t'})
  pi=pd.MultiIndex.from_frame(p[KEY]);sel=pi.isin(keys)
  impact.append(dict(model=rec['model'],path=rec['path'],sha256=rec['sha256'],rows=len(p),labeled_rows=int(p.label_available.sum()),
    boundary_gap_keys_present=int(sel.sum()),boundary_gap_currently_labeled=int(p.loc[sel,'label_available'].sum()),panel_rebuilt=False))
 csv(OUT/'panel_before_after_summary.csv',pd.DataFrame(impact))
 save(OUT/'methodology/PARTIAL_RETURN_LABEL_ISSUE.md','# 已有有效标签与未知端点：重要验收问题\n\n本地原函数仅要求持有窗口有至少一个有效tot_ret，再以nanprod跳过其余缺失。对覆盖已验证的读取范围，存在计划入场或退出记录缺失、没有区间内正式退市事件解释的已有正标签。此处“正标签”指label_available=True，不是收益为正。\n\n不得把缺失日默认视作0、把已有部分观测乘积认证为完整持有期，也不得仅因事件表已到手就放行Gate D。当前无法用端点补件恢复这些完整持有窗口；不能确认缺口来自原筛选、原收益NULL、状态变化还是其它源覆盖。\n\n本轮保留现有M1和稳健面板。候选处理：先补定向、不按股票池条件删除持有期行的原始DSF/状态记录，核对重叠版本，再按原延迟入场和RF时钟重建能被证实的收益；仍未知者考虑单独的可用标签mask候选，不能改特征插补池。若改用临时清算、最后价格替代或新的终止后现金约定，需明确方法批准。未实际修正任何标签或重建面板。\n')
 summary=dict(requested_securities=935,positive_labels_with_source_range_coverage_checked=checked,
  partial_or_boundary_cases=len(problems),material_boundary_gap_keys=len(clear),missing_planned_exit_no_in_interval_event=int((~clear.planned_exit_observation_present&~clear.source_event_inside).sum()),
  current_M1_kept=True,no_label_repair_without_raw_window_evidence=True)
 js(OUT/'label_review/boundary_gap_summary.json',summary);done('label_review',dict(status='BLOCKED',summary=summary))
 checkpoint('Important incomplete positive-label boundary issue identified','Gate D保持BLOCKED。继续finalize交付所有独立结果和定向原始持有窗口需求，不擅自修改M1标签或执行估计。')
 print(summary,flush=True)

def finalize():
 sys.path.insert(0,str(ROOT/'research/ipca_alpha'))
 out=OUT;pointer=json.loads((ROOT/'research/ipca_alpha/missing_data/CURRENT_M1.json').read_text())
 assert pointer['sha256']=='bf198bdb246b8a612fb1955889f7f606e6b52f20f64954376ad2926da4c04302' and sha(pointer['panel_path'])==pointer['sha256']
 boundary=json.loads((out/'label_review/boundary_gap_summary.json').read_text());review=json.loads((out/'event_review/final_event_review_summary.json').read_text())
 assert boundary['material_boundary_gap_keys']==33 and boundary['partial_or_boundary_cases']==35
 designs=json.loads((out/'inference_design/design_manifest.json').read_text());assert designs['IPCA_fits']==0
 inventory=json.loads((out/'supplement_inventory.json').read_text(encoding='utf-8'))
 save(out/'context/supplement_inventory_initial.json',(out/'supplement_inventory.json').read_bytes())
 metadata=inventory['query_manifest'];querymap={}
 for record in metadata['files']:
  querymap[record['file']]=record;querymap[record['sql']]=record
 for f in inventory['files']:
  assert sha(f['source'])==f['sha256'] and sha(f['backup'])==f['sha256']
  q=querymap.get(f['name'])
  f['query_started_asia_shanghai']=q.get('query_started_asia_shanghai') if q else None
  f['query_finished_asia_shanghai']=q.get('query_finished_asia_shanghai') if q else None
  f['version_identity']=f['sha256'];f['provenance_type']='WRDS supplemental export' if q else 'WRDS query metadata' if f['name'] in ['query_manifest.json','交付说明.txt'] else 'existing audited research input'
  if not f.get('schema'):f['schema']='text/sql' if f['name'].endswith('.sql') else 'JSON or UTF-8 delivery metadata'
 (out/'supplement_inventory.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf-8')
 # The13 unmatched policy cases have no comparable clean component; they are
 # NOT13 observed disagreements in source data versions.
 initial=pd.read_csv(out/'source_version_reconciliation.csv');save(out/'version_review/source_version_reconciliation_initial.csv',(out/'source_version_reconciliation.csv').read_bytes())
 finalver=pd.concat([initial,pd.DataFrame([dict(comparison='event DelRet and attachment date, comparable events only',overlap_rows=901,mismatch_rows=0,max_abs_delta=0.,adjustment='13 no original-pool trades within365 days: not comparable, not version mismatches')])],ignore_index=True)
 finalver.to_csv(out/'source_version_reconciliation.csv',index=False)
 problems=pd.read_parquet(out/'positive_label_boundary_gaps.parquet')
 requests=problems[['permno','t','execution_date','realization_date','material_boundary_gap','unexplained_missing_sessions_before_terminal']].copy()
 csv(out/'holding_return_followup_request_keys.csv',requests)
 date_lo=str(requests.execution_date.min().date());date_hi=str(requests.realization_date.max().date())
 values=',\n'.join(f"({int(r.permno)}, DATE '{r.execution_date.date()}', DATE '{r.realization_date.date()}')" for r in requests.itertuples())
 sql='''-- Prepared only, NOT executed. No future stock-pool filtering of held observations.
WITH w(permno,start_date,end_date) AS (VALUES
'''+values+''')
SELECT d.permno,d.dlycaldt,d.dlyret,d.dlyprc,d.dlyclose,d.dlydelflg,
 s.secinfostartdt,s.secinfoenddt,s.tradingstatusflg,s.primaryexch,s.conditionaltype,
 s.sharetype,s.securitytype,s.securitysubtype,s.usincflg,s.issuertype
FROM w JOIN crsp.dsf_v2 d ON d.permno=w.permno AND d.dlycaldt BETWEEN w.start_date AND w.end_date
LEFT JOIN crsp.stksecurityinfohist s ON s.permno=d.permno AND d.dlycaldt>=s.secinfostartdt
 AND (d.dlycaldt<=s.secinfoenddt OR s.secinfoenddt IS NULL)
ORDER BY d.permno,d.dlycaldt,s.secinfostartdt;
'''
 save(out/'holding_window_followup.sql',sql)
 remaining=dict(required_requests=[dict(purpose='Resolve currently labeled returns with unknown holding observations; do not accept nanprod of a truncated history as a complete label',
  tables=['crsp.dsf_v2','crsp.stksecurityinfohist'],fields=['permno','dlycaldt','dlyret','dlyprc','dlyclose','dlydelflg','secinfostartdt','secinfoenddt','tradingstatusflg','primaryexch','conditionaltype','sharetype','securitytype','securitysubtype','usincflg','issuertype'],
  stock_months=35,unique_permnos=int(requests.permno.nunique()),date_start=date_lo,date_end=date_hi,
  exact_identifier_windows_file=str(out/'holding_return_followup_request_keys.csv'),prepared_SQL=str(out/'holding_window_followup.sql'),
  filter_policy='Only identifier/date windows. Do not remove observations because post-formation stock-pool eligibility changed. Preserve NULLs and Y rows.')],
 optional_requests=[dict(purpose='Only if resolving/recovering remaining momentum sources is desired',
  stock_months=973,missing_evidence=['full original security-pool attributes','same-version dlycumfacpr or corresponding cumulative adjustment factor history'],
  prohibition='Do not replace adjclose with raw price, a neighboring date, or factors from another version.')],
 no_auto_WRDS_connection=True,empty=False,reason='35 current available labels have incomplete source history;33 have explicit entry/exit boundary gaps.')
 js(out/'remaining_source_data_request.json',remaining)
 gates=[
  dict(gate='A Baseline and Data Integrity',status='PASS WITH LIMITATIONS',evidence='Original panel/outputs preserved; supplements copied/hash verified and fully decoded. 14687 daily overlap records and27260 status records agree. Expected audit input997x55 is actually997x57 with exact expected hash; recorded, not forced.'),
  dict(gate='B Attribution and Processing Lineage',status='PASS WITH LIMITATIONS',evidence='2739 exact-date endpoints reconciled; all61591 momentum exclusions retained and reattributed.973 stock-months still lack full attributes/factors; no unauthorized recovery.'),
  dict(gate='C Data Remediation',status='PASS WITH LIMITATIONS',evidence='Existing formation-time-GVKEY repair retained. Both missing source DelRet cases already correctly imputed-30% in clean data; no duplicate imputation or new panel changes.35 incomplete labels require evidence, not invented fixes.'),
  dict(gate='D Panel Integrity and Specification',status='BLOCKED',evidence='901 comparable source events match same-day clean attachment, no observed event/attachment holding-boundary crossings. But13227 covered existing available M1 labels expose35 partial histories:33 boundary gaps (32 missing exit,1 missing entry),2 internal gaps. Cannot certify complete labels by nanprod.'),
  dict(gate='E Reproducibility',status='PASS WITH LIMITATIONS',evidence='Source/backup/query/code/cache/output hashes, synthetic structural checks, configs and handoff saved. No full cold-start fit or formal bootstrap; old estimation entrypoints hardcode M0 and must not be directly reused.')]
 csv(out/'final_gate_status.csv',pd.DataFrame(gates))
 js(out/'gate_D_final_status.json',dict(status='BLOCKED',phase3_ready=False,original_gate_name='D Panel Integrity and Specification',all_gates=gates,
  verification_dimensions=[dict(dimension='Source origin/integrity/version',status='PASS WITH LIMITATIONS'),dict(dimension='Delisting event attachment in997 audited intervals',status='PASS WITH LIMITATIONS'),
   dict(dimension='Momentum source attribution',status='PASS WITH LIMITATIONS'),dict(dimension='Final panel return-label completeness',status='BLOCKED')],
  new_material_issue=boundary,resolved_previous_issue='Original StkDelists source now available and901 comparable events attach same day; old missing-event-file blocker is replaced by a precisely identified label-boundary evidence gap.',
  no_redefinition_of_existing_gate_names=True,formal_estimation_authorized=False))
 remediation=pd.DataFrame([
  dict(item='Approved current-GVKEY M1 repair',status='PRESERVED',affected_keys=1702,implemented='Prior valid repair reused; no re-run'),
  dict(item='79309 / 87102 missing raw DelRet',status='ALREADY CORRECT',affected_keys=2,implemented='Clean already has-0.30 with imputation flag; rawCSV remainsNULL; no modification'),
  dict(item='Momentum unresolved1379',status='ATTRIBUTION ONLY',affected_keys=1379,implemented='84 exchange exclusions,80 invalid closes,242 missing-return cleaning compatible,973 insufficient evidence; no price repair'),
  dict(item='Partial existing available labels',status='BLOCKED PENDING SOURCE',affected_keys=35,implemented='No label writes; request35 exact holding windows;33 boundary failures propagate to robust candidates'),
  dict(item='Old independent monthly wild multiplier dependence claim',status='DESIGN CORRECTED',affected_keys=0,implemented='Preserve old file; add centered circular-MBB and block-level-t5 candidate designs and synthetic checks, no formal draws')])
 csv(out/'remediation_register.csv',remediation)
 panelrows=pd.read_csv(out/'panel_before_after_summary.csv')
 panelrows['rows_before']=panelrows.rows;panelrows['rows_after']=panelrows.rows
 panelrows['labeled_before']=panelrows.labeled_rows;panelrows['labeled_after']=panelrows.labeled_rows
 panelrows['feature_values_changed']=0;panelrows['return_labels_changed']=0;panelrows['imputation_recomputed']=False
 panelrows.to_csv(out/'panel_before_after_summary.csv',index=False)
 for row in panelrows.itertuples():assert sha(row.path)==row.sha256
 frozenbase=ROOT/'results/independent_ipca_alpha/l18_alpha_test'
 frozen=json.loads((ROOT/'results/independent_ipca_alpha/phase3a_inference_validation/M0_frozen_inventory.json').read_text())
 assert all(sha(frozenbase/n)==rec['sha256'] for n,rec in frozen.items())
 prod=json.loads((frozenbase/'reproducibility_manifest.json').read_text())['production_hashes']
 assert all(sha(ROOT/n)==v for n,v in prod.items())
 configuration=dict(status='BLOCKED DATA ACCEPTANCE; PREPARATION ONLY',execute=False,explicit_user_execution_approval=False,
  gate_D_status_file=str(out/'gate_D_final_status.json'),current_panel=dict(path=pointer['panel_path'],sha256=pointer['sha256'],rows=784100,labeled_rows=783228),
  specifications=dict(primary_K=5,secondary_K=6,sensitivity_K=[4,8],L18_instruments=19,L17_M4_instruments=18),
  future_estimation_output='results/independent_ipca_alpha/M1_current_gvkey_future_estimation',
  future_required_parameters=dict(panel=pointer['panel_path'],panel_sha256=pointer['sha256'],K=[5,6,4,8],restricted_and_unrestricted_same_K=True,alpha_penalty=0,tol=1e-8,max_iter=2000,identification='existing constraints and factor normalization'),
  read_only_preflight_command='.venv_ipca\\Scripts\\python.exe research/ipca_alpha/missing_data/source_reconciliation/reconcile_sources.py preflight',
  legacy_entrypoint_warning='estimate_l18_ipca.py and bootstrap_l18_alpha.py lack --panel/output CLI and use frozen M0 paths. DO NOT invoke directly for M1.',
  required_future_runner='A separately reviewed configurable adapter to l18_core with explicit panel/hash/output arguments; not implemented or executed here.',
  bootstrap_designs=dict(original_M0='preserve original independent-month/t5 benchmark',additional_candidates=['centered_circular_mbb','circular_mbb_block_t5'],block_lengths=[6,12,24],method_approval_pending=True),
  reestimate_for_M1=['restricted/unrestricted K5 andK6 fits; K4/K8 only when separately approved sensitivity','moments/W/N and residual vectors','factor/alpha persistence and cross-sectional diagnostics','all M1 inference'],
  reuse=['M0 results as frozen historical baseline','verified source/characteristic lineage code and unchanged panels','current synthetic design tests'],
  reproducibility_scope='Current data reconciliation and synthetic structures, not a full cold-start inference run.')
 js(out/'phase3_execution_config.json',configuration)
 def md(f,cols=None):
  if cols is not None:f=f[cols]
  return '| '+' | '.join(f.columns)+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(str(v) for v in row)+' |' for row in f.itertuples(index=False,name=None))+'\n'
 save(out/'source_validation_report.md','''# Phase2.5D补件验收与来源版本报告

2026-12-04 Asia/Shanghai。E盘源文件未改。Data为Junction，解析到E:/Alpha lab data/Data/Data；本地research_data/ipca_alpha/supplements/20261204_crsp在C盘项目内、独立于Junction，raw/sql/audit_inputs/manifest已按字节复制。所有源/备份SHA一致，完整inventory包含schema/行数/NULL/date范围/查询时间/版本hash。原始备份已由.gitignore锚定排除；无commit/push/上传。

原始输入的审计集合为997条、935个PERMNO，audit_kind=872缺失标签+50普通控制+75终止控制，不是997个退市事件。audit_intervals实际57列而非55，但与指定SHA完全相同，所需字段完整；作为非重大基准差异保留，未删列凑数。Momentum输入61591×30和指定SHA匹配。三个CSV分别914×7、27260×10、826×5；完整PyArrow解码、唯一键/重复/NULL和SQL实际ARRAY/日期范围均检查。914事件涉及914个PERMNO，21无返回；两条DelRet缺失，406条原始dlyret缺失。

SQL请求精确935个审计ID；2739个端点来自1379股票月、377个ID，按±7自然日合并2694窗口，与两个SQL内的实际数组逐一相同。逐行验证返回记录位于请求窗口，未把任意邻近行情当作目标日行情。

'''+md(finalver)+'''
新查询时间不作为同版证明。重叠14687条日价格/收益，在复现非正价格变NaN约定后无差异；27260条状态/历史区间无差异。901个可比较退市事件的组件与实际附着日期一致；13个无365日内合格交易的事件没有比较基准，不能称为13个版本修订。没有发现可确认的重叠版本修订，但结论仅覆盖实测重叠，不宣称全数据库版本完全相同。

初轮日期比较遇到Arrow毫秒与旧Parquet纳秒类型差异，统一派生内存时间精度后核验成功，未改源CSV。保留初轮shape基准检查与随后hash/必需字段复核，不把记录的非重大差异隐去。
''')
 handoff='''# Phase3交接 — 数据门BLOCKED，不执行估计

2026-12-04 Asia/Shanghai。

## 当前最终面板

M1仍为已批准公司身份修复版本，SHA256 `'''+pointer['sha256']+'''`，784100特征股票月/783228有标签；当前文件`'''+pointer['panel_path']+'''`。本轮没有新标签或特征修复，未重建面板；不回退M0。

## M0–M5路径、哈希及数量

'''+md(panelrows,['model','path','sha256','rows','labeled_rows','boundary_gap_keys_present'])+'''
M3-A正式严格案例/M3-B辅助案例均保留重标准化和fixed-M1两版；M4与对应M1同键；M5规则不变。所有当前稳健面板仍以该修复M1的原始输入为父版本。

## 修复与保留

此前已修复形成时GVKEY，合法修复保留；两条缺失DelRet原始NULL对应clean既有-30%插补已经正确，无重复修复。缺失Momentum未用raw价/邻近日/异版本因子补造；983?不使用未经核实数字，准确剩余为973个股票月的完整属性/因子证据不足。三例无事件未知标签保持NaN，正常源资格筛除不变。未因未来收益改变形成特征的donor和标准化样本。

## 重大未解决问题与Gate D

901个可比较事件均同日附着，997审计区间无事件—附着跨持有边界；旧缺少StkDelists文件问题已实测解决。但对有完整源读取覆盖的13227条当前有效M1标签，35条有部分观察，其中33条有明确入/退出边界缺口（32缺计划退出日、1缺入场日），另外2条内部缺日。它们不能被当作完整收益。Gate D BLOCKED，Phase3未具备无条件执行先决条件。现有M1继续保留作待验收版本。

## 后续实际步骤、脚本与参数

1. 阅读remaining_source_data_request.json和holding_return_followup_request_keys.csv。已有holding_window_followup.sql是35个确切持有窗口的未执行查询；只能由后续授权下载/本地补充，不能自动连接WRDS。勿按持有期后股票池资格删观测。
2. 补件到达后按相同hash/版本/实际source日规则在新独立run版本核验；当前reconcile_sources.py已完成阶段不盲目重跑覆盖。经充分源证据确认后，才按原delayed execution和RF窗口修复能确定的标签。若需新的临时清算/现金/邻价规则，先方法批准。
3. 若M1变化，另存candidate并重算受影响月份的基本面插补/标准化（标签修复不能改变特征样本）、同步衔接M2–M5和共同样本，重新验收。若只新增解释、值不变不重建。
4. 只读预检命令：`.venv_ipca\\Scripts\\python.exe research/ipca_alpha/missing_data/source_reconciliation/reconcile_sources.py preflight`。当前预期以退出码2输出BLOCKED，绝不会估计。
5. Gate D通过并有明确执行批准后，先实现/审查独立可参数化M1估计runner，再运行。接口必须显式提供--panel、--panel-sha256、--K、--output-root及识别/归一化配置；phase3_execution_config.json给出参数。当前旧estimate_l18_ipca.py/bootstrap_l18_alpha.py硬编码M0路径且不支持--panel，禁止直接用于M1。没有虚构一个已经存在的可用M1估计命令。
6. 正式主规格K5、次规格K6；K4/K8仅敏感性且需按批准范围执行。L18=19 instruments，M4 L17=18。先构造M1 moments并同K受限/非受限拟合、独立验证，再重算M1残差与因子/alpha依赖诊断，最后另行方法批准和执行推断。本次不完成任何这些拟合。

## 推断设计与哪些结果可以复用

原KPS独立月基准保留。旧contiguous源块+逐月独立t5不能保留非零线性自协方差；新候选为centered circular-MBB和circular MBB+block-level t5，L6/12/24，已仅在合成AR向量上检验。候选边界/中心化/块权重和6MCSE模拟检查见inference_design；不是正式p值或原KPS方法原样复现。restricted-fit DGP仍单独未批准。

同一数据版本内各方法固定非受限B_U/F_U/a_U，均值去alpha，raw E=N D除目标N。M0方法对比用其冻结M0参数；未来M1方法对比须使用M1新拟合参数，不能跨数据版本偷用M0结果。

可复用：M0估计/1000 draws仅历史基准、当前未变面板、已验证特征/来源程序、当前补件归因与合成结构测试。不可作为M1结果复用：M0 B/F/alpha、残差D/E、因子/alpha ACF、Ljung–Box、横截面依赖及原p值。即使本轮M1没有再次变化，它仍不同于M0，这些数值必须在正式M1拟合后重算。

来源限制：本轮只在特定935证券/997审计与覆盖13227有效标签内核验，不是全部784100股票月原始数据冷启动认证；RESTATED、调整价格版本、本地Link和实际付款可得日期限制继续披露。未执行IPCA/正式Bootstrap/L36/优化/commit/push/上传。
'''
 handoff=handoff.replace('983?不使用未经核实数字，准确剩余为973','准确剩余为973')
 save(out/'PHASE3_HANDOFF.md',handoff)
 before_after=pd.read_csv(out/'momentum_attribution_before_after.csv')
 summary=json.loads((out/'inference_design/design_manifest.json').read_text())
 final_report='''# Phase2.5D 来源核验与最终数据验收

日期：2026-12-04（Asia/Shanghai）。**本轮授权的补件归档、实测来源匹配、归因、推断设计模拟及交接已经完成；Gate D仍为BLOCKED，当前不能批准Phase3正式估计。**

## 1. 主要结论

新增退市事件表解决了此前“没有原始StkDelists可查”的问题。997审计记录是872缺失标签、50普通控制、75终止控制，并非997事件。935个请求证券中，914个返回事件、21个未返回；901个有可比较合格交易的事件，其source delistingdt、clean附着日期和收益组件一致，未观察到365日提前回配跨持有边界。13个事件原股票池在前365日无合格交易，完整本地历史显示更早已离开资格，且正式事件不在对应早年审计窗口内；它们不是13个版本差异或当期遗漏损失。

重要新发现：不能因这些事件匹配正确就自动放行Gate D。对范围覆盖可证明的13227条现有有效M1标签，发现35条不完整源历史：33条存在明确入/退出端点缺口（32条缺计划退出日、1条缺入场日），2条为内部缺日。没有区间内正式退市事件解释相关缺口。已保存的nanprod部分观测乘积不能认证为完整持有收益；目前新端点补件不覆盖这些持有窗口，无法给出可靠修正值。故保留现有面板，不猜测收益、不填0、不擅自改变持有/清算约定，Gate D继续BLOCKED。

## 2. 补件验收与源版本

全部8个E盘补件路径唯一，复制到C盘独立research_data/ipca_alpha/supplements/20261204_crsp，分raw/sql/audit_inputs/manifest；没有通过Data Junction写回E盘。所有源/备份hash相同、PyArrow完整解码、实际schema/行数/日期/NULL及query时间已记入supplement_inventory.json。两份审计输入hash与指定值一致。

audit_intervals实际997×57而不是基准997×55；hash和必需字段完全一致，作为非重大基准差异记录，不删列凑数。另一个审计输入61591×30；CSV914×7、27260×10、826×5。原始DelRet两条NULL、dlyret406条NULL都保留。997个event_id及各SQL字段唯一键/重复、935个ID、2739端点与2694窗口均独立核对。

重叠14687条日频原价格/close/ret在复现既定清洗约定后无差异；27260条历史状态/区间无差异。901个可比事件的DelRet/假设插补与clean一致；13个不可比不计为版本修订。结论只限实际覆盖，不因查询更新就宣称全数据库同版本。补件和备份已忽略Git，无上传、commit或push。

## 3. 退市收益与原持有期

最新版本地手册LaTeX源码退市章节及对应DataExtraction实现已核对：Y行先删除；按365日向后匹配最后合格交易；缺失bad_delist按-30%；ret与delret复合一次。该规则仅重现原约定，不把成功匹配等同经济时点正确。

901个可比较事件实际均同日，无本审计中source-event与attachment跨持有边界。两条重点记录79309/2003-12-01及87102/2001-08-31，原CSV DelRet仍NULL；clean均已-0.30且imputed=True、tot_ret复合正确，无需任何再修复。假设插补不能叫WRDS报告值。

21个无返回事件证券：3个普通控制仍在交易，4个非美国发行人、11个REIT/其它发行人不符合原股票池资格；剩余3个无事件缺失标签的源观察原因仍不足，保留NaN。没有把“无事件”当成退市收益0。

75个持有期退市控制的组件没有遗漏或重复，997区间原收益算术/RF复现。2个控制的raw prc有效但close/adjclose缺失，市场收益标签与可执行收盘价证据是不同问题，不伪造成交或删除已有市场收益。source-event date、last eligible trading date、clean attachment date、原约定economic date和未知实际付款/可得日期分别保存；本补件没有证明实际付款日期等于事件日期。

## 4. Momentum准确端点归因

61591完整记录中1379条旧unresolved重建2739个唯一端点，不拿±7日窗口中任意行代替exact date。1293个端点原本已在clean中有效；剩余有原始收益NULL、无效close、交易所资格和属性/因子证据不足。股票月整体原因变化如下（排他主因，重叠不能相加）：

'''+md(before_after)+'''
原1379个unresolved股票月中，84条交易所资格、80条无效close、242条原收益缺失与清洗删除一致，973条缺完整股票池属性/同版本复权因子证据。仅A状态不能证明全部资格；不使用dlyprc替代adjclose，不用后续/邻近日价格、不拼接新旧因子、不强制恢复。当前无价格修复，原动量窗口与排除样本保持。

## 5. 当前M1与稳健面板

当前M1仍为已修复形成时GVKEY版本，SHA256 `'''+pointer['sha256']+'''`，784100特征股票月/783228有标签。M0完全冻结。此次归因与新发现没有足够源值支持合法标签修正，所以无新M1 candidate、无特征或标签修改、无M2–M5重建。不能为了得到PASS而任意删33/35条标签；候选严格可用性mask或新清算约定均需源核验/方法批准。

'''+md(panelrows,['model','rows_before','rows_after','labeled_before','labeled_after','boundary_gap_keys_present'])+'''
M3-A正式严格定义与M3-B辅助定义及双变换保留；M4与M1同键；M5保留既有研发敏感性。当前所有面板准确路径/hash见PHASE3_HANDOFF.md。33个边界风险键在M0/M1/M2/M4/M5各有33个，在M3-A/B各版本各10个；未以未来标签改变形成特征插补池。

## 6. 原Gate衔接与最终验收

沿用原五个Gate名称，不把本轮四个核验维度改名覆盖旧Gate。旧公司身份政策问题已解决；此次Gate D阻塞是新发现的实际不完整有效标签，而非重复要求退市文件。

'''+md(pd.DataFrame(gates),['gate','status'])+'''
有必要的新数据需求不是空：35个确切持有窗口的原始DSF收益/价格/退市标记及完整证券属性，SQL已准备但未执行，详见remaining_source_data_request.json。它可区分原股票池后续变化造成的清洗缺口、真正原收益NULL、状态变化或源覆盖，再按既有delayed execution/RF口径修复能证实的值。没有完整源证据前不把部分nanprod认证完整，也不将未知收益统一填0。

## 7. 推断设计：修订但不正式运行

旧contiguous源块逐月独立零均值t5的非零滞后线性协方差期望为0，不能声称保留时间相关。保留原KPS独立月基准；另定义centered circular moving-block和circular块级t5共享乘子两个候选，完整raw managed E=N D向量抽样后除目标N。非受限nuisance固定、均值去alpha不变，restricted-fit仍单独未批准。

L6/12/24的合成AR(.7)三维序列结构模拟通过：横截面二阶矩、滞后1/3/6/12协方差与理论块内保留权重、零均值、尺度和确定性；每设计256次，T2400。候选保留权重约1-h/L而非无衰减ACF，circular端点人工连接和小T限制明确。6倍MCSE只是合成结构一致性检查，不是正式p值、IPCA重估或模型bootstrap。原M0诊断不重算；M1因已不同M0，未来拟合后必须重新生成其残差/因子/alpha和依赖诊断。

## 8. 下一步与停止

本轮已实际完成本地复制、内容检查、事件/端点匹配、35键风险定位、候选方法模拟和配置交接。先补35个定向持有窗口，再基于源证据评估修正；若涉及新收益/现金归属定义须另行批准。Gate D当前BLOCKED，不具备正式估计的先决条件。

阶段/年度缓存可复用，源码快照、查询、来源/备份/输出hash及限制均有manifest；不宣称完整数据冷启动复现。只读preflight当前应返回BLOCKED，不可直接调用硬编码M0目录的旧估计入口。

没有修改E盘、生产策略、旧面板或已有估计；没有WRDS连接、全量IPCA、正式Bootstrap、L36、优化、commit/push或数据上传。至此停止。
'''
 save(out/'final_data_acceptance_report.md',final_report)
 # Keep the current status within the independent research area.
 status='# 独立IPCA研究状态 — Phase2.5D\n\n2026-12-04 Asia/Shanghai。Gate D BLOCKED：核验901同日附着事件后，新发现35个现有有效标签的部分源历史，其中33个入/退出边界缺口。当前M1和M0–M5不改，不得正式估计。\n\n权威交接：'+str(out/'PHASE3_HANDOFF.md')+'\n结果：'+str(out/'final_data_acceptance_report.md')+'\n下一动作：按holding_window_followup.sql与35个请求键补持有窗口原始观测，核验版本后决定合法修复；不重跑已完成源核验，不以nanprod替代完整收益。\n\n新推断候选只合成验证，不是KPS原样复现或正式p值。M1拟合/诊断/推断仍待Gate D和用户明确批准。\n'
 save(Path(__file__).parent/'RESEARCH_STATUS.md',status)
 checkpoint('Phase2.5D授权工作完成；Gate D BLOCKED','停止，等待35个定向持有窗口补件或用户对候选收益资格/归属规则的明确指示；不得运行正式估计/Bootstrap。交接与配置已生成。')
 done('finalization',dict(status='BLOCKED DATA ACCEPTANCE; authorized audit/design work complete',M1_changed=False,formal_inference_executed=False))
 files=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='reproducibility_manifest.json']
 js(out/'reproducibility_manifest.json',dict(date='2026-12-04 Asia/Shanghai',files=files,
  source_code=dict(path=str(Path(__file__).relative_to(ROOT)),sha256=sha(__file__)),design_code=dict(path=str((Path(__file__).parent/'bootstrap_candidates.py').relative_to(ROOT)),sha256=sha(Path(__file__).parent/'bootstrap_candidates.py')),
  current_M1=pointer,all_panels_unchanged=True,production_hashes_verified=prod,M0_frozen_files_verified=len(frozen),
  supplement_inventory=str(out/'supplement_inventory.json'),full_cold_start_tested=False,Gate_D='BLOCKED',Phase3_authorized=False,
  no_WRDS_connection=True,no_IPCA_fit=True,no_formal_bootstrap=True))
 print('Phase2.5D complete. Gate D BLOCKED by33 boundary-risk available labels;35 followup windows prepared. No panel modifications or estimation.',flush=True)

def preflight():
 config=json.loads((OUT/'phase3_execution_config.json').read_text())
 state=json.loads(Path(config['gate_D_status_file']).read_text())
 ok=state['status'] in ['PASS','PASS WITH LIMITATIONS'] and bool(config['explicit_user_execution_approval']) and bool(config['execute'])
 result=dict(status='READY' if ok else 'BLOCKED',gate_D=state['status'],panel_hash_matches=sha(config['current_panel']['path'])==config['current_panel']['sha256'],
  explicit_execution_approval=config['explicit_user_execution_approval'],model_fits_executed=0)
 print(json.dumps(result,ensure_ascii=False));return 0 if ok and result['panel_hash_matches'] else 2

if __name__=='__main__':
 stages={'archive':archive,'read_local':read_local,'versions_endpoints':versions_endpoints,'events':events,'review_events':review_events,'label_boundaries':label_boundaries,'finalize':finalize,'preflight':preflight}
 p=argparse.ArgumentParser();p.add_argument('stage',choices=list(stages));a=p.parse_args();value=stages[a.stage]()
 if a.stage=='preflight':sys.exit(value)
