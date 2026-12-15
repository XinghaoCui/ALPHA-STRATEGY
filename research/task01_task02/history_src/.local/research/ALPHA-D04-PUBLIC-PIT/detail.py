from local import *
from inspectfacts import plain
import re
x=pd.read_parquet('row_map.parquet')
a=pd.read_parquet('D04_FILING_LINKS.parquet').set_index('rid')
z=pd.read_csv('early.csv',dtype={'gvkey':str,'CIK':str})
z['relationship']=np.where(z.t<z.filing,'strictly_before','same_day')
z['accepted_ET']=z.old.map(a.accepted_ET)
z['source']=z.ACC_NUM.map(lambda acc:'cache/'+acc+'-index.htm')
assert z.t.le(z.filing).all()
z.to_csv('early.csv',index=False)
m=pd.read_csv('D04_IMPACT.csv')
m=m.rename(columns={'before_filing':'before_tradable_filing'})
m.loc[m.pair.isin(['6_F1','6_9','6_12'])&m.stage.eq('train')&m.group.isin(['mixed','matched_base']),'strictly_before']=z.t.lt(z.filing).sum()
m.loc[m.pair.isin(['6_F1','6_9','6_12'])&m.stage.eq('train')&m.group.isin(['mixed','matched_base']),'same_day']=z.t.eq(z.filing).sum()
m.loc[m.pair.isin(['6_F1','6_9','6_12'])&m.stage.isin(['formation','main']),['strictly_before','same_day']]=0
m.to_csv('D04_IMPACT.csv',index=False,na_rep='NA')
# Explicitly isolate the verified baseline consumption set, keeping exits in its denominator.
sub=[]
for pair in ('6_F1','F1_F2','F1_F3','6_9','6_12','6_V','6_ROUND','6_APPLE'):
 o=pd.read_parquet('delta_'+pair+'.parquet')
 for stage,mask in [('train',x.train),('formation',x.form)]:
  good=x.direct&x.rid.map(a.eligible).eq(True)&(~x.lag_direct|x.lag.map(a.eligible).eq(True))
  for label,w in [('F0_consumed_verified',mask&good),('F0_consumed_unverified',mask&x.direct&~good),('F0_fill_only',mask&~x.direct)]:
   y=o[w]
   sub.append(dict(pair=pair,stage=stage,group=label,rows=len(y),changed=y.changed.sum(),exit=y.exit.sum(),fallback=y.fallback.sum(),dropped=y.exit_panel.sum(),changed_x=y.z_changed.gt(0).sum(),to_fill=y.to_fill.sum(),gross=y.original_abs.sum(min_count=1),L1=y.w_delta.abs().sum(min_count=1)))
pd.DataFrame(sub).to_csv('same_keys.csv',index=False)
f=pd.read_parquet('D04_FACT_VINTAGES.parquet')
sub=[]
for p in Path('cache').glob('*_sub.json'):
 r=json.loads(p.read_text())
 for e in r['records']:
  sub.append(dict(pilot=int(p.stem.split('_')[0]),CIK=r['cik'],**{k:e[k] for k in ['accessionNumber','filingDate','reportDate','acceptanceDateTime','primaryDocument','form','items']}))
sub=pd.DataFrame(sub).sort_values(['pilot','filingDate'])
assert not sub.duplicated(['CIK','accessionNumber']).any()
sub.to_csv('SEC_filings.csv',index=False)
v=pd.read_csv('pilot_result.csv',dtype={'gvkey':str})
q=a[a.pilot].join(v.set_index('rid')[['paired','changed','reason']])
q['verified_doc_date']=q.index.map(f.query('event=="A"').drop_duplicates('rid').set_index('rid').filing)
q['exact_period']=q.index.map(f.query('event=="A"').drop_duplicates('rid').set_index('rid').period_end)
q['before_gate']=pd.to_datetime(q.verified_doc_date).lt(q.avail).where(q.verified_doc_date.notna())
q.to_csv('pilot_time_check.csv')
print(q.groupby(['eligible','before_gate'],dropna=False).size())
late=a[a.late.eq(True)&a.train]
print(late.shape)
# Check all SEC response bodies with cached SHA. No contact identifiers retained.
rec=[json.loads(s) for s in Path('access.jsonl').read_text().splitlines()]
seen={sha(p):str(p) for p in Path('cache').iterdir() if p.is_file()}
assert all(r['sha256'] in seen for r in rec if r['status']==200)
print('cached',len(rec),sum(r['bytes'] for r in rec))
print(pd.DataFrame(sub).form.value_counts())
print(f[f.event.eq('A')].groupby('sample').size())
print('availability',len(q[q.before_gate.eq(False)]))
for i in (1,25,27,28,29,37):
 print(i,sub[(sub.pilot==i)&(sub.form.str.endswith('/A')|sub['items'].str.contains('4.02'))].accessionNumber.to_list())
for stage in ('train','form'):
 l=x[x[stage]]
 print(stage,l.t.min(),l.t.max(),l.t.nunique(),l.permno.nunique(),l.direct.sum())
print('multiple',a[a.train&a.eligible].gvkey.nunique())
print(pd.DataFrame([r for r in rec if r['status']==200]).time.iloc[[0,-1]])
