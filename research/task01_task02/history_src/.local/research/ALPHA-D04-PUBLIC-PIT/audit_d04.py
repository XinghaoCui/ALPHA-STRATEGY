from local import *
from inspectfacts import plain
from events import visible, nextday
import re,pyarrow.parquet as pq
from dependency import dep
def test():
 a=pd.read_parquet('D04_FILING_LINKS.parquet').set_index('rid')
 d=pd.read_parquet('D04_FACT_VINTAGES.parquet')
 v=pd.read_csv('decision_versions.csv',parse_dates=['t','available'])
 x=pd.read_parquet('row_map.parquet')
 ok=[]
 def check(name,expr,detail=''):
  ok.append([name,'PASS' if expr else 'FAIL',str(detail)])
 for k,w in json.load(open('offline.json')).items():check('offline_'+k,w)
 check('independent_apple_SEC',len(d[d.pilot_row.eq(-1)])==6 and d[(d.field=='ni')&d.event.ne('void')].usd_m.tolist()==[1335,1328])
 check('raw_feature_freeze',max(json.load(open('f0_error.json')).values())==0)
 check('score_target_freeze',max(json.load(open('fit_error.json')).values())<1e-12)
 check('time_alignment',a.F1.ge(a.avail).all() and a.F2.ge(a.F1).all() and a.F3.ge(a.F2).all())
 check('actual_formation_clock',x.loc[x.train,'realized'].max()==pd.Timestamp('2007-01-03') and x.loc[x.train,'t'].nunique()==65)
 check('dual_missing',tuple(pd.read_csv('key_counts.csv').query('stage=="training" and group=="total"')[['keys','missing_both']].iloc[0])==(14702,14689))
 check('actual_apple_invalid',v.query('pilot_row==-1 and train and status=="void"').row.nunique()==4)
 check('no_late_B',(v.available.isna()|v.available.le(v.t)).all())
 check('53week_boundary',nextday('2006-09-30')==pd.Timestamp('2006-10-02') and (pd.Timestamp('2006-09-30')-pd.Timestamp('2005-09-24')).days==371)
 check('governance_filing','refiling Part III' in plain(next(Path('cache').glob('0001193125-11-118230_*'))) and not d.accession.eq('0001193125-11-118230').any())
 check('unrelated_402','September 26, 2008' in plain(next(Path('cache').glob('0000950134-09-001911_*'))) and not d.accession.eq('0000950134-09-001911').any())
 # Full cross-section end-to-end prefix tests on Apple. Change or append only post-cutoff amounts.
 b=pd.read_parquet('reports.parquet')
 sample=x[x.t.isin(pd.to_datetime(['2006-06-30','2006-09-29','2007-01-31','2007-04-30']))].reset_index(drop=True)
 yy=sample[['rid','lag']]
 def prefix(events):
  def patch(x,y,m,l):
   for j in y.index[y.rid.eq(2308)|y.lag.eq(2308)]:
    val=visible(events,'2005-09-24',x.t[j])
    (m if y.rid[j]==2308 else l).at[j,'at']=np.float32(val if val is not None else np.nan)
  return compute(sample,b,yy,patch)
 E=[('2005-12-01','original',11551,1e6),('2006-08-04','void',None,1),('2006-12-29','restate',11516,1e6)]
 orig=prefix(E)
 for typ,ev in [('append',E+[('2007-06-01','restate',998,1e6)]),('mutate',E[:2]+[('2006-12-29','restate',9000,1e6)]),('truncate',E[:2])]:
  pr=prefix(ev)
  cut=sample.t.lt('2006-12-29') if typ!='append' else sample.t.notna()
  check('feature_prefix_'+typ,all(l.loc[cut].equals(r.loc[cut]) for l,r in zip(orig,pr)))
  if typ=='mutate':check('lag_denominator_effect',not orig[0].loc[yy.lag.eq(2308),'ag'].equals(pr[0].loc[yy.lag.eq(2308),'ag']))
 z=sample.iloc[[0,1]].copy().reset_index(drop=True)
 multi=pd.DataFrame({'rid':[2308,2308],'lag':[2307,2307]})
 check('share_classes',compute(z,b,multi)[0].ag.nunique()==1 and z.permno.nunique()==2 and compute(z,b,multi)[0].bm.nunique()==2)
 f0=pd.read_parquet('sel6.parquet')
 for n,gate in [('6','avail'),('9','trade9'),('12','trade12'),('F1','F1'),('F2','F2'),('F3','F3')]:
  y=pd.read_parquet('sel'+n+'.parquet')
  t=x.t
  check('live_'+n,((y.rid.eq(0)|(y.rid.map(a[gate]).le(t)&(t-y.rid.map(a.datadate)).dt.days.le(549)))&(y.lag.eq(0)|(y.lag.map(a[gate]).le(t)&y.rid.map(a.fyear).sub(y.lag.map(a.fyear)).eq(1)))).all())
  zz=pd.read_parquet('z'+n+'.parquet',columns=['row','ret'])
  check('label_'+n,zz.ret.reset_index(drop=True).equals(x.ret.loc[zz.row].reset_index(drop=True)))
  if n in ['F1','F2','F3']:
   a['selected_'+n]=a.index.isin(set(y.rid)|set(y.lag))
 early=pd.read_csv('early.csv',dtype={'CIK':str})
 for _,r in early.drop_duplicates('old').iterrows():
  path=Path('cache',r.ACC_NUM+'-index.htm')
  s=plain(path)
  dt,at,period=re.search(r'Filing Date (\S+) Accepted (.{19}) Documents \d+ Period of Report (\S+)',s).groups()
  check(r.ACC_NUM,period==r.period and r.filing==dt and r.CIK in s)
  a.loc[r.old,'accepted_ET']=at;a.loc[r.old,'index_sha256']=sha(path)
 check('83_decisions',len(early)==83 and early.old.nunique()==18)
 for role,mask in [('train',x.train),('form',x.form),('main',x.main),('held',x.held_close.eq(True).fillna(False)),('all_support',x.median_support)]:
  a[role]=a.index.isin(set(x.rid[mask&x.direct])|set(x.lag[mask&x.lag_direct]))
 a['source']='LM 10X + SEC name index'
 a.loc[a.index==2308,'source']='EDGAR 10-K + LM + CRSP'
 a.loc[a.index==2308,'accepted_ET']='2005-11-30 21:22:48'
 a.loc[a.index==2308,'index_sha256']=sha(Path('cache/0001104659-05-058421-index.htm'))
 a.loc[a.index.isin(early.old),'source']='EDGAR filing index + LM + CRSP'
 a['gate_used']=np.where(a.eligible,'filing + frozen','frozen only')
 save(a.reset_index(),'D04_FILING_LINKS')
 # Trace field sets for each candidate, including all original median contributors and fallback panels.
 yset=a.filter(regex='^selected_').any(axis=1)
 current=set();prior=set()
 for n in ['6','9','12','F1','F2','F3']:
  q=pd.read_parquet('sel'+n+'.parquet',columns=['rid','lag'])
  current.update(q.rid);prior.update(q.lag)
 pend=a.loc[yset,['gvkey','datadate','conm','candidate_cik','grade','train','form','main','held','pilot','eligible']].copy()
 pend['field_set']=['|'.join(sorted((set(fields) if i in current else set())|(set(lag) if i in prior else set()))) for i in pend.index]
 pend['time_gap']=np.where(pend.eligible,'verify first actual statement / earlier releases','dated issuer + exact fiscal end + original accession')
 pend['amount_gap']='original + subsequent comparable statements + invalidation history'
 pend['verified_fields']=pend.index.map(d.groupby('rid').field.agg(lambda v:'|'.join(sorted(set(v)))))
 pend['vendor_gap']='no historical ingestion record'
 pend['priority']=np.select([pend.pilot,pend.index.isin(early.old),pend.train,pend.form],[1,2,3,4],5)
 pend.sort_values(['priority','gvkey','datadate']).to_csv('D04_PENDING.csv')
 p=pd.read_csv('pilot.csv',dtype={'gvkey':str})
 res=p.copy()
 for k in ['A','first_verified','C']:
  g=d[d.event.eq(k)].set_index('rid')
  g=g[g.pilot_row>=0]
  for col in ['usd_m','accession','filing','within_printed_interval']:res[k+'_'+col]=res.rid.map(g[col])
 res['D']=res.rid.map(pd.read_parquet(clean,columns=key+['at']).merge(b[['rid']+key],on=key).set_index('rid')['at'])
 res['paired']=res.A_usd_m.notna()&res.C_usd_m.notna()&~res.index.isin([19])
 res['changed']=res.paired&res.A_usd_m.ne(res.C_usd_m)
 res['reason']=res.index.map({0:'next annual primary references other document',1:'original graphics, first verified second amendment',6:'spin and Oct to Dec switch',7:'no proven historical CIK',14:'no next comparable in stream',19:'issuer statements, consolidated perimeter unverified',20:'no next comparable in stream',24:'no original annual in submissions window',4:'securities lending gross presentation',17:'modified retrospective SFAS 123R',21:'reclassification note, cause open',27:'two successive comparative presentations, scope open',37:'debt issuance cost presentation plausible, cause open',2:'precision or processing unresolved',26:'precision or processing unresolved'})
 res.to_csv('pilot_result.csv',index=False)
 print(res.groupby('stratum').agg(n=('rid','size'),paired=('paired','sum'),changed=('changed','sum')))
 check('sample_fixed',sha('pilot.csv')=='267947d963becb6d91037549bd97ec6930612e01afc102cc865b6a02753406a2')
 check('source_integrity',all(sha(i.evidence_file)==i.sha256 for i in d.itertuples()))
 check('ND_sha256',sha('nd.part')=='a3e847b450a2842fd7ee4e1f24025256f68721d32052879d51cb5e1bdd92878f')
 check('ND_md5',hashlib.file_digest(open('nd.part','rb'),'md5').hexdigest()=='6caab6209d5794d62eb6cee54a7ed155')
 expected=json.load(open(P/'REFINE02_FREEZE_MANIFEST.json'))['outputs']
 for file in [inv,risk]:check('refine02_'+file.name,sha(file)==expected['artifacts/'+file.name])
 check('input_guard',locks()==json.load(open('before.json')))
 check('security_guard',sha(json.load(open('security.json'))['path'])==json.load(open('security.json'))['sha256'])
 q=pq.ParquetFile('D04_DEPENDENCY.parquet')
 check('long_rows',q.metadata.num_rows==len(x)*sum(len(g.split()) for g in dep.values()),q.metadata.num_rows)
 check('all_facts',len(d[d.event=='comparison'])==15)
 check('no_forward_dates',not v.query('status=="void"').B.notna().any())
 # The exact same raw comparison uses doubles, not Decimal-vs-binary operator equality.
 a1=pd.read_parquet(rawfile,columns=key+fields)
 a1.datadate=pd.to_datetime(a1.datadate).astype('datetime64[ns]');a1.gvkey=a1.gvkey.astype(str).str.zfill(6)
 a1[fields]=a1[fields].astype('float64')
 q=pd.read_parquet(clean,columns=key+fields).merge(a1.drop_duplicates(key,keep=False),on=key,suffixes=('','_raw')).merge(b[['rid']+key],on=key)
 dif=[]
 for col in fields:
  pair=q.loc[~(q[col].eq(q[col+'_raw'])|(q[col].isna()&q[col+'_raw'].isna())),key+['rid',col,col+'_raw']].copy()
  pair.columns=key+['rid','clean','raw'];pair['field']=col;dif.append(pair)
 pd.concat(dif).join(a[['train','form']],on='rid').to_csv('raw_clean_differences.csv',index=False)
 r=pd.read_csv('physical.csv')
 v0=pd.read_csv(T/'DATA_VALIDATION.csv').query('scope=="raw_physical_rows"')
 check('raw_reread',np.array_equal(r.to_numpy(),v0[['year','rows','pdate_valid','fdate_valid','neither_valid']].to_numpy()))
 pd.DataFrame(ok,columns=['test','result','detail']).to_csv('D04_TESTS.csv',index=False)
 print([i for i in ok if i[1]=='FAIL'],len(ok))
if __name__=='__main__':test()
