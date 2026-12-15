from local import *
import re,collections
from functools import lru_cache
secfile=D/'Raw/compustat/crsp_secinfo.parquet'
@lru_cache(None)
def norm(s):
 s=str(s).upper().split(';')[0].replace('&','AND')
 s=re.sub(r'[/\\][A-Z]{2}[/\\]?$','',s)
 s=re.sub(r'[^A-Z0-9]','',s)
 return s.replace('INCORPORATED','INC').replace('CORPORATION','CORP').replace('COMPANY','CO')
def process():
 p=Path('nd.part')
 assert p.stat().st_size==196768524
 parts=[];counts=[];seen=set();dup=0;rows=0
 for g in pd.read_csv(p,usecols=list(range(6)),dtype=str,encoding='latin1',chunksize=80000):
  rows+=len(g)
  g['filing']=pd.to_datetime(g.FILING_DATE,format='%Y%m%d',errors='coerce')
  g['period']=pd.to_datetime(g.CPR,format='%Y%m%d',errors='coerce')
  counts.append([len(g),g.filing.min(),g.filing.max(),g.filing.isna().sum(),g.period.isna().sum(),g.CIK.isna().sum(),g.CoName.isna().sum(),g.ACC_NUM.isna().sum(),g.FORM_TYPE.isna().sum()])
  seen.update(g.ACC_NUM)
  parts.append(g.loc[g.FORM_TYPE.str.contains('10.?K|20-F|40-F',na=False)&g.filing.ge('1999')].copy())
 a=pd.concat(parts,ignore_index=True)
 c=pd.DataFrame(counts,columns='rows first last filing_na period_na cik_na name_na acc_na form_na'.split())
 stats={k:int(c[k].sum()) for k in c.columns if k not in ['first','last']}
 stats.update(first=str(c['first'].min()),last=str(c['last'].max()),duplicate_accession=rows-len(seen),sha256=sha(p),annual_subset=len(a),duplicate_annual_cik_acc=int(a.duplicated(['CIK','ACC_NUM']).sum()))
 print(stats,flush=True);dump(stats,'nd_quality.json')
 a=a.drop_duplicates()
 a.CIK=a.CIK.str.zfill(10)
 a['norm']=a.CoName.map(norm)
 a['original']=a.FORM_TYPE.isin('10-K 10-K405 10-KSB 10KSB 10KSB40 10KSB405 10-KSB40'.split())
 save(a,'annual_idx')
def match():
 a=pd.read_parquet('annual_idx.parquet')
 h=sha(secfile)
 b=pd.read_parquet('reports.parquet')
 m=pd.read_parquet('mapped.parquet')
 s=pd.read_parquet(secfile,columns='permno securitynm secinfostartdt secinfoenddt cusip siccd'.split())
 for col in ['secinfostartdt','secinfoenddt']:s[col]=pd.to_datetime(s[col]).astype('datetime64[ns]')
 v=m.merge(s,on='permno')
 v=v[(v.secinfostartdt<=v.datadate)&(v.secinfoenddt>=v.datadate)].drop_duplicates(['rid','permno','securitynm','cusip'])
 v['norm']=v.securitynm.map(norm)
 v=v.merge(b[['rid','cusip']].rename(columns={'cusip':'clean_cusip'}))
 v['cusip_check']=v.cusip.eq(v.clean_cusip.str[:8])
 save(v,'identity')
 look=collections.defaultdict(set)
 for line in Path('cache/cik-lookup-data.txt').read_text(encoding='latin1').splitlines():
  try:name,cik,_=line.rsplit(':',2)
  except ValueError:continue
  if cik.isdigit():look[norm(name)].add(cik.zfill(10))
 f=a[a.original&a.period.notna()&a.period.lt(a.filing)]
 q=v.merge(f,left_on=['norm','datadate'],right_on=['norm','period'])
 q['lookup']=[c in look[n] for n,c in zip(q.norm,q.CIK)]
 q['aliases']=q.norm.map(lambda n:len(look[n]))
 q['conflict']=q.groupby('rid').ACC_NUM.transform('nunique').gt(1)|q.groupby('rid').CIK.transform('nunique').gt(1)|q.groupby('ACC_NUM').gvkey.transform('nunique').gt(1)
 q['eligible']=~q.conflict&q.lookup&q.cusip_check&q.norm.str.len().ge(5)&q.aliases.eq(1)
 save(q,'matched')
 c=b[['rid','gvkey','datadate','conm']].copy()
 c['norm']=c.conm.map(norm)
 c['candidate_cik']=c.norm.map(lambda n:'|'.join(sorted(look[n])))
 cand=c.merge(f,on='norm')
 cand=cand.loc[(cand.datadate-cand.period).abs().dt.days.le(10)]
 save(cand,'candidates')
 c=c.merge(q.sort_values('eligible').drop_duplicates('rid',keep='last')[['rid','CIK','ACC_NUM','FORM_TYPE','CoName','period','filing','securitynm','permno','eligible','conflict','cusip_check','lookup','aliases']],how='left')
 c['grade']=np.select([c.eligible.eq(True),c.conflict.eq(True),c.ACC_NUM.notna(),c.rid.isin(cand.rid)],['dated_name_CUSIP_CIK_exact_CPR','conflict','weak','candidate'],'unmatched')
 print(c.grade.value_counts());save(c,'links')
 dump({'path':str(secfile),'sha256':h},'security.json')
 o=pd.read_csv('pilot.csv')[['rid','conm','datadate']].merge(c.drop(columns=['conm','datadate']),on='rid')
 o.to_csv('pilot_links.csv',index=False)
 print(o[['conm','candidate_cik','CIK','grade']].to_string(index=False))
if __name__=='__main__':process();match()
