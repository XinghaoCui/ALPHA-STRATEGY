from pathlib import Path
import os,sys,ast,hashlib,json
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[v]='1'
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent
os.chdir(H)
R=next(p for p in H.parents if p.name=='research' and p.parent.name=='.local')
W=R.parents[1]
A=R/'ALPHA-DATA-01'
P=R/'ALPHA-DATA-LEDGER-REFINE-PHASE2'
T=R/'ALPHA-DATA-LEDGER-REFINE'
G=W/'.local/audit/GLOBAL-AUDIT-03/k9'
S=W.parent/'ALPHA-STRATEGY-LATEST'
D=Path(__import__("os").environ["ALPHA_DATA"])
C=D/'_legacy/V1/Compustat'
U=A/'artifacts'
rawfile=D/'Raw/compustat/comp_funda.parquet'
clean=C/'clean/comp_funda.parquet'
cal=W/'.local/V10-20261212-01/private2/keys.npz'
inv=P/'artifacts/REFINE02_V10_ACCOUNT_INVENTORY.parquet'
risk=P/'artifacts/OWN_RISK_W5.csv'
paths=[A/'VERSION_MANIFEST.json',A/'annual_k9.py',A/'run_data01.py',A/'DATA01_ANNUAL_CONSUMPTION.csv',T/'DATA_VALIDATION.csv',T/'RAW_DATA_INVENTORY.csv',P/'REFINE02_FREEZE_MANIFEST.json',R/'ALPHA-LEDGER-02/K9_MARGINAL_REPORT_CN.md',cal,inv,risk,rawfile,clean,C/'link.parquet',G/'raw.parquet',G/'equity.parquet']+[S/(i+'.py') for i in ('characteristics','data_loader','walkforward_protocol','ipca_portfolio')]+[U/i for i in ('K9_FIT.npz','OLS18_FEATURES.parquet','K9_REBUILT_TARGETS.parquet','K9_SCORES.parquet','K9_TESTS.json','ANNUAL_CLOCK.json')]
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def locks():
 sig={str(p):sha(p) for p in paths}
 verified=[]
 for p in [paths[0],paths[6]]:
  doc=p.read_text(encoding='utf-8-sig')
  for k,v in sig.items():
   if json.dumps(k) in doc:
    import re
    matches=re.findall(re.escape(json.dumps(k))+r'\s*:\s*"([a-f0-9]{64})"',doc)
    if matches:assert set(matches)=={v},k;verified.append(k)
 return dict(inputs=sig,verified=sorted(set(verified)))
def save(df,name):
 p=Path(name+'.parquet')
 tmp=p.with_suffix('.tmp')
 df.to_parquet(tmp,index=False,compression='zstd')
 tmp.replace(p)
def dump(d,name):
 Path(name).write_text(json.dumps(d,ensure_ascii=False,indent=2,default=str),encoding='utf8')
def extract(path,functions):
 for f in ast.parse(path.read_text(encoding='utf-8-sig')).body:
  if isinstance(f,ast.FunctionDef) and f.name in functions:
   exec(compile(ast.Module([f],[]),str(path),'exec'),globals())
extract(A/'annual_k9.py',['reports_with_clock','mapped_reports'])
extract(S/'characteristics.py',['standardize'])
extract(S/'ipca_portfolio.py',['tangency_ls'])
extract(S/'walkforward_protocol.py',['next_execution_dates','return_realization_dates'])
fields='ceq seq at sale cogs ni oancf lt pstk txditc ib capx xrd act che lct txp dlc dp csho ajex'.split()
lag='at ceq act che lct dlc txp csho ajex'.split()
key=['gvkey','datadate']
ix=['t','permno']
fit=dict(np.load(U/'K9_FIT.npz'))
names=fit['names'].tolist()
fund=names[3:]
days=pd.DatetimeIndex(np.load(cal)['days'])
month=days[~days.to_period('M').duplicated(keep='last')]
settle=return_realization_dates(month,days,1)
def align(s):
 j=days.searchsorted(s)
 return pd.Series(days.take(np.minimum(j,len(days)-1)),index=s.index).where(j<len(days))
def prep():
 h=locks()
 if Path('before.json').exists():assert h==json.load(open('before.json'))
 else:dump(h,'before.json')
 print('verified',len(h['verified']),flush=True)
 a=pd.read_parquet(rawfile,columns=key+['pdate','fdate','curcd']+fields)
 a[fields]=a[fields].astype(float)
 a.gvkey=a.gvkey.astype(str).str.zfill(6)
 for c in ['datadate','pdate','fdate']:a[c]=pd.to_datetime(a[c]).astype('datetime64[ns]')
 a['p']=a.pdate.ge(a.datadate);a['f']=a.fdate.ge(a.datadate);a['neither']=~(a.p|a.f)
 a.groupby(a.datadate.dt.year).agg(rows=('gvkey','size'),pdate_valid=('p','sum'),fdate_valid=('f','sum'),neither_valid=('neither','sum')).to_csv('physical.csv')
 b=pd.read_parquet(clean,columns=key+['fyear','conm','cusip','fyr','fic']+fields)
 b.datadate=pd.to_datetime(b.datadate).astype('datetime64[ns]')
 b.gvkey=b.gvkey.astype(str).str.zfill(6)
 m=b.merge(a[key+fields+['curcd']].drop_duplicates(key,keep=False),how='left',on=key,suffixes=('','_raw'),indicator=True)
 pd.DataFrame([dict(field=c,paired=int(m._merge.eq('both').sum()),different=int((m._merge.eq('both')&~(m[c].eq(m[c+'_raw'])|(m[c].isna()&m[c+'_raw'].isna()))).sum())) for c in fields]).to_csv('raw_clean.csv',index=False)
 b[fields]=b[fields].astype('float32')
 b,stats=reports_with_clock(b,a[key+['pdate','fdate']])
 assert stats==json.load(open(U/'ANNUAL_CLOCK.json'))
 b=b.merge(m[key+['curcd']],on=key,how='left',validate='1:1')
 b=b.join(a.groupby(key).size().rename('raw_rows'),on=key)
 b['rid']=b.index+1;b['prev']=b.groupby('gvkey').rid.shift().fillna(0).astype(int)
 b['missing_both']=b.pdate.isna()&b.fdate.isna()
 for n in (6,9,12):
  b['gate'+str(n)]=pd.concat([b.datadate+pd.DateOffset(months=n),b.pdate,b.fdate],axis=1).max(axis=1)+pd.Timedelta(days=1)
  b['trade'+str(n)]=align(b['gate'+str(n)])
 assert b.gate6.equals(b.avail)
 save(b,'reports')
 links=pd.read_parquet(C/'link.parquet')
 mapped=mapped_reports(b[['rid']+key],links)
 save(mapped,'mapped')
 x=pd.read_parquet(G/'raw.parquet',columns=ix+['ret']+names[:3])
 e=pd.read_parquet(G/'equity.parquet').rename(columns={'date':'t'})
 x=x.merge(e,on=ix,how='left',validate='1:1',indicator=True)
 x['market']=x.pop('_merge').eq('both')
 x['row']=x.index
 x['realized']=x.t.map(settle)
 x['stage']=np.select([(x.t<'2007')&x.realized.le('2007-01-31'),x.t.between('2010','2025-10-31')],['TRAIN','FORM'],'PANEL')
 save(x,'base')
def choose(x,b,col):
 m=pd.read_parquet('mapped.parquet').join(b.set_index('rid')[[col,'prev','consecutive']],on='rid')
 m['lag_gate']=m.prev.map(b.set_index('rid')[col])
 out=[]
 for t,g in x.groupby('t',sort=False):
  v=m.loc[(m[col]<=t)&(m.linkenddt.isna()|(m.linkenddt>=t))&(m.datadate>=t-pd.Timedelta(days=549))&m.permno.isin(g.loc[g.market,'permno'])].copy()
  multi=v.groupby('permno').gvkey.transform('nunique').gt(1)
  v=v.loc[~multi].sort_values('datadate').drop_duplicates('permno',keep='last')
  v['lag']=v.prev.where(v.consecutive&v.lag_gate.le(t),0)
  out.append(g[['row','permno']].merge(v[['permno','rid','lag','linkdt','linkenddt']],how='left',on='permno'))
 y=pd.concat(out).set_index('row').reindex(x.row)
 y[['rid','lag']]=y[['rid','lag']].fillna(0).astype(int)
 return y
def compute(x,b,y,patch=None):
 z=b.set_index('rid')
 m=z[fields].reindex(y.rid).reset_index(drop=True)
 l=z[lag].reindex(y.lag).reset_index(drop=True)
 if patch:patch(x,y,m,l)
 m['ME']=x.ME
 for c in lag:m[c+'_lag']=l[c]
 m['shares']=m.csho*m.ajex;m['shares_lag']=l.csho*l.ajex
 m['seq']=m.seq-m.pstk.fillna(0);m['pstk']=0
 src=(S/'characteristics.py').read_text(encoding='utf8').splitlines()
 env=dict(m=m,np=np)
 import textwrap
 for i,j in [(84,95),(136,156)]:
  exec(textwrap.dedent('\n'.join(src[i-1:j])),env)
 q=x[ix+['ret']+names[:3]].join(m[fund])
 raw=q[fund].copy()
 for c in fund:q[c]=q[c].fillna(q.groupby('t')[c].transform('median'))
 ok=q[names].notna().all(axis=1)
 z=standardize(q.loc[ok].reset_index(drop=True),names)
 z.index=q.index[ok]
 return raw,z
def calc(n):
 x=pd.read_parquet('base.parquet');b=pd.read_parquet('reports.parquet')
 y=choose(x,b,'gate'+str(n))
 print(n,'selected',flush=True)
 raw,z=compute(x,b,y)
 if n==6:
  v=pd.read_parquet(U/'OLS18_FEATURES.parquet')
  assert z[ix].reset_index(drop=True).equals(v[ix]),(len(z),len(v))
  err=(z[names+['ret']].reset_index(drop=True)-v[names+['ret']]).abs().max()
  print(err,flush=True)
  assert err.max()<1e-12 and z.ret.isna().reset_index(drop=True).equals(v.ret.isna())
  dump(err.to_dict(),'f0_error.json')
  z.index.name='row'
 save(y.reset_index(),'sel'+str(n));save(raw,'raw'+str(n));save(z.rename_axis('row').reset_index(),'z'+str(n))
if __name__=='__main__':
 for op in sys.argv[1:]:
  if op=='prep':prep()
  else:calc(int(op))
