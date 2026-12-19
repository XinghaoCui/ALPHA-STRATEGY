"""Offline independent aggregate verification. Python >=3.10, numpy, pandas. Read only."""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
assert __debug__
B=Path(__file__).resolve().parent;D=B/'results'
def read(n):return pd.read_csv(D/(n+'.csv'))
def verify():
 if (B/'SHA256SUMS').is_file():
  for entry in (B/'SHA256SUMS').read_text('utf8').splitlines():
   want,key=entry.split('  ',1);path=(B/key).resolve()
   assert path.is_relative_to(B) and path.is_file()
   h=hashlib.sha256()
   with path.open('rb') as f:
    while b:=f.read(1<<20):h.update(b)
   assert want==h.hexdigest(),key
  print('Manifest verified')
 m=read('metrics').set_index('key');r=read('returns');g=read('gates');rf=r.rf
 ref=read('reference');np.testing.assert_allclose(ref.cash+ref.long-ref.short+ref.market,1)
 np.testing.assert_allclose(ref.cash,ref.free+ref.restricted)
 np.testing.assert_allclose(ref.long+ref.short+ref.market+abs(ref.future),ref.gross)
 assert ref.loan.max()==0
 print('Reference gross, free cash',ref.gross.mean(),ref.free.mean())
 x=r[m.index].values;ex=x-rf.values[:,None]
 for obs,name in [((1+x).prod(0)**(12/len(x))-1,'cagr'),(12*x.mean(0),'net'),(np.sqrt(12)*ex.mean(0)/ex.std(0,ddof=1),'sharpe')]:
  np.testing.assert_allclose(obs,m[name],rtol=0,atol=2e-11)
 print('Series, months, strict passes',x.shape[1],len(x),m.strict.sum())
 assert m.strict.sum()==0 and len(m)==269
 months=read('months')
 for key,z in months.groupby('key'):
  q=m.loc[key]
  np.testing.assert_allclose(z.close/z.open-1,r[key],atol=1e-12)
  np.testing.assert_allclose([z['fill'].sum()/z.demand.sum(),(z['fill']/z.demand).min(),z.exit5.min()],[q.fill,q.minFill,q.exit5],atol=1e-11)
  assert ((z.recall-z.deliver)>1e-6).sum()==q.recall
  assert bool(q.strict)==bool(q.screen and q.preGap==0 and q.exit5>=.99 and not q.recall)
 f=read('regressors');assert r.month.equals(f.month)
 for model,cols in [('FF6',f.columns[1:7]),('A5R',f.filter(regex='^A5R_').columns),('B5R',f.filter(regex='^B5R_').columns)]:
  design=np.c_[np.ones(len(f)),f[cols].values]
  beta=np.linalg.lstsq(design,ex,rcond=None)[0]
  coef=read('alpha').query('model==@model and lag==5').set_index('key').loc[m.index]
  np.testing.assert_allclose(beta[0]*12,coef.alpha,atol=1e-11)
  resid=ex-design@beta;psi=resid*np.linalg.pinv(design)[0,:,None]
  lag=np.abs(np.arange(len(f))[:,None]-np.arange(len(f)))
  se=12*np.sqrt((psi*(np.maximum(0,1-lag/6)@psi)).sum(0))
  np.testing.assert_allclose(se,coef.se,atol=1e-10)
 print('Annual intercepts and HAC(5) verified for all accounts')
 z=read('paired')
 idx=(np.random.default_rng(1219).integers(0,130,(4000,22,1))+np.arange(6))%130
 index=idx.reshape(4000,-1)[:,:130]
 for a,b in [('A100_L1.5_H5','A100_L1_H5'),('ewma100','matched_ewma100'),('P5_A50_L1.25_H5','P5_A50_L1_H5')]:
  v=lambda k:np.expm1(12*np.log1p(r[k].values[index]).mean(1))
  bounds=np.quantile(v(a)-v(b),[.025,.975])
  y=z.query('key==@a and base==@b and metric=="growth"').iloc[0]
  np.testing.assert_allclose(bounds,[y.lo,y.hi],atol=1e-10)
  print(a,b,round((m.loc[a].cagr-m.loc[b].cagr)*1e4,3),'bp',np.round(bounds*1e4,3))
 for path in D.glob('*_daily.csv'):
  k=path.stem[:-6];d=pd.read_csv(path);v=d.cash+d.long-d.short+d.market+d.recv-d.due
  np.testing.assert_allclose(v,d.nav,rtol=2e-12)
  np.testing.assert_allclose(d.nav/d.open-1,(d.stock+d.mkt+d.hedge+d.move+d.interest-d[['fees','impact','borrow','retired','financing','rebate','roll','proxyFee','futuresFee']].sum(axis=1))/d.open,atol=1e-11)
  a=d[d.day==1]
  for h,dl,ds in [(.15,-.05,.15),(.35,0,0),(.35,-.05,.15)]:
   left=a.cash+a.future*dl+(1-h)*(1+dl)*a.long-(1+h)*((1+ds)*a.short+a.locked)-.10*abs(a.future*(1+dl))
   calls=int((np.minimum(left-a.lag,left+a.locked-a.due)<0).sum())
   val=read('shock_grid').query('key==@k and day==1 and longShock==@dl and margin==@h').calls.item()
   assert calls==val
   if k=='A100_L2_H5':print('Shock',h,dl,ds,calls)
 y=read('valid_recall');print('Hardest valid-volume recall failures')
 print(y.assign(miss=y.required-y.delivered>1e-6,extended=y.required-y.extra2>1e-6).groupby('key')[['miss','extended']].sum())
 print('PASS | aggregate replication only')
if __name__=='__main__':verify()

