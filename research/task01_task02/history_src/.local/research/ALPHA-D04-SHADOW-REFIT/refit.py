from common import *
from ipca import InstrumentedPCA
use(S/'ipca_portfolio.py',{'clean_D','D_FLOOR','fm_ols_b','tangency_ls'},globals())
use(S/'ipca_kselect.py',{'fit_ipca','d_to_master'},globals())
use(S/'ipca_full.py',{'covf_stable','COND_THRESH','RIDGE'},globals())
frozen=dict(np.load(U/'K9_FIT.npz'))
names=frozen['names'].tolist()
assert names==list(pd.read_csv(S/'results/ipca_full_gamma_20100101.csv',index_col=0).index)
def panel(tag):
 if tag=='S0':return pd.read_parquet(U/'OLS18_FEATURES.parquet')
 if tag in ('S0R','S1'):return pd.read_parquet(O/('z6.parquet' if tag=='S0R' else 'zF1.parquet')).drop(columns='row')
 return pd.read_parquet(tag+'/panel.parquet').drop(columns='row')
def trainset(z):
 # DATA01 realization calendar, computed from source trading dates
 use(S/'walkforward_protocol.py',{'next_execution_dates','return_realization_dates'},globals())
 days=pd.DatetimeIndex(np.load(V/'private2/keys.npz')['days'])
 month=days[~days.to_period('M').duplicated(keep='last')]
 end=month[month>='2007'][0]
 available=return_realization_dates(month,days,1)
 tr=z[(z.t<'2007')&z.t.map(available).le(end)].dropna(subset=['ret']).sort_values(['t','permno']).reset_index(drop=True)
 assert (len(tr),tr.t.nunique(),str(tr.t.map(available).max().date()),str(end.date()))==(183127,65,'2007-01-03','2007-01-31')
 return tr
def estimate(tr):
 master=np.sort(tr.permno.unique());b=fm_ols_b(tr,names)
 conv={}
 def watch(frame,event,arg):
  if event=='return' and frame.f_code.co_filename.endswith('ipca.py') and 'tol_current' in frame.f_locals:
   conv.update(iterations=int(frame.f_locals['iter']),last_update=float(frame.f_locals['tol_current']))
 sys.setprofile(watch)
 try:model,gamma,lam,cov,residual=fit_ipca(tr,names,9,100)
 finally:sys.setprofile(None)
 conv.update(tolerance=model.iter_tol,max_iter=model.max_iter,converged=bool(conv['last_update']<=model.iter_tol))
 d=d_to_master(residual,np.r_[master,-1],{p:i for i,p in enumerate(master)})
 cov,ridge=covf_stable(cov,9)
 params=dict(ols=b,gamma=gamma,cov=cov,diagonal=d[:-1],master=master,names=np.asarray(names),fallback=d[-1],factors=model.get_factors()[1],lam=lam)
 conv.update(ridge=bool(ridge),fallback=float(d[-1]),securities=len(master),n=len(tr),months=tr.t.nunique(),cov_condition=np.linalg.cond(cov))
 return params,conv
def forecast(z,f):
 out=[]
 for t,g in z[z.t.between('2010','2025-10-31')].groupby('t'):
  X=g[names].to_numpy(float);beta=X@f['gamma'];mu=X@f['ols']
  pos=pd.Index(f['master']).get_indexer(g.permno)
  risk=np.where(pos>=0,f['diagonal'][pos],f['fallback'])
  w=tangency_ls(mu,beta,f['cov'],risk)
  o=g[['t','permno']].copy();o['score']=mu;o['weight']=w;o['risk']=risk
  o[['b'+str(i) for i in range(9)]]=beta
  out.append(o)
 return pd.concat(out,ignore_index=True)
def execute(tag):
 if ready(tag):log('reuse',tag);return
 dest=Path(tag);dest.mkdir(exist_ok=True)
 z=panel(tag);tr=trainset(z)
 if tag=='S0':
  pd.testing.assert_frame_equal(z,panel('S0R'),check_exact=True)
  f=frozen;info={'source':'DATA01 frozen, no fit'}
 else:
  assert ready('S0')
  if tag!='S0R':assert ready('inputs') and ready('S0R')
  src=trainset(panel('S0'))
  pd.testing.assert_frame_equal(tr[['t','permno','ret']],src[['t','permno','ret']],check_exact=True)
  log(tag,'start fit')
  f,info=estimate(tr)
  assert np.array_equal(f['master'],frozen['master'])
  np.savez(dest/'parameters.npz',**f)
 q=forecast(z,f)
 if tag=='S0':
  w=pd.read_parquet(U/'K9_REBUILT_TARGETS.parquet')
  sc=pd.read_parquet(U/'K9_SCORES.parquet').dropna(subset=['score_new'])
  check=w.merge(sc,on=['date','permno'],validate='1:1').rename(columns={'date':'t'})
  gg=q.merge(check,on=['t','permno'],suffixes=('','_f'),validate='1:1')
  assert len(q)==len(w)==len(sc)==len(gg)==501859
  info.update(score_max=float((gg.score-gg.score_new).abs().max()),target_max=float((gg.weight-gg.weight_f).abs().max()))
  assert max(info['score_max'],info['target_max'])<=1e-12
 else:
  r=pd.read_parquet('S0/pred.parquet')
  assert q[['t','permno']].equals(r[['t','permno']])
  info.update(score_max_vs_S0=(q.score-r.score).abs().max(),target_max_vs_S0=(q.weight-r.weight).abs().max())
  if tag=='S0R':
   info['max_errors']={k:float(np.max(np.abs(f[k]-frozen[k]))) for k in ['gamma','ols','cov','diagonal','fallback']}
   dump(dest/'fit.json',info)
   assert max(info['score_max_vs_S0'],info['target_max_vs_S0'])<=1e-12,info
 if tag in ('S1','S2','S3'):save(forecast(z,frozen),dest/'fixed.parquet')
 save(q,dest/'pred.parquet');dump(dest/'fit.json',info)
 mark(tag,list(dest.glob('*.*')));log(tag,info)
if __name__=='__main__':
 for tag in sys.argv[1:]:execute(tag)
