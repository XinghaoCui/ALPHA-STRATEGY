from common import *
from refit import names,trainset,panel,frozen
from scipy.linalg import subspace_angles
paths=['S0','S0R','S1','S2','S3']
pairs=[('S0','S0R'),('S0R','S1'),('S1','S2'),('S0R','S2'),('S2','S3')]
def params(tag):return frozen if tag=='S0' else dict(np.load(tag+'/parameters.npz'))
def compare():
 if ready('compare'):return
 assert all(ready(k) for k in paths)
 fitrows=[];ols=[];monthly=[];valid=[];trainrisk={};validation={};monthly_b=[]
 for tag in paths:
  z=panel(tag);tr=trainset(z);f=params(tag)
  g=f['gamma'];co=g@f['cov']@g.T
  X=tr[names].values
  trainrisk[tag]=np.einsum('ij,jk,ik->i',X,co,X,optimize=True)
  val=z[z.t.between('2007-01-01','2009-11-30')]
  assert val.t.nunique()==35
  validation[tag]=val[['t','permno']].assign(mu=val[names].values@f['ols'])
  for dt,h in tr.groupby('t'):
   b=np.linalg.lstsq(np.column_stack([np.ones(len(h)),h[names].values]),h.ret.values,rcond=None)[0][1:] if tag!='S0' else None
   if b is not None:monthly_b.append(dict(path=tag,t=dt,**dict(zip(names,b))))
 pd.DataFrame(monthly_b).to_csv('OLS_MONTHLY.csv',index=False)
 ref=pd.read_parquet('S0/pred.parquet')
 for a,c in pairs:
  f,h=params(a),params(c)
  s=read(c+'/fit.json');angle=np.rad2deg(subspace_angles(f['gamma'],h['gamma'])) if not np.array_equal(h['gamma'],f['gamma']) else np.zeros(9)
  ca=f['gamma']@f['cov']@f['gamma'].T;cc=h['gamma']@h['cov']@h['gamma'].T
  o=dict(path=c,base=a,**s,ols_l2=np.linalg.norm(h['ols']-f['ols']),ols_max=np.abs(h['ols']-f['ols']).max(),common_cov_fro=np.linalg.norm(cc-ca),common_relative=np.linalg.norm(cc-ca)/np.linalg.norm(ca),idio_mae=np.abs(h['diagonal']-f['diagonal']).mean(),idio_max=np.abs(h['diagonal']-f['diagonal']).max(),fallback_delta=float(h['fallback']-f['fallback']),train_common_variance_mae=np.abs(trainrisk[c]-trainrisk[a]).mean(),**{'angle_deg_'+str(i+1):x for i,x in enumerate(angle)})
  o.pop('max_errors',None);fitrows.append(o)
  for i,n in enumerate(names):ols.append(dict(path=c,base=a,feature=n,b_old=f['ols'][i],b_new=h['ols'][i],delta=h['ols'][i]-f['ols'][i]))
  va=validation[a];vc=validation[c]
  assert va[['t','permno']].equals(vc[['t','permno']])
  for t,q in va.groupby('t'):
   r=vc.loc[q.index]
   valid.append(dict(base=a,path=c,t=t,n=len(q),score_corr=q.mu.corr(r.mu),mae=(q.mu-r.mu).abs().mean()))
  for channel in ['refit','fixed']:
   def loadpred(k):return pd.read_parquet(k+('/fixed.parquet' if channel=='fixed' and k not in ['S0','S0R'] else '/pred.parquet'))
   left,right=loadpred(a),loadpred(c)
   assert left[['t','permno']].equals(right[['t','permno']]) and ref[['t','permno']].equals(left[['t','permno']])
   assert not left.duplicated(['t','permno']).any()
   for t,q in left.groupby('t'):
    r=right.loc[q.index];wref=ref.weight.loc[q.index].values
    x,y=q.weight.values,r.weight.values
    assert np.isfinite(x).all() and np.isfinite(y).all()
    dw=np.abs(x-y);flip=x*y<0;ds=np.abs(q.score.values-r.score.values)
    def stats(k,u,w):
     B=u[['b'+str(i) for i in range(9)]].values;cov=(frozen if channel=='fixed' else params_cache[k])['cov']
     b=wref@B;common=b@cov@b
     return dict(variance=common+(wref*wref)@u.risk.values,common=common,hhi=w@w,top10=np.sort(abs(w))[-10:].sum(),max_weight=max(abs(w)),explicit_zero=(w==0).sum(),net=w.sum())
    params_cache={a:f,c:h}
    la=stats(a,q,x);lb=stats(c,r,y)
    monthly.append(dict(path=c,base=a,channel=channel,formation=t,n=len(x),entrants=0,exits=0,null_weights=0,zero_to_nonzero=((x==0)&(y!=0)).sum(),nonzero_to_zero=((x!=0)&(y==0)).sum(),L1=dw.sum(),max_abs=dw.max(),changed=(dw>1e-12).sum(),sign_flips=flip.sum(),flip_abs_before=abs(x[flip]).sum(),flip_abs_after=abs(y[flip]).sum(),score_changes=(ds>1e-12).sum(),score_corr=q.score.corr(r.score),score_mae=ds.mean(),score_max=ds.max(),weight_corr=q.weight.corr(r.weight),variance_delta=lb['variance']-la['variance'],common_delta=lb['common']-la['common'],**{k+'_old':v for k,v in la.items()},**lb))
 pd.DataFrame(ols).to_csv('OLS_DIFF.csv',index=False)
 pd.DataFrame(fitrows).to_csv('FIT_COMPARISON.csv',index=False)
 pd.DataFrame(valid).to_csv('VALIDATION.csv',index=False)
 w=pd.DataFrame(monthly)
 gross=csv(P/'artifacts/OWN_RISK_W5.csv',index_col=0,parse_dates=True).ipca*.9
 nav=pd.read_parquet(F/'artifacts/FINAL_V10_ACCOUNT_DAILY.parquet').groupby('formation').before.first()
 w['reference_K9_budget']=w.formation.map(gross*nav)
 w['flip_usd_before']=w.flip_abs_before*w.reference_K9_budget
 w['flip_usd_after']=w.flip_abs_after*w.reference_K9_budget
 w['flip_gross_usd']=w.flip_usd_before+w.flip_usd_after
 w['L1_usd']=w.L1*w.reference_K9_budget
 w.to_csv('TARGET_DIFF_MONTHLY.csv',index=False,na_rep='NA')
 rows=[]
 for n,table in [(190,w),(130,w[w.formation.ge('2015')])]:
  for (a,c,ch),g in table.groupby(['base','path','channel']):
   assert len(g)==n
   peak=g.loc[g.L1.idxmax()]
   rows.append(dict(base=a,path=c,channel=ch,months=n,L1_mean=g.L1.mean(),median=g.L1.median(),p95=g.L1.quantile(.95),maximum=peak.L1,peak_date=peak.formation,peak_sign_flips=peak.sign_flips,changed=g.changed.sum(),sign_flips=g.sign_flips.sum(),score_changes=g.score_changes.sum(),avg_score_corr=g.score_corr.mean(),avg_score_mae=g.score_mae.mean(),max_score_diff=g.score_max.max(),variance_mean_delta=g.variance_delta.mean(),variance_max_abs=g.variance_delta.abs().max(),common_mae=g.common_delta.abs().mean(),avg_hhi=g.hhi.mean(),avg_top10=g.top10.mean(),avg_max=g.max_weight.mean(),flip_abs_before=g.flip_abs_before.sum(),flip_abs_after=g.flip_abs_after.sum(),flip_gross_usd=g.flip_gross_usd.sum() if n==130 else np.nan,L1_usd=g.L1_usd.sum() if n==130 else np.nan))
 pd.DataFrame(rows).to_csv('TARGET_SUMMARY.csv',index=False,na_rep='NA')
 mark('compare',['TARGET_SUMMARY.csv','TARGET_DIFF_MONTHLY.csv','FIT_COMPARISON.csv','OLS_DIFF.csv','VALIDATION.csv','OLS_MONTHLY.csv'])
 log('target and fit comparisons complete')
if __name__=='__main__':compare()
