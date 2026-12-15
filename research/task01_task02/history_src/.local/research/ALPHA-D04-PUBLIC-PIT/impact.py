from local import *
x=pd.read_parquet('universe.parquet')
a=pd.read_parquet('D04_FILING_LINKS.parquet').set_index('rid')
w=pd.read_parquet(U/'K9_REBUILT_TARGETS.parquet').rename(columns={'date':'t'})
s=pd.read_parquet(U/'K9_SCORES.parquet').rename(columns={'date':'t'})
ref=x[ix].merge(w,how='left',validate='1:1').merge(s[ix+['score_new']],how='left',validate='1:1')
assert ref.weight.notna().equals(x.form)
def load(n):
 return [pd.read_parquet(f'{tag}{n}.parquet') for tag in ('sel','raw')]+[pd.read_parquet('z'+n+'.parquet').set_index('row')]
def predict(z):
 out=[]
 for t,g in z.loc[z.t.between('2010','2025-10-31')].groupby('t'):
  X=g[names].to_numpy(float);p=pd.Index(fit['master']).get_indexer(g.permno)
  d=np.where(p>=0,fit['diagonal'][p],fit['fallback'])
  mu=X@fit['ols'];beta=X@fit['gamma']
  wt=tangency_ls(mu,beta,fit['cov'],d)
  o=pd.DataFrame(beta,index=g.index,columns=['b'+str(j) for j in range(9)])
  o['score']=mu;o['target']=wt;o['d']=d
  out.append(o)
 return pd.concat(out)
def check(z):
 g=predict(z)
 q=ref.loc[g.index]
 err={'weight':(g.target-q.weight).abs().max(),'score':(g.score-q.score_new).abs().max()}
 print(err,flush=True)
 assert len(g)==501859 and q.score_new.notna().all() and max(err.values())<1e-12
 dump(err,'fit_error.json')
def ids(y,r,mask):
 return (set(y.rid[mask&r.notna().any(axis=1)])|set(y.lag[mask&r[['ag','roe','roa','issuance','accr_bs']].notna().any(axis=1)]))-{0}
def verified(y):
 return y.rid.map(a.eligible).eq(True)&(y.lag.eq(0)|y.lag.map(a.eligible).eq(True))
def risk_on(beta,d,wt):
 f=wt@beta
 return float(np.sqrt(f@fit['cov']@f+np.sum(d*wt**2)))
def compare(n,m):
 y,r,z=load(n);v,h,t=load(m)
 common=z.index.intersection(t.index)
 assert z.loc[common,'ret'].equals(t.loc[common,'ret'])
 mu=predict(z);nu=predict(t)
 pair=n+'_'+m
 o=x[['row','t','permno','stage']].copy()
 o['old']=y.rid;o['new']=v.rid;o['old_lag']=y.lag;o['new_lag']=v.lag
 o['entry']=y.rid.eq(0)&v.rid.ne(0);o['exit']=y.rid.ne(0)&v.rid.eq(0)
 o['stale_previous']=o.exit&(x.t-y.rid.map(pd.read_parquet('reports.parquet').set_index('rid').prev).map(a.datadate)).dt.days.gt(549)
 o['fallback']=v.rid.map(a.datadate)<y.rid.map(a.datadate)
 o['changed']=v.rid.ne(y.rid);o['lag_changed']=v.lag.ne(y.lag)
 o['verified_old']=verified(y);o['verified_pair']=o.verified_old&verified(v)
 o['enter_panel']=x.index.isin(t.index.difference(z.index));o['exit_panel']=x.index.isin(z.index.difference(t.index))
 delta=(h-r).abs().gt(1e-12)|h.isna().ne(r.isna())
 o['raw_changed']=delta.sum(axis=1);o['to_fill']=(h.isna()&r.notna()).sum(axis=1);o['from_fill']=(r.isna()&h.notna()).sum(axis=1)
 dz=t.loc[common,names]-z.loc[common,names]
 o['z_changed']=dz.abs().gt(1e-12).sum(axis=1)
 o['cross_only']=o.z_changed.gt(0)&o.raw_changed.eq(0)
 o['score_delta']=nu.score-mu.score
 o['beta_l2']=np.linalg.norm((nu.iloc[:,:9]-mu.iloc[:,:9]).reindex(x.index).values,axis=1)
 o['w_delta']=nu.target.sub(mu.target,fill_value=0)
 o['original_abs']=ref.weight.abs()
 o['late_now']=y.rid.map(a.filing_gate).gt(x.t)&r.notna().any(axis=1)
 o['late_lag']=y.lag.map(a.filing_gate).gt(x.t)&r[['ag','roe','roa','issuance','accr_bs']].notna().any(axis=1)
 save(o,'delta_'+pair)
 stats=[];features=[]
 for stage,mask in [('train',x.train),('formation',x.form),('main',x.form&(x.t>='2015')),('median_support',~x.panel&x.stage.ne('PANEL')),('all_panel',x.panel)]:
  for group,mm in [('mixed',mask),('matched_base',mask&o.verified_old),('matched_common',mask&o.verified_pair)]:
   if stage=='median_support' and group!='mixed':continue
   q=o[mm];w0=q.original_abs.sum(min_count=1)
   row=dict(pair=pair,stage=stage,group=group,rows=len(q),before_filing=int((q.late_now|q.late_lag).sum()),direct_raw=q.raw_changed.gt(0).sum(),raw_cells=q.raw_changed.sum(),z_rows=q.z_changed.gt(0).sum(),z_cells=q.z_changed.sum(),changed_share=q.changed.mean(),original_abs=w0)
   for c in ['changed','lag_changed','entry','exit','stale_previous','fallback','enter_panel','exit_panel','to_fill','from_fill','cross_only']:row[c]=int(q[c].sum())
   if stage in ('formation','main'):
    row.update(score_changed=q.score_delta.abs().gt(1e-12).sum(),score_mae=q.score_delta.abs().mean(),score_max=q.score_delta.abs().max(),beta_changed=q.beta_l2.gt(1e-12).sum(),beta_mean_l2=q.beta_l2.mean(),target_changed=q.w_delta.abs().gt(1e-12).sum(),target_L1_per_month=q.w_delta.abs().sum()/q.t.nunique() if len(q) else np.nan,abs_share_direct=q.loc[q.raw_changed.gt(0),'original_abs'].sum()/w0 if w0 else None,abs_share_z=q.loc[q.z_changed.gt(0),'original_abs'].sum()/w0 if w0 else None)
   stats.append(row)
   if stage in ('train','formation') and group=='mixed':
    ii=dz.index.intersection(q.index)
    for c in names:
     features.append(dict(pair=pair,stage=stage,feature=c,n=len(ii),raw_changed=delta.loc[ii,c].sum() if c in fund else 0,standardized=dz.loc[ii,c].abs().gt(1e-12).sum(),z_mae=dz.loc[ii,c].abs().mean(),z_max=dz.loc[ii,c].abs().max(),raw_mean_old=r.loc[ii,c].mean() if c in fund else None,raw_mean_new=h.loc[ii,c].mean() if c in fund else None,z_sd_old=z.loc[ii,c].std(),z_sd_new=t.loc[ii,c].std()))
   if stage=='train' and group!='matched_base':
    ii=dz.index.intersection(q.index)
    X=z.loc[ii,names].to_numpy();Y=t.loc[ii,names].to_numpy();l=z.loc[ii,'ret'].to_numpy()
    dx=Y.T@Y-X.T@X;dy=(Y-X).T@l
    np.savez(pair+'_'+group+'.npz',dXX=dx,dXy=dy,names=names)
    row.update(dXX_F=np.linalg.norm(dx),dXy_L2=np.linalg.norm(dy),common=len(ii))
 months=[]
 for dt,block in o.loc[x.form].groupby('t'):
  i=block.index
  if not i.isin(mu.index.intersection(nu.index)).all():continue
  u=ref.loc[i,'weight'].values
  risk=[risk_on(g.loc[i].iloc[:,:9].values,g.loc[i,'d'].values,u) for g in [mu,nu]]
  months.append(dict(t=dt,pair=pair,ref_sd_old=risk[0],ref_sd_new=risk[1],sd_delta=risk[1]-risk[0],L1=block.w_delta.abs().sum(),score_mae=block.score_delta.abs().mean()))
 for tag,arr in [('summary',stats),('features',features),('monthly',months)]:pd.DataFrame(arr).to_csv(tag+'_'+pair+'.csv',index=False)
 print(pair,stats[0],stats[3],flush=True)
if __name__=='__main__':
 check(load('6')[2])
 for spec in sys.argv[1:]:compare(*spec.split('_'))
