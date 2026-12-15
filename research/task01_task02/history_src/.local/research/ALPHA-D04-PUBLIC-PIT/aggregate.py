from local import *
x=pd.read_parquet('row_map.parquet')
a=pd.read_parquet('D04_FILING_LINKS.parquet').set_index('rid')
p=pd.read_csv('pilot_result.csv')
va=pd.read_csv('decision_versions.csv')
frames=[]
def group(k):
 if k in ('6_V','6_ROUND','6_APPLE'):return 'amount'
 return 'timing'
for file in sorted(Path().glob('summary_*.csv')):
 k=file.stem[8:]
 t=pd.read_csv(file);t['axis']=group(k)
 if group(k)=='amount':t['before_filing']=np.nan
 t['comparison']={'6_F1':'F1-F0','F1_F2':'F2-F1','F1_F3':'F3-F1','6_9':'L9-F0','6_12':'L12-F0','6_V':'five changed pilot assets','6_ROUND':'two precision cases','6_APPLE':'positive Apple'}[k]
 monthly=pd.read_csv('monthly_'+k+'.csv')
 for name,cut in [('formation','2010'),('main','2015')]:
  rr=monthly.loc[monthly.t.ge(cut)]
  m=(t.stage==name)&(t.group=='mixed')
  t.loc[m,'ref_sd_delta_mean']=rr.sd_delta.mean()
  t.loc[m,'ref_sd_delta_max_abs']=rr.sd_delta.abs().max()
  t.loc[m,'target_L1_max']=rr.L1.max()
  t.loc[m,'months_L1_gt_tol']=(rr.L1>1e-12).sum()
 frames.append(t)
metrics=[]
for stage,rows,flag in [('training',x.train,'train'),('formation',x.form,'form'),('main',x.main,'main'),('held',x.held_close.fillna(False),'held')]:
 g=a[a[flag]]
 gross=x.target[rows].abs().sum(min_count=1)
 for name,keys in [('matched_date',g[g.eligible].index),('pilot40',p.rid),('paired_at',p[p.paired].rid),('changed_at',p[p.changed].rid),('positive',pd.Index([2308]))]:
  mask=rows&((x.rid.isin(keys)&x.direct)|(x.lag.isin(keys)&x.lag_direct))
  if name not in ('matched_date','pilot40'):
   raw=pd.read_parquet('raw6.parquet',columns=['gp','ag','accr','lev','roa','cfo_at','ato','capx_at','accr_bs','rd_at'])
   mask=rows&((x.rid.isin(keys)&raw.drop(columns=['roa','accr_bs']).notna().any(axis=1))|(x.lag.isin(keys)&raw[['ag','roa','accr_bs']].notna().any(axis=1)))
  w=x.target[mask].abs().sum(min_count=1)
  metrics.append(dict(axis='coverage',group=name,stage=stage,rows=rows.sum(),covered=mask.sum(),share=mask.sum()/rows.sum(),original_abs=gross,covered_abs=w,gross_fraction=w/gross if pd.notna(gross) else None,keys=len(g),keys_covered=g.index.isin(keys).sum(),unknown=len(g)-g.index.isin(keys).sum(),known_late=g.late.sum() if name=='matched_date' else None))
metrics.extend([dict(axis='amount',group='pilot40',stage='fiscal',rows=len(p),covered=p.paired.sum(),unknown=(~p.paired).sum(),changed=p.changed.sum(),future_only_hits=0,reason='annual A/C comparable, error classification unresolved; D matches A for changed pairs'),dict(axis='amount',group='positive',stage='fiscal',rows=1,covered=1,changed=1,future_only_hits=0,reason='confirmed restatement, D matches A'),dict(axis='vendor',group='all',stage='all',reason='BLOCKED no vendor historical version/receipt')])
frames.append(pd.DataFrame(metrics))
out=pd.concat(frames,ignore_index=True)
out.to_csv('D04_IMPACT.csv',index=False,na_rep='NA')
print(out.query('axis=="coverage" and stage in ("training","formation")')[['stage','group','keys_covered','covered','gross_fraction']].to_string(index=False))
print(out.query('stage=="formation" and group=="mixed"')[['pair','target_L1_max','months_L1_gt_tol','ref_sd_delta_mean']])
# Separately retain train additions and deletions, inclusive moment deltas and baseline support.
z0=pd.read_parquet('z6.parquet').set_index('row')
z0=z0.loc[x.train]
diag=[]
for n in ('F1','F2','F3','9','12','V','APPLE','ROUND'):
 z=pd.read_parquet('z'+n+'.parquet').set_index('row')
 z=z.loc[x.stage.eq('TRAIN')&x.ret.notna()]
 add=z.index.difference(z0.index);drop=z0.index.difference(z.index)
 def moments(q):
  X=q[names].to_numpy();return X.T@X,X.T@q.ret.to_numpy()
 dx,dy=moments(z);xx,xy=moments(z0)
 np.savez('train_'+n+'.npz',added=add.to_numpy(),removed=drop.to_numpy(),XX=dx,XY=dy,deltaXX=dx-xx,deltaXY=dy-xy)
 diag.append(dict(scenario=n,added=len(add),removed=len(drop),months=z.t.nunique(),common=len(z0)-len(drop),dXX_inclusive=np.linalg.norm(dx-xx),dXy_inclusive=np.linalg.norm(dy-xy),lost_months='|'.join(str(v.date()) for v in sorted(set(z0.t)-set(z.t)))))
pd.DataFrame(diag).to_csv('training_samples.csv',index=False)
print(diag[:3])
