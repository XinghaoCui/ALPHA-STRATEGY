"""Full strategy-window panel, year-chunked; never estimates a model."""
import json,hashlib,gc
from pathlib import Path
from config import ROOT,PATHS
from data_adapter import bind
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
O=ROOT/'results/independent_ipca_alpha/phase2'
NAMES='size mom rev bm gp ag accr lev ep roe roa cfo_at ato pm capx_at issuance accr_bs rd_at'.split()
def main():
 O.mkdir(parents=True,exist_ok=True)
 spec=dict(primary_formation_start='2001-07-31',primary_formation_end='2025-10-31',deployment_start='2010-01-29',deployment_end='2025-10-31',historical_daily_start='2000-01-03',universe='top3000, exchcd in 1/2/3, abs(prc)>=5, close and mvel1 nonnull; rank(method=first)',source='P02 refit audit/config plus factors.prepare; no automatic expansion to 1958',return_convention='next trading close after formation through next trading close after next formation; stock tot_ret and RF identical start-exclusive/end-inclusive interval',transform='production build_panel median impute fundamentals only, then standardize 1/99 winsorize and population zscore; no forward-return filtering',end_policy='primary ends at P02 historical common window, not database terminal availability')
 (O/'sample_definition.json').write_text(json.dumps(spec,indent=2),encoding='utf-8')
 dl=bind()
 import characteristics as ch
 from factors import prepare
 from factor_eval import forward_returns_delayed
 fa=dl.load_comp('a',columns=ch.FUND_COLS+ch.EXT_FUND_COLS)
 original_me=dl.crsp_monthend_me
 monthly=[];missing=[];temporal=[];total=0;writer=None
 for year in range(2001,2026):
  start='2000-01-03' if year==2001 else f'{year-1}-01-01'
  end=min(f'{year+1}-02-07','2025-12-31')
  d=prepare(start=start,end=end,top_univ=3000)
  target=d.rebal[(d.rebal>=pd.Timestamp(max(f'{year}-01-01',spec['primary_formation_start'])))&(d.rebal<=pd.Timestamp(min(f'{year}-12-31',spec['primary_formation_end'])))]
  # Add next formation solely to define holding intervals, never to determine universe.
  all_dates=d.rebal
  target_next=all_dates[all_dates>target[-1]][:1]
  d.rebal=target.append(target_next);d.univ=d.univ.reindex(d.rebal)
  def bounded_me(start=None,end=None,decisions=None):
   return original_me(start=f'{year}-01-01',end=min(f'{year+1}-02-07','2025-12-31'),decisions=decisions)
  ch.crsp_monthend_me=bounded_me
  ch.load_comp=lambda *args,columns=None,**kwargs: fa[columns].copy()
  chars=ch.all_chars_ext(d)
  fwd=forward_returns_delayed(d)
  raw,complete,names,coverage=ch.build_panel(d,fwd,chars)
  z=ch.standardize(complete,names)
  me=bounded_me(decisions=target);merged=dl.merge_comp_crsp(fa,me)
  avail=merged[['date','permno','datadate','avail']].rename(columns={'date':'t','datadate':'accounting_date','avail':'accounting_available_at'})
  assert not avail.duplicated(['t','permno']).any()
  z=z.merge(avail,on=['t','permno'],how='left',validate='one_to_one')
  for t in target:
   a=d.ret.index.get_loc(t)+1;b=d.ret.index.get_loc(all_dates[all_dates>t][0])+1
   execution=d.ret.index[a];realization=d.ret.index[b]
   rf=float(np.prod(1+d.ff.rf.iloc[a+1:b+1].to_numpy(dtype=float))-1)
   assert d.ff.rf.iloc[a+1:b+1].notna().all()
   g=z[z.t==t].copy();r=raw[raw.t==t]
   g['formation_date']=t;g['execution_date']=execution;g['realization_date']=realization
   g['raw_stock_return']=g.pop('ret');g['matched_rf_return']=rf;g['excess_return']=g.raw_stock_return-rf
   g['constant']=1.;g['label_available']=np.isfinite(g.excess_return)
   g['accounting_matched']=g.accounting_available_at.notna();g['accounting_stale']=(t-g.accounting_date).dt.days>dl.COMP_MAX_AGE_DAYS['a']
   g['deployment_sample']=t>=pd.Timestamp(spec['deployment_start'])
   for nm in names:
    source=chars[nm].loc[t,r.permno.to_numpy()];miss=source.isna();g[nm+'_source_missing']=g.permno.map(miss).fillna(True)
    missing.append(dict(formation_date=t,characteristic=nm,n_before=len(r),missing_before=int(source.isna().sum()),n_after=len(g),missing_after=int(g[nm].isna().sum())))
   assert not g.duplicated(['permno','formation_date']).any()
   assert np.isfinite(g[names]).all().all()
   meanerr=float(g[names].mean().abs().max());sderr=float((g[names].std(ddof=0)-1).abs().max())
   assert meanerr<1e-5 and sderr<1e-5
   future=int((g.accounting_available_at>t).sum());assert future==0
   monthly.append(dict(formation_date=t,universe=len(r),usable_features=len(g),labels_available=int(g.label_available.sum()),coverage=len(g)/len(r),duplicate_keys=0,nonfinite_features=0,max_mean_error=meanerr,max_std_error=sderr,accounting_future=future))
   temporal.append(dict(formation_date=t,execution_date=execution,realization_date=realization,holding_daily_observations=b-a,rf_daily_observations=b-a,rf_return=rf,missing_rf=0,future_accounting=future))
   table=pa.Table.from_pandas(g,preserve_index=False)
   if writer is None:writer=pq.ParquetWriter(O/'l18_panel.parquet',table.schema,compression='zstd')
   writer.write_table(table);total+=len(g)
  print(year,'rows',total,flush=True)
  del d,chars,fwd,raw,complete,z,me,merged;gc.collect()
 writer.close()
 pd.DataFrame(monthly).to_csv(O/'l18_monthly_coverage.csv',index=False)
 pd.DataFrame(missing).to_csv(O/'l18_missingness_report.csv',index=False)
 pd.DataFrame(temporal).to_csv(O/'l18_temporal_alignment_audit.csv',index=False)
 panel=O/'l18_panel.parquet';digest=hashlib.sha256(panel.read_bytes()).hexdigest()
 pd.DataFrame([dict(path=str(panel),rows=total,months=len(monthly),start=monthly[0]['formation_date'],end=monthly[-1]['formation_date'],sha256=digest,bytes=panel.stat().st_size)]).to_csv(O/'l18_panel_summary.csv',index=False)
 inv=pd.read_csv(ROOT/'results/independent_ipca_alpha/phase1/latest_data_inventory.csv')
 manifest=[]
 for key,path in PATHS.items():
  h=hashlib.sha256()
  with path.open('rb') as f:
   for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
  old=inv[inv.dataset==key].iloc[0];assert h.hexdigest()==old.sha256
  manifest.append(dict(dataset=key,path=str(path),sha256=h.hexdigest(),bytes=path.stat().st_size,schema=str(pq.ParquetFile(path).schema_arrow),first_date=old.first_date,last_date=old.last_date,release_metadata=old.release_metadata))
 (O/'data_version_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 print('PANEL COMPLETE',total,flush=True)
if __name__=='__main__':main()
