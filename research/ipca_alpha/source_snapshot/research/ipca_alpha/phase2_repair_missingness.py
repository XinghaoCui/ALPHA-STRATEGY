"""Recover source missingness from pre-imputation characteristic matrices.
Production build_panel mutates its returned panel by imputation; distributions unchanged.
"""
import pandas as pd,numpy as np,duckdb,pyarrow as pa,pyarrow.parquet as pq,hashlib,os
from config import ROOT,PATHS
from data_adapter import bind
O=ROOT/'results/independent_ipca_alpha/phase2'
dl=bind()
import characteristics as ch
from types import SimpleNamespace
con=duckdb.connect();path=str(PATHS['crsp']).replace("'","''")
dates=pd.read_csv(O/'l18_monthly_coverage.csv',parse_dates=['formation_date'])[['formation_date']]
con.register('dates',dates)
me=con.execute(f"SELECT c.permno,c.date,c.mktcap,c.mvel1,c.adjclose,c.prc,c.exchcd FROM read_parquet('{path}') c JOIN dates d ON c.date=d.formation_date").fetchdf()
columns=pd.Index(sorted(me.permno.unique()));d=SimpleNamespace(rebal=pd.DatetimeIndex(dates.formation_date),close=pd.DataFrame(columns=columns))
market=me[['permno','date','mktcap']].dropna(subset=['mktcap']).copy();market['ME']=market.pop('mktcap').astype('float32')/1000
ch.crsp_monthend_me=lambda **kwargs:market.copy()
chars={**ch.fundamental_chars(d),**ch.fundamental_chars_ext(d)}
me=me[me.exchcd.isin([1,2,3]) & me.prc.abs().ge(5)&me.adjclose.notna()&me.mvel1.notna()].sort_values(['date','permno'])
me['rank']=me.groupby('date').mvel1.rank(method='first',ascending=False);univ=me[me['rank']<=3000]
missing=pd.read_csv(O/'l18_missingness_report.csv',parse_dates=['formation_date'])
panel=O/'l18_panel.parquet';temporary=O/'l18_panel_corrected.parquet';writer=None
for table in pq.ParquetFile(panel).iter_batches(batch_size=10000):
 frame=table.to_pandas()
 for t,group in frame.groupby('formation_date'):
  for nm,x in chars.items():frame.loc[group.index,nm+'_source_missing']=x.loc[t,group.permno].isna().to_numpy()
 out=pa.Table.from_pandas(frame,preserve_index=False)
 if writer is None:writer=pq.ParquetWriter(temporary,out.schema,compression='zstd')
 writer.write_table(out)
writer.close();os.replace(temporary,panel)
for t,g in univ.groupby('date'):
 for nm,x in chars.items():
  mask=(missing.formation_date==t)&(missing.characteristic==nm)
  assert int(missing.loc[mask,'n_before'].iloc[0])==len(g)
  missing.loc[mask,'missing_before']=int(x.loc[t,g.permno].isna().sum())
missing.to_csv(O/'l18_missingness_report.csv',index=False)
s=pd.read_csv(O/'l18_panel_summary.csv');s['sha256']=hashlib.sha256(panel.read_bytes()).hexdigest();s['bytes']=panel.stat().st_size;s.to_csv(O/'l18_panel_summary.csv',index=False)
print('Source missingness corrected without changing feature values or sample')
