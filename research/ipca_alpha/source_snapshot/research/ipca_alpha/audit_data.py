"""Reproducible latest-only metadata and bounded-memory data audit."""
import hashlib,json
from config import PATHS, OUTPUT

def main():
 import pandas as pd
 import pyarrow.parquet as pq
 import duckdb
 OUTPUT.mkdir(parents=True,exist_ok=True)
 con=duckdb.connect()
 con.execute("SET memory_limit='1GB'")
 con.execute("SET threads=2")
 con.execute("SET temp_directory='results/independent_ipca_alpha/phase1/duckdb_temp'")
 inventory=[]; checks={}
 for name,path in PATHS.items():
  pf=pq.ParquetFile(path); h=hashlib.sha256()
  with path.open('rb') as f:
   for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
  date='datadate' if name in ('annual','quarterly') else ('linkdt' if name=='link' else 'date')
  sqlpath=str(path).replace("'","''")
  con.execute(f"CREATE OR REPLACE VIEW source AS SELECT * FROM read_parquet('{sqlpath}')")
  key='permno,date' if name=='crsp' else ('gvkey,datadate' if name in ('annual','quarterly') else ('date' if name=='ff' else 'gvkey,permno,linkdt,linkenddt'))
  profile=con.execute(f"SELECT count(*) n,min({date}) first_date,max({date}) last_date FROM source").fetchdf().astype(str).to_dict('records')[0]
  if name=='crsp':
   dup=0
   for (year,) in con.execute('SELECT DISTINCT year(date) FROM source ORDER BY 1').fetchall():
    dup+=con.execute(f"SELECT count(*) FROM (SELECT {key},count(*) n FROM source WHERE date>=DATE '{year}-01-01' AND date<DATE '{year+1}-01-01' GROUP BY {key} HAVING count(*)>1)").fetchone()[0]
  else:
   dup=con.execute(f"SELECT count(*) FROM (SELECT {key},count(*) n FROM source GROUP BY {key} HAVING count(*)>1)").fetchone()[0]
  nulls=con.execute('SELECT '+','.join(f'count(*) FILTER (WHERE "{c}" IS NULL) AS "{c}"' for c in pf.schema_arrow.names)+' FROM source').fetchdf().to_dict('records')[0]
  # Force every data column/page through an Arrow bounded-memory decoder.
  n=0
  for batch in pf.iter_batches(batch_size=65536):n+=batch.num_rows
  checks[name]={'profile':profile,'duplicate_keys':dup,'null_counts':nulls,'arrow_decoded_rows':n}
  if name=='crsp':
   checks[name]['unique_permnos']=con.execute('SELECT count(DISTINCT permno) FROM source').fetchone()[0]
   checks[name]['return_units_checks']=con.execute("SELECT count(*) FILTER (WHERE abs(exret-(tot_ret-rf))>1e-9) exret_mismatch,count(*) FILTER (WHERE abs(mktcap-abs(prc)*shrout)>greatest(1,abs(mktcap)*0.001)) mktcap_identity_mismatch,count(*) FILTER (WHERE delret IS NOT NULL) delret_present, count(*) FILTER (WHERE abs(tot_ret-CASE WHEN delret IS NOT NULL THEN (1+coalesce(ret,0))*(1+delret)-1 ELSE ret END)>1e-9) tot_ret_mismatch FROM source").fetchdf().to_dict('records')[0]
  if name=='quarterly':checks[name]['rdq_before_datadate']=con.execute('SELECT count(*) FROM source WHERE rdq<datadate').fetchone()[0]
  inventory.append(dict(dataset=name,path=str(path.resolve()),bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns,sha256=h.hexdigest(),rows=pf.metadata.num_rows,row_groups=pf.metadata.num_row_groups,schema=str(pf.schema_arrow),release_metadata=json.dumps({str(k):str(v) for k,v in (pf.metadata.metadata or {}).items()}),**profile))
  print(name,profile,'duplicate keys',dup,flush=True)
 pd.DataFrame(inventory).to_csv(OUTPUT/'latest_data_inventory.csv',index=False)
 # Pairwise integrity checks with bounded DuckDB aggregation.
 cp=str(PATHS['crsp']).replace("'","''"); fp=str(PATHS['ff']).replace("'","''")
 checks['rf_alignment']=con.execute(f"SELECT count(*) FILTER (WHERE f.date IS NULL) missing_ff_rows,count(*) FILTER (WHERE abs(c.rf-f.rf)>1e-10) mismatched_rf_rows FROM read_parquet('{cp}') c LEFT JOIN read_parquet('{fp}') f USING(date)").fetchdf().to_dict('records')[0]
 lp=str(PATHS['link']).replace("'","''")
 for name in ('annual','quarterly'):
  ap=str(PATHS[name]).replace("'","''")
  checks[name]['linked_reports']=con.execute(f"SELECT count(*) FROM read_parquet('{ap}') a WHERE EXISTS (SELECT 1 FROM read_parquet('{lp}') l WHERE a.gvkey=l.gvkey AND (l.linkdt IS NULL OR a.datadate>=l.linkdt) AND (l.linkenddt IS NULL OR a.datadate<=l.linkenddt))").fetchone()[0]
 (OUTPUT/'data_checks.json').write_text(json.dumps(checks,indent=2,default=str),encoding='utf-8')
 (OUTPUT/'latest_data_quality_report.md').write_text('# Latest data quality audit\n\nFull column pages decoded in bounded Arrow batches. DuckDB key/date/null checks are recorded in data_checks.json. Raw data never modified.\n\n'+json.dumps(checks,indent=2,default=str)+'\n\nWARNING: RESTATED accounting data is not strict as-reported PIT. Link matching and L18 smoke findings must be reviewed separately.\n',encoding='utf-8')
if __name__=='__main__':main()
