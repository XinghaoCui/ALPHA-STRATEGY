from pathlib import Path
import json,sys,csv
from collections import Counter
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.csv as ac
import pyarrow.compute as pc
A=Path(sys.argv[1])
base=json.loads((A/'05_frozen_hash_registry.json').read_text(encoding='utf8'))
data=Path(base['data_root'])
project=Path(base['root'])
metadata=json.loads((data/'Compustat/raw/_manifest.json').read_text(encoding='utf-8-sig'))['tables']
records=[]
for name,fp in base['files'].items():
    p=Path(name)
    rel=p.relative_to(data).as_posix() if p.is_relative_to(data) else ''
    frozen=p.is_relative_to(project) and (p.name.startswith(('M0','M1','M2','M3','M4','M5')) or p.name in ('natural_month_label_audit.parquet','l18_panel.parquet'))
    if not rel and not frozen: continue
    rec=dict(path=name,relative_data_path=rel,**fp)
    if rel.startswith('Compustat/raw/'):
        rec['release_metadata']=metadata.get(p.stem)
    if p.suffix not in ('.parquet','.csv') or (frozen and p.suffix!='.parquet'):
        records.append(rec)
        continue
    try:
        if p.suffix=='.parquet':
            f=pq.ParquetFile(p)
            iterator=f.iter_batches(batch_size=65536)
            schema=f.schema_arrow
        else:
            f=ac.open_csv(p,read_options=ac.ReadOptions(block_size=8*1024*1024))
            iterator=f
            schema=f.schema
        counts=Counter()
        bounds={}
        dates=[n for n in schema.names if n.lower() in ('date','datadate','formation_date','return_month_end','linkdt','linkenddt','dlstdt','dlycaldt','datestart','dateend','namedt','nameendt')]
        nrows=0
        for b in iterator:
            nrows+=b.num_rows
            for n,arr in zip(schema.names,b.columns):
                v=arr.null_count
                if pa.types.is_floating(arr.type):
                    v+=pc.sum(pc.fill_null(pc.is_nan(arr),False)).as_py() or 0
                counts[n]+=v
                if n in dates:
                    s=pc.min_max(arr).as_py()
                    if s['min'] is not None:
                        lo,hi=bounds.get(n,(s['min'],s['max']))
                        bounds[n]=(min(lo,s['min']),max(hi,s['max']))
        rec.update(rows=nrows,columns=len(schema),schema={f.name:str(f.type) for f in schema},date_coverage=bounds,missing_rates={n:v/nrows if nrows else None for n,v in counts.items()})
    except Exception as exc:
        rec['profile_warning']=str(exc)
    records.append(rec)
(A/'16_data_manifest.json').write_text(json.dumps(records,default=str,ensure_ascii=False,indent=2),encoding='utf8')
print('profile registry:',len(records),'reader warnings:',sum('profile_warning' in r for r in records),flush=True)
