"""Bounded version comparison on two permnos shared by the early legacy file."""
from pathlib import Path
import ctypes
import json
import os
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

def main():
    root=Path(os.environ.get("ALPHA_DATA_ROOT","E:/Alpha lab data/Data"))/"Data"
    out=Path("results/aptree_alpha_20261204/phase_01_04/run_001")
    cols=["permno","date","ret","tot_ret","delret","mktcap","mvel1","prc"]
    results={}
    types={}
    for name,base in [("legacy",root/"_legacy"),("extended",root)]:
        file=base/"CRSP/crsp_clean_daily.parquet"
        dataset=ds.dataset(file)
        filter_=ds.field("permno").isin([10001,10002])
        table=dataset.to_table(columns=cols,filter=filter_,use_threads=False)
        frame=table.to_pandas()
        frame=frame[frame.date.between("2000-01-01","2025-12-31")]
        if frame.duplicated(["permno","date"]).any():
            raise ValueError(f"Duplicate sampled keys for {name}")
        results[name]=frame.set_index(["permno","date"])
        types[name]=dataset.schema.names
    sample=results["extended"].join(results["legacy"],how="outer",lsuffix="_extended",rsuffix="_legacy")
    keys=results["extended"].index.intersection(results["legacy"].index)
    both=sample.loc[keys]
    summary=[dict(field="security_date_coverage",overlap=len(keys),
                  extended_only=len(results["extended"])-len(keys),
                  legacy_only=len(results["legacy"])-len(keys))]
    for field in cols[2:]:
        x,y=both[field+"_extended"],both[field+"_legacy"]
        valid=x.notna()&y.notna()
        summary.append(dict(field=field,overlap=int(valid.sum()),
                            extended_only=int((x.notna()&y.isna()).sum()),
                            legacy_only=int((y.notna()&x.isna()).sum()),
                            max_abs_difference=(x[valid]-y[valid]).abs().max()))
    pd.DataFrame(summary).to_csv(out/"crsp_version_comparison.csv",index=False)
    stats={}
    for name,frame in results.items():
        event=frame.delret.notna()
        old=(1+frame.ret)*(1+frame.delret)-1
        stats[name]=dict(sample_rows=len(frame),events=int(event.sum()),
                         max_tot_minus_ret_event=float((frame.tot_ret-frame.ret)[event].abs().max()) if event.any() else None,
                         old_formula_max_difference=float((frame.tot_ret-old)[event].abs().max()) if event.any() else None,
                         shrcd="shrcd" in types[name])
    for freq in ("funda","fundq"):
        file=root/f"Compustat/clean/comp_{freq}.parquet"
        part=next(pq.ParquetFile(file).iter_batches(batch_size=8192,columns=["gvkey","datadate"],use_threads=False)).to_pandas()
        stats[freq]=dict(gvkey_dtype=str(pq.read_schema(file).field("gvkey").type),
                         checked=len(part),leading_zero=int(part.gvkey.str.startswith("0").sum()))
    (out/"bounded_data_checks.json").write_text(json.dumps(stats,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(stats,indent=2))

if __name__=="__main__":
    main()
