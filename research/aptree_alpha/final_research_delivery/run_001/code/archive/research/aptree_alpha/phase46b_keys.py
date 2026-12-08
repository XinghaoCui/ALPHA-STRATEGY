"""Complete bounded-memory key checks plus streaming content fingerprints."""
import ctypes
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT=Path("results/aptree_alpha_20261204/phase_04_06b/run_001")
ROOT=Path(json.loads(Path("research/aptree_alpha/data_sources.json").read_text(encoding="utf-8-sig"))["data_root"])

def resources():
    info=(ctypes.c_ulonglong*8)()
    info[0]=64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
        raise ctypes.WinError()
    kernel=ctypes.windll.kernel32
    get=kernel.GetCurrentProcess
    get.restype=ctypes.c_void_p
    counters=(ctypes.c_size_t*9)()
    counters[0]=ctypes.sizeof(counters)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(get()),ctypes.byref(counters),ctypes.sizeof(counters)):
        raise ctypes.WinError()
    return int(info[2]),int(counters[1])

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def count_frame(frame, keys):
    null=frame[keys].isna().any(axis=1)
    valid=frame.loc[~null]
    dup=valid.loc[valid.duplicated(keys,keep=False)]
    groups=dup[keys].drop_duplicates().shape[0]
    conflicting=dup.drop_duplicates().groupby(keys,dropna=False).size().gt(1).sum()
    return dict(rows=len(frame),null_keys=int(null.sum()),unique_keys=len(valid)-int(valid.duplicated(keys).sum()),
                duplicate_groups=groups,duplicate_excess=int(valid.duplicated(keys).sum()),
                identical_groups=groups-int(conflicting),conflicting_groups=int(conflicting))

def parquet_keys(path, keys):
    projected=pd.read_parquet(path,columns=keys)
    stats=count_frame(projected,keys)
    if stats["duplicate_groups"]:
        # Inspect payload only after a key collision is located.
        sample=projected.loc[projected.duplicated(keys,keep=False),keys].drop_duplicates()
        predicates=[[(key,"==",value) for key,value in zip(keys,row)]
                    for row in sample.itertuples(index=False,name=None)]
        payload=pd.read_parquet(path,filters=predicates)
        payload_stats=count_frame(payload,keys)
        stats.update(identical_groups=payload_stats["identical_groups"],
                     conflicting_groups=payload_stats["conflicting_groups"])
    return stats

def daily(path):
    pf=pq.ParquetFile(path)
    # Audit both possible physical orders. A complete monotonic scan proves that
    # equal keys must be adjacent, including across batch and row-group boundaries.
    ordered=[True,True]
    tail=None
    previous_duplicate=False
    nulls=records=excess=groups=0
    for batch in pf.iter_batches(columns=["permno","date"],batch_size=262144,use_threads=False):
        records+=len(batch)
        data=batch.to_pandas()
        valid=data.dropna()
        nulls+=len(data)-len(valid)
        if tail is not None:
            valid=pd.concat([tail,valid],ignore_index=True)
        if valid.empty:
            continue
        perm=valid.permno.to_numpy(dtype=np.int64)
        day=valid.date.to_numpy(dtype="datetime64[D]")
        year=day.astype("datetime64[Y]")
        p0,p1=perm[:-1],perm[1:]
        d0,d1=day[:-1],day[1:]
        y0,y1=year[:-1],year[1:]
        ordered[0]&=not np.any((p1<p0)|((p1==p0)&(d1<d0)))
        ordered[1]&=not np.any((y1<y0)|((y1==y0)&((p1<p0)|((p1==p0)&(d1<d0)))))
        equal=(p1==p0)&(d1==d0)
        excess+=int(equal.sum())
        if len(equal):
            groups+=int((equal & ~np.r_[previous_duplicate,equal[:-1]]).sum())
            previous_duplicate=bool(equal[-1])
        tail=valid.iloc[-1:]
    assert records==pf.metadata.num_rows
    if any(ordered) and not groups:
        return dict(rows=records,null_keys=nulls,unique_keys=records-nulls-excess,
                    duplicate_groups=groups,duplicate_excess=excess,
                    identical_groups=0,conflicting_groups=0,
                    method="monotone "+str(ordered),row_groups=pf.metadata.num_row_groups)
    import duckdb
    connection=duckdb.connect(config={"threads":1,"memory_limit":"900MB",
                       "temp_directory":"cache/aptree_alpha/phase_04_06b/duckdb"})
    stats=connection.execute("""
        SELECT count(*), count(*) FILTER(WHERE n>1), coalesce(sum(n-1),0)
        FROM (SELECT permno,date,count(*) n FROM read_parquet(?)
              WHERE permno IS NOT NULL AND date IS NOT NULL GROUP BY permno,date)
    """,[str(path)]).fetchone()
    unique,groups,excess=stats
    return dict(rows=records,null_keys=nulls,unique_keys=unique,duplicate_groups=groups,
                duplicate_excess=excess,identical_groups=0 if not groups else None,
                conflicting_groups=0 if not groups else None,
                method="DuckDB partitioned hash aggregate",row_groups=pf.metadata.num_row_groups)

def main():
    start=time.perf_counter()
    free,_=resources()
    source_manifest=Path("results/aptree_alpha_20261204/phase_04_06/run_001/MIGRATION_MANIFEST.json")
    prior=json.loads(source_manifest.read_text(encoding="utf-8"))
    data=dict(root=str(ROOT),formal_return_specification="PENDING_VALIDATION",
              prior_manifest_sha256=digest(source_manifest),files={},ram_before=free)
    keys=[]
    for edition in ("","_legacy/"):
        rel=edition+"CRSP/crsp_clean_daily.parquet"
        t=time.perf_counter()
        keys.append(dict(path=rel,key=["permno","date"],**daily(ROOT/rel),
                         scan_seconds=time.perf_counter()-t))
        print(keys[-1],flush=True)
        for path in ("CRSP/crsp_clean_daily.parquet","CRSP/ff_factors_daily.parquet",
                     "Compustat/clean/comp_funda.parquet","Compustat/clean/comp_fundq.parquet",
                     "Compustat/link.parquet"):
            rel=edition+path
            data["files"][rel]=dict(sha256=digest(ROOT/rel),fingerprint_type="complete_content",
                footer_sha256=prior["parquet"][rel]["footer_sha256"],size=(ROOT/rel).stat().st_size)
            if "clean/comp_" in path:
                keys.append(dict(path=rel,key=["gvkey","datadate"],
                                 **parquet_keys(ROOT/rel,["gvkey","datadate"])))
            if path.endswith("link.parquet"):
                natural=["gvkey","permno","linkdt","linkenddt"]
                keys.append(dict(path=rel,key=natural,**parquet_keys(ROOT/rel,natural)))
        rel=edition+"Compustat/raw/crsp_secinfo.parquet"
        natural=["permno","secinfostartdt","secinfoenddt"]
        keys.append(dict(path=rel,key=natural,**parquet_keys(ROOT/rel,natural)))
    for name, natural in (
        ("crsp_daily_239permno_20010718_20251215.csv",["PERMNO","DlyCalDt"]),
        ("crsp_stkdelists_allpermno_2000_2025.csv",["permno","delistingdt"]),
        ("crsp_stkdelists.csv",["permno","delistingdt"])):
        rel="Supplement_data_IPCA/"+name
        keys.append(dict(path=rel,key=natural,**count_frame(pd.read_csv(ROOT/rel,low_memory=False),natural)))
        data["files"][rel]=dict(sha256=digest(ROOT/rel),fingerprint_type="complete_content")
    data.update(seconds=time.perf_counter()-start,working_set_peak=resources()[1],key_audit=keys)
    (OUT/"DATA_SOURCE_MANIFEST_V2.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    pd.DataFrame(keys).to_csv(OUT/"PRIMARY_KEY_RESULTS.csv",index=False)

if __name__=="__main__":
    main()

